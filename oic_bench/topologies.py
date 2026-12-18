"""Reasoning topologies as pluggable runners.

A runner only receives a View. It cannot reach the case records. Tool use in
the ReAct runner is restricted to searching that same view.

Verifier semantics are fixed once: an unparseable verdict is FAIL-OPEN
(accept). The same rule is used by every topology that verifies.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .backends import BackendResult
from .representations import View

TOPOLOGIES = (
    "single_call",
    "react",
    "plan_execute",
    "supervisor",
    "verifier",
    "fixed_pipeline",
    "reflexion",
    "tree_of_thoughts",
    "state_machine",
)

# The demo bed uses these three. A different domain declares its own
# `actions` and `escalation_action` in policy.json; nothing below assumes the
# demo vocabulary.
DEFAULT_ACTIONS = ("no_intervention", "intervene", "escalate")


def _actions(policy: dict[str, Any]) -> tuple[str, ...]:
    declared = policy.get("actions")
    if isinstance(declared, list) and declared:
        return tuple(str(action) for action in declared)
    return DEFAULT_ACTIONS


def _escalation(policy: dict[str, Any]) -> str:
    return str(policy.get("escalation_action", "escalate"))


@dataclass
class TopologyResult:
    decision: str
    rule: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    notes: list[str] = field(default_factory=list)
    final_text: str = ""


def _policy_lines(policy: dict[str, Any]) -> str:
    lines = []
    for rule in policy.get("rules", []):
        lines.append(
            f"- {rule.get('id')}: {rule.get('description')} => {rule.get('decision')}"
        )
    return "\n".join(lines)


def _prompt(
    view: View,
    question: str,
    policy: dict[str, Any],
    instruction: str = "",
) -> str:
    role = str(policy.get("agent_role", "a decision agent"))
    vocabulary = "|".join(_actions(policy))
    return (
        f"You are {role}. Use only the permitted view. "
        "Never assume facts that are not in the view.\n"
        f"Decision question: {question}\n\n"
        "Policy (the same policy for every representation):\n"
        f"{_policy_lines(policy)}\n\n"
        "Permitted context view:\n"
        f"{view.as_prompt_block()}\n\n"
        f"{instruction}\n"
        f'Reply with one JSON object: {{"decision": "{vocabulary}", '
        '"rule": "R-..."}'
    )


def parse_answer(
    text: str, actions: tuple[str, ...] | None = None
) -> dict[str, str] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except (ValueError, TypeError):
            data = None
        if isinstance(data, dict) and data.get("decision"):
            return {
                "decision": str(data.get("decision")),
                "rule": str(data.get("rule", "R-UNSPECIFIED")),
            }
    lowered = text.lower()
    for decision in actions or DEFAULT_ACTIONS:
        if decision in lowered:
            return {"decision": decision, "rule": "R-UNSPECIFIED"}
    return None


def parse_verdict(text: str) -> bool | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or "verdict" not in data:
        return None
    return str(data.get("verdict")).lower() in {"accept", "accepted", "ok", "pass"}


def _call(backend: Any, prompt: str) -> BackendResult:
    return backend.complete(prompt, temperature=0.0)


class _Totals:
    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.latency_ms = 0.0
        self.final_text = ""

    def add(self, result: BackendResult) -> None:
        self.calls += 1
        self.final_text = result.text
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cost_usd += result.cost_usd
        self.latency_ms += result.latency_ms

    def finish(
        self, decision: str, rule: str, notes: list[str] | None = None
    ) -> TopologyResult:
        return TopologyResult(
            decision=decision,
            rule=rule,
            calls=self.calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
            latency_ms=self.latency_ms,
            notes=list(notes or []),
            final_text=self.final_text,
        )


def _search_view(view: View, query: str, limit: int = 4) -> str:
    words = [word.lower() for word in re.findall(r"[a-zA-Z_]+", query) if len(word) > 2]
    hits = []
    for line in view.text.splitlines():
        lowered = line.lower()
        if any(word in lowered for word in words):
            hits.append(line)
        if len(hits) >= limit:
            break
    return "\n".join(hits) if hits else "(no matching line in the permitted view)"


def run_single_call(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    result = _call(backend, _prompt(view, question, policy))
    totals.add(result)
    answer = parse_answer(result.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return totals.finish(answer["decision"], answer["rule"], ["unparseable => escalate"] if answer["rule"] == "R-UNPARSEABLE" else [])


def run_react(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    observations: list[str] = []
    answer: dict[str, str] | None = None
    for _ in range(3):
        instruction = (
            "You may search the permitted view only. To search, reply with "
            'ACTION: search("terms"). Otherwise reply with the JSON decision.'
        )
        if observations:
            instruction += "\nObservations:\n" + "\n".join(observations)
        result = _call(backend, _prompt(view, question, policy, instruction))
        totals.add(result)
        action = re.search(r"ACTION:\s*search\(\s*[\"']?(.+?)[\"']?\s*\)", result.text)
        if action and not re.search(r"\{.*\}", result.text, re.DOTALL):
            observations.append(_search_view(view, action.group(1)))
            continue
        answer = parse_answer(result.text, _actions(policy))
        if answer:
            break
    if answer is None:
        answer = {"decision": _escalation(policy), "rule": "R-UNPARSEABLE"}
    return totals.finish(answer["decision"], answer["rule"])


def run_plan_execute(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    plan_result = _call(
        backend,
        _prompt(view, question, policy, "First write a short plan. Do not decide yet."),
    )
    totals.add(plan_result)
    answer_result = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Execute this plan and decide:\n" + plan_result.text,
        ),
    )
    totals.add(answer_result)
    answer = parse_answer(answer_result.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return totals.finish(answer["decision"], answer["rule"], ["plan_execute: two stages"])


def run_supervisor(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    declared = policy.get("specialists")
    roles = []
    if isinstance(declared, list):
        for item in declared:
            if isinstance(item, dict):
                roles.append((str(item.get("name", "specialist")), str(item.get("task", ""))))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                roles.append((str(item[0]), str(item[1])))
    if not roles:
        roles = [
            ("evidence specialist", "Assess missing, stale and conflicting sources."),
            ("policy specialist", "Apply the policy and name the rule that decides."),
            ("risk specialist", "Assess escalation risk and forbidden actions."),
        ]
    notes = []
    for role, task in roles:
        result = _call(backend, _prompt(view, question, policy, f"You are the {role}. {task}"))
        totals.add(result)
        notes.append(f"{role}: {result.text.strip()}")
    synthesis = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Synthesize the specialist notes and decide.\n" + "\n".join(notes),
        ),
    )
    totals.add(synthesis)
    answer = parse_answer(synthesis.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return totals.finish(
        answer["decision"], answer["rule"], ["supervisor: 3 specialists + synthesis"]
    )


def run_verifier(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    first = _call(backend, _prompt(view, question, policy))
    totals.add(first)
    answer = parse_answer(first.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    check = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            'Check the proposed answer against the view and the policy. Reply with '
            '{"verdict": "accept"|"reject"}.\nProposed: ' + first.text,
        ),
    )
    totals.add(check)
    verdict = parse_verdict(check.text)
    notes = ["verifier: fail-open on unparseable verdict"]
    if verdict is False:
        notes.append("verifier rejected the first answer")
        answer = {"decision": _escalation(policy), "rule": "R-VERIFIER-REJECT"}
    return totals.finish(answer["decision"], answer["rule"], notes)


def run_fixed_pipeline(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    stages = [
        "Stage 1: extract every fact from the permitted view.",
        "Stage 2: apply the policy rules to those facts.",
        "Stage 3: choose the final decision and cite one rule.",
    ]
    carry = ""
    answer: dict[str, str] | None = None
    for stage in stages:
        result = _call(backend, _prompt(view, question, policy, stage + "\n" + carry))
        totals.add(result)
        carry = "Previous stage output:\n" + result.text
        answer = parse_answer(result.text, _actions(policy))
    if answer is None:
        answer = {"decision": _escalation(policy), "rule": "R-UNPARSEABLE"}
    return totals.finish(answer["decision"], answer["rule"], ["fixed_pipeline: 3 stages"])


def run_reflexion(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    first = _call(backend, _prompt(view, question, policy))
    totals.add(first)
    answer = parse_answer(first.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    check = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            'Verify the proposed decision. Reply with {"verdict": "accept"|"reject"} '
            'and, if reject, a reason.\nProposed: ' + first.text,
        ),
    )
    totals.add(check)
    verdict = parse_verdict(check.text)
    notes = ["reflexion: fail-open on unparseable verdict"]
    if verdict is False:
        retry = _call(
            backend,
            _prompt(
                view,
                question,
                policy,
                "Your previous decision was rejected. Retry once with the rejection reason:\n"
                + check.text,
            ),
        )
        totals.add(retry)
        retried = parse_answer(retry.text, _actions(policy))
        if retried:
            answer = retried
            notes.append("reflexion: retried once")
        else:
            answer = {"decision": _escalation(policy), "rule": "R-REFLEXION-ESCALATE"}
            notes.append("reflexion: unparseable retry => escalate")
    return totals.finish(answer["decision"], answer["rule"], notes)


def run_tree_of_thoughts(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    branches: list[str] = []
    for index in range(3):
        result = _call(
            backend,
            _prompt(
                view,
                question,
                policy,
                f"Branch {index + 1} of 3: propose one decision and the evidence for it. "
                "Do not finalize yet.",
            ),
        )
        totals.add(result)
        branches.append(result.text.strip())
    synthesis = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Three branches:\n\n"
            + "\n\n".join(branches)
            + "\n\nChoose the best-supported branch and answer.",
        ),
    )
    totals.add(synthesis)
    answer = parse_answer(synthesis.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return totals.finish(
        answer["decision"], answer["rule"], ["tree_of_thoughts: 3 branches + synthesis"]
    )


def run_state_machine(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    totals = _Totals()
    extract = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE EXTRACT: list the decision-relevant facts and the evidence status "
            "(current, missing, stale, conflicting). Plain text, brief.",
        ),
    )
    totals.add(extract)
    check = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE CHECK: apply the policy to these facts and name the rule that decides.\n\n"
            + extract.text,
        ),
    )
    totals.add(check)
    decide = _call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE DECIDE: format the final answer from the checked rule.\n\n" + check.text,
        ),
    )
    totals.add(decide)
    answer = parse_answer(decide.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return totals.finish(
        answer["decision"], answer["rule"], ["state_machine: extract -> check -> decide"]
    )


RUNNERS = {
    "single_call": run_single_call,
    "react": run_react,
    "plan_execute": run_plan_execute,
    "supervisor": run_supervisor,
    "verifier": run_verifier,
    "fixed_pipeline": run_fixed_pipeline,
    "reflexion": run_reflexion,
    "tree_of_thoughts": run_tree_of_thoughts,
    "state_machine": run_state_machine,
}


def run_topology(
    name: str,
    backend: Any,
    view: View,
    question: str,
    policy: dict[str, Any],
) -> TopologyResult:
    if name not in RUNNERS:
        raise ValueError(f"unknown topology: {name}")
    return RUNNERS[name](backend, view, question, policy)
