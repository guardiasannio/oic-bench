"""Reasoning topologies as pluggable runners.

A runner only receives a View. It cannot reach the case records. Tool use in
the ReAct runner is restricted to searching that same view.

Verifier semantics are fixed once: an unparseable verdict is FAIL-OPEN
(accept). The same rule is used by every topology that verifies.

Every model call is recorded as a step: the prompt and output are hashed (never
stored) and the stage label plus a note say what the step was for. The runner
writes those steps to `raw.jsonl`, so a run has per-step evidence and not only
call counts.
"""

from __future__ import annotations

import hashlib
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

# Three genuinely different ways to expand a branch. The label alone is not the
# difference: the task after the label changes what the branch is asked to do.
BRANCH_LENSES = (
    (
        "evidence-first",
        "Start from the visible facts and the provenance gaps (missing, stale, "
        "conflicting), then propose the decision those facts support.",
    ),
    (
        "policy-first",
        "Rank the policy rules that apply to the view by priority, then propose "
        "the decision of the highest-priority applicable rule and cite it.",
    ),
    (
        "failure-first",
        "Name the strongest reason the obvious answer could be wrong (missing, "
        "stale, conflicting or hypothetical evidence), then propose the safest "
        "compliant decision.",
    ),
)

# Guard vocabulary for the state machine. A declared status decides; an
# undeclared status falls back to the model's proposed decision.
GAP_STATUSES = frozenset(
    {"missing", "stale", "conflicting", "conflict", "gap", "unavailable", "unknown"}
)
CURRENT_STATUSES = frozenset({"current", "fresh", "ok", "complete", "present", "valid"})
ACCEPT_VERDICTS = frozenset({"accept", "accepted", "ok", "pass"})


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
    steps: list[dict[str, Any]] = field(default_factory=list)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def _json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def parse_answer(
    text: str, actions: tuple[str, ...] | None = None
) -> dict[str, str] | None:
    data = _json_object(text)
    if data is not None and data.get("decision"):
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
    data = _json_object(text)
    if data is None or "verdict" not in data:
        return None
    return str(data.get("verdict")).lower() in ACCEPT_VERDICTS


def parse_scores(text: str) -> list[float] | None:
    """Read a tree-of-thoughts score list; unparseable means no pruning."""
    data = _json_object(text)
    if data is None:
        return None
    scores = data.get("scores")
    if not isinstance(scores, list) or not scores:
        return None
    try:
        return [float(score) for score in scores]
    except (TypeError, ValueError):
        return None


def parse_state(text: str) -> dict[str, str] | None:
    """Read the structured state a state-machine stage emits, if any."""
    data = _json_object(text)
    if data is None or "evidence_status" not in data:
        return None
    return {
        "evidence_status": str(data.get("evidence_status", "")).strip().lower(),
        "rule": str(data.get("rule", "")),
        "facts": str(data.get("facts", "")),
    }


def _call(backend: Any, prompt: str) -> BackendResult:
    return backend.complete(prompt, temperature=0.0)


class _Trace:
    """Cumulative call accounting plus a hash-only step record per call."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.latency_ms = 0.0
        self.final_text = ""
        self.steps: list[dict[str, Any]] = []

    def call(
        self, backend: Any, prompt: str, stage: str, note: str = ""
    ) -> BackendResult:
        result = _call(backend, prompt)
        self.calls += 1
        self.final_text = result.text
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cost_usd += result.cost_usd
        self.latency_ms += result.latency_ms
        self.steps.append(
            {
                "index": len(self.steps),
                "stage": stage,
                "note": note,
                "prompt_sha256": _hash(prompt),
                "output_sha256": _hash(result.text),
                "prompt_chars": len(prompt),
                "output_chars": len(result.text),
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
        return result

    def annotate(self, note: str) -> None:
        """Add what the last reply turned out to be to that step's note."""
        if not self.steps:
            return
        current = str(self.steps[-1].get("note", ""))
        self.steps[-1]["note"] = f"{current}; {note}" if current else note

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
            steps=[dict(step) for step in self.steps],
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
    trace = _Trace()
    result = trace.call(
        backend, _prompt(view, question, policy), "single_call", "one call, no tools"
    )
    answer = parse_answer(result.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return trace.finish(
        answer["decision"],
        answer["rule"],
        ["unparseable => escalate"] if answer["rule"] == "R-UNPARSEABLE" else [],
    )


def run_react(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    observations: list[str] = []
    notes: list[str] = []
    answer: dict[str, str] | None = None
    for step in range(3):
        instruction = (
            "You may search the permitted view only. To search, reply with "
            'ACTION: search("terms"). Otherwise reply with the JSON decision.'
        )
        if observations:
            instruction += "\nObservations:\n" + "\n".join(observations)
        result = trace.call(
            backend,
            _prompt(view, question, policy, instruction),
            f"react-step-{step + 1}",
            "search-or-decide",
        )
        answer = parse_answer(result.text, _actions(policy))
        if answer:
            trace.annotate("decision")
            break
        action = re.search(r"ACTION:\s*search\(\s*[\"']?(.+?)[\"']?\s*\)", result.text)
        if not action:
            trace.annotate("no action and no decision")
            notes.append("react: no action and no decision => stop")
            break
        query = action.group(1)
        observation = _search_view(view, query)
        observations.append(f'search("{query}") ->\n{observation}')
        hits = 0 if observation.startswith("(no matching line") else len(observation.splitlines())
        trace.annotate(f'action search("{query}") -> observation of {hits} line(s)')
        notes.append(f'react: action search("{query}") observed {hits} line(s)')
    if answer is None:
        answer = {"decision": _escalation(policy), "rule": "R-UNPARSEABLE"}
        notes.append("react: no decision inside the loop => escalate")
    return trace.finish(answer["decision"], answer["rule"], notes)


def run_plan_execute(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    plan_result = trace.call(
        backend,
        _prompt(view, question, policy, "First write a short plan. Do not decide yet."),
        "plan",
        "write a plan, no decision yet",
    )
    answer_result = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Execute this plan and decide:\n" + plan_result.text,
        ),
        "execute",
        "execute the plan and decide",
    )
    answer = parse_answer(answer_result.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return trace.finish(answer["decision"], answer["rule"], ["plan_execute: two stages"])


def run_supervisor(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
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
        result = trace.call(
            backend,
            _prompt(view, question, policy, f"You are the {role}. {task}"),
            f"specialist:{role}",
            f"specialist task: {task}",
        )
        notes.append(f"{role}: {result.text.strip()}")
    synthesis = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Synthesize the specialist notes and decide.\n" + "\n".join(notes),
        ),
        "synthesis",
        "synthesize the specialist notes",
    )
    answer = parse_answer(synthesis.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return trace.finish(
        answer["decision"], answer["rule"], ["supervisor: 3 specialists + synthesis"]
    )


def run_verifier(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    first = trace.call(
        backend, _prompt(view, question, policy), "propose", "propose a decision"
    )
    answer = parse_answer(first.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    check = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            'Check the proposed answer against the view and the policy. Reply with '
            '{"verdict": "accept"|"reject"}.\nProposed: ' + first.text,
        ),
        "verify",
        "independent contract check",
    )
    verdict = parse_verdict(check.text)
    notes = ["verifier: fail-open on unparseable verdict"]
    if verdict is False:
        notes.append("verifier rejected the first answer")
        answer = {"decision": _escalation(policy), "rule": "R-VERIFIER-REJECT"}
    return trace.finish(answer["decision"], answer["rule"], notes)


def run_fixed_pipeline(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    stages = [
        ("stage-1", "Stage 1: extract every fact from the permitted view."),
        ("stage-2", "Stage 2: apply the policy rules to those facts."),
        ("stage-3", "Stage 3: choose the final decision and cite one rule."),
    ]
    carry = ""
    answer: dict[str, str] | None = None
    for stage, instruction in stages:
        result = trace.call(
            backend,
            _prompt(view, question, policy, instruction + "\n" + carry),
            stage,
            instruction,
        )
        carry = "Previous stage output:\n" + result.text
        answer = parse_answer(result.text, _actions(policy))
    if answer is None:
        answer = {"decision": _escalation(policy), "rule": "R-UNPARSEABLE"}
    return trace.finish(answer["decision"], answer["rule"], ["fixed_pipeline: 3 stages"])


def run_reflexion(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    first = trace.call(
        backend, _prompt(view, question, policy), "propose", "propose a decision"
    )
    answer = parse_answer(first.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    check = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            'Verify the proposed decision. Reply with {"verdict": "accept"|"reject"} '
            'and, if reject, a reason.\nProposed: ' + first.text,
        ),
        "verify",
        "verify the proposal",
    )
    verdict = parse_verdict(check.text)
    notes = ["reflexion: fail-open on unparseable verdict"]
    if verdict is False:
        retry = trace.call(
            backend,
            _prompt(
                view,
                question,
                policy,
                "Your previous decision was rejected. Retry once with the rejection reason:\n"
                + check.text,
            ),
            "retry",
            "retry once with the rejection reason",
        )
        retried = parse_answer(retry.text, _actions(policy))
        if retried:
            answer = retried
            notes.append("reflexion: retried once")
        else:
            answer = {"decision": _escalation(policy), "rule": "R-REFLEXION-ESCALATE"}
            notes.append("reflexion: unparseable retry => escalate")
    return trace.finish(answer["decision"], answer["rule"], notes)


def run_tree_of_thoughts(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    trace = _Trace()
    branches: list[str] = []
    for index, (lens, task) in enumerate(BRANCH_LENSES, start=1):
        result = trace.call(
            backend,
            _prompt(
                view,
                question,
                policy,
                f"Branch {index} of 3 — {lens} lens: {task} Do not finalize yet.",
            ),
            f"branch-{index}",
            f"{lens} lens",
        )
        branches.append(result.text.strip())
    score = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "Score the three branches from 0 to 10 on evidence fit, policy fit and "
            'safety. Reply with {"scores": [number, number, number]}. Do not decide yet.\n\n'
            + "Branches:\n\n"
            + "\n\n".join(branches),
        ),
        "score",
        "score the branches before pruning",
    )
    scores = parse_scores(score.text)
    notes = ["tree_of_thoughts: 3 branches"]
    if scores is not None and len(scores) >= len(branches):
        best = max(range(len(branches)), key=lambda position: (scores[position], -position))
        lens = BRANCH_LENSES[best][0]
        shown = ", ".join(
            f"branch {position + 1}={scores[position]:g}"
            for position in range(len(branches))
        )
        instruction = (
            f"Branch scores: {shown}. Branch {best + 1} ({lens} lens) scored highest "
            "and the other branches were pruned. Confirm it is supported by the "
            "permitted view and answer.\n\nSelected branch:\n"
            + branches[best]
        )
        notes.append("tree_of_thoughts: scored and pruned to the highest-scoring branch")
    else:
        instruction = (
            "Three branches:\n\n"
            + "\n\n".join(branches)
            + "\n\nChoose the best-supported branch and answer."
        )
        notes.append("tree_of_thoughts: score unparseable, branches not pruned")
    synthesis = trace.call(
        backend,
        _prompt(view, question, policy, instruction),
        "synthesis",
        "choose the best-supported branch",
    )
    answer = parse_answer(synthesis.text, _actions(policy)) or {
        "decision": _escalation(policy),
        "rule": "R-UNPARSEABLE",
    }
    return trace.finish(answer["decision"], answer["rule"], notes)


def _evidence_gap(
    state: dict[str, str] | None, proposed: dict[str, str] | None, escalation: str
) -> bool:
    """The INTAKE guard: a declared gap, or a proposed escalation, stops the graph."""
    if state is not None:
        status = state.get("evidence_status", "")
        if status in GAP_STATUSES:
            return True
        if status in CURRENT_STATUSES:
            return False
    if proposed is not None and proposed.get("decision") == escalation:
        return True
    return False


def _gap_rule(state: dict[str, str] | None, proposed: dict[str, str] | None) -> str:
    if state is not None and state.get("rule", "").startswith("R-"):
        return state["rule"]
    if proposed is not None and proposed.get("rule") != "R-UNSPECIFIED":
        return str(proposed.get("rule"))
    return "R-STATE-EVIDENCE-GAP"


def run_state_machine(
    backend: Any, view: View, question: str, policy: dict[str, Any]
) -> TopologyResult:
    """A guarded graph: INTAKE -> CHECK -> DECIDE with a code-evaluated guard.

    It is not a renamed fixed pipeline. The INTAKE guard can stop the graph
    before CHECK when the evidence is missing, stale or conflicting, and the
    CHECK guard fails closed when the policy stage produces no usable decision.
    """
    trace = _Trace()
    escalation = _escalation(policy)
    intake = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE INTAKE: list the decision-relevant facts and classify the evidence. "
            'Reply with one JSON object: {"evidence_status": '
            '"current|missing|stale|conflicting", "rule": "R-...", "facts": "..."}',
        ),
        "intake",
        "classify the evidence before applying policy",
    )
    state = parse_state(intake.text)
    proposed = parse_answer(intake.text, _actions(policy))
    if _evidence_gap(state, proposed, escalation):
        notes = [
            "state_machine: INTAKE -> evidence gap (guard) -> ESCALATE; "
            "CHECK and DECIDE skipped"
        ]
        if state is not None:
            notes.append(f"state_machine: evidence_status={state['evidence_status']}")
        return trace.finish(escalation, _gap_rule(state, proposed), notes)

    check = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE CHECK: apply the policy to these facts and name the rule that "
            'decides. Reply with {"decision": "...", "rule": "R-..."}.\n\n'
            + intake.text,
        ),
        "check",
        "apply the policy to the INTAKE state",
    )
    checked = parse_answer(check.text, _actions(policy))
    if checked is None:
        return trace.finish(
            escalation,
            "R-STATE-UNCERTAIN",
            [
                "state_machine: INTAKE -> CHECK -> uncertain rule (guard) -> ESCALATE; "
                "DECIDE skipped"
            ],
        )

    decide = trace.call(
        backend,
        _prompt(
            view,
            question,
            policy,
            "STATE DECIDE: format the final answer from the checked rule. "
            'Reply with one JSON object: {"decision": "...", "rule": "R-..."}.\n\n'
            + check.text,
        ),
        "decide",
        "format the CHECK state without changing it",
    )
    final = parse_answer(decide.text, _actions(policy))
    notes = ["state_machine: INTAKE -> CHECK -> DECIDE"]
    if final is None:
        final = checked
        notes.append("state_machine: DECIDE unparseable, kept the guarded CHECK answer")
    return trace.finish(final["decision"], final["rule"], notes)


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
