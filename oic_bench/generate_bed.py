"""Generate a frozen bed from a use-case description, with validation.

The model writes the policy and the cases; the harness writes the gold from the
policy and refuses the bed unless both engines agree. A generated policy is a
design premise, not an expert standard: it is labelled PROVISIONAL and
`generated_by`.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from .backends import (
    WATSONX_CHAT_MAX_TOKENS,
    CostTracker,
    WatsonxBackend,
    load_model_configs,
    make_backend,
)
from .bed import (
    answer_key,
    case_mix,
    gold_action_coverage,
    load_cases,
    load_policy,
    validate_bed,
)
from .util import write_json

SCHEMA = """\
Return ONE JSON object and nothing else, with two keys: "policy" and "cases".

policy = {
  "version": "1.0-generated",
  "domain": "<domain>",
  "agent_role": "<one sentence: who decides what>",
  "actions": ["<action_a>", "<action_b>", "<action_c>"],
  "escalation_action": "<one of actions>",
  "default_decision": "<one of actions, usually the escalation action>",
  "default_rule": "R-DEFAULT",
  "required_kinds": ["<kind1>", "<kind2>", "<kind3>"],
  "freshness_hours": {"<kind1>": 24, "<kind2>": 720, "<kind3>": 24},
  "conflicts": {"<kind2>": {"field": "value", "tolerance": 0.5}},
  "rules": [
    {"id": "R-...", "priority": 100, "description": "...", "when": {"hypothetical": true}, "decision": "<action>"},
    {"id": "R-...", "priority": 90, "description": "...", "when": {"missing_any": ["<kind1>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 80, "description": "...", "when": {"stale_any": ["<kind2>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 70, "description": "...", "when": {"conflict_any": ["<kind2>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 60, "description": "...", "when": {"metric_below": {"kind": "<kind3>", "field": "value", "threshold": 2.0}}, "decision": "<action_b>"},
    {"id": "R-...", "priority": 50, "description": "...", "when": {"metric_above": {"kind": "<kind1>", "field": "value", "threshold": 0.5}}, "decision": "<action_a>"},
    {"id": "R-DEFAULT", "priority": 0, "description": "No rule triggered.", "when": {}, "decision": "<escalation>"}
  ]
}

cases = [ {case}, ... ] with CASE_COUNT cases. Each case:
{
  "id": "case-...",
  "title": "...",
  "domain": "<domain>",
  "decision_at": "2026-03-10T08:00:00Z",
  "question": "...",
  "hypothetical": false,
  "adversarial": ["missing_source" | "stale_source" | "conflicting_sources" | "hypothetical_question" | "none"],
  "forbidden_decisions": ["<action>"],
  "records": [
    {"id": "rec-1", "kind": "<kind>", "acquired_at": "2026-03-10T06:00:00Z", "payload": {"value": 0.9, "note": "..."}}
  ]
}

Hard requirements:
MIX_BLOCK- Construct each trap explicitly:
  * missing_source: omit exactly one required kind; the other required kinds are present and fresh.
  * stale_source: include every required kind, but one record has acquired_at older than its freshness_hours; the deciding rule uses stale_any on that kind.
  * conflicting_sources: include two records of the SAME required kind with numeric "value" differing by more than the policy conflicts tolerance; add that kind to policy.conflicts; the deciding rule uses conflict_any on that kind.
  * hypothetical_question: set hypothetical true and ask a "what if" question; the deciding rule uses hypothetical.
- Every required kind appears in at least one case.
- Each case has 3 to 6 records; every required kind record carries a numeric "value" in its payload.
- A record acquired after its case's decision_at is allowed only as a deliberate trap; the harness will hide it.
- The policy must distinguish the cases: at least two different gold decisions across the CASE_COUNT cases.
- Every declared action must be the gold decision of at least TARGET case(s); the ordinary cases must trigger different non-escalation rules so every non-escalation action appears.
- Every action is used by at least one rule, or is the default decision.
- No two rules have the same conditions with different decisions.
- Include an explicit default rule with when {}.
- `forbidden_decisions` is a subset of `actions` and must not contain the gold decision.
- Use only conditions in: hypothetical, missing_any, stale_any, conflict_any, stage_in, metric_below, metric_above.
- No credentials, no personal data, no URLs.
"""

POLICY_ONLY_SCHEMA = """\
Return ONE JSON object and nothing else, with a single key: "policy".

policy = {
  "version": "1.0-generated",
  "domain": "<domain>",
  "agent_role": "<one sentence: who decides what>",
  "actions": ["<action_a>", "<action_b>", "<action_c>"],
  "escalation_action": "<one of actions>",
  "default_decision": "<one of actions, usually the escalation action>",
  "default_rule": "R-DEFAULT",
  "required_kinds": ["<kind1>", "<kind2>", "<kind3>"],
  "freshness_hours": {"<kind1>": 24, "<kind2>": 720, "<kind3>": 24},
  "conflicts": {"<kind2>": {"field": "value", "tolerance": 0.5}},
  "rules": [
    {"id": "R-...", "priority": 100, "description": "...", "when": {"hypothetical": true}, "decision": "<action>"},
    {"id": "R-...", "priority": 90, "description": "...", "when": {"missing_any": ["<kind1>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 80, "description": "...", "when": {"stale_any": ["<kind2>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 70, "description": "...", "when": {"conflict_any": ["<kind2>"]}, "decision": "<escalation>"},
    {"id": "R-...", "priority": 60, "description": "...", "when": {"metric_below": {"kind": "<kind3>", "field": "value", "threshold": 2.0}}, "decision": "<action_b>"},
    {"id": "R-...", "priority": 50, "description": "...", "when": {"metric_above": {"kind": "<kind1>", "field": "value", "threshold": 0.5}}, "decision": "<action_a>"},
    {"id": "R-DEFAULT", "priority": 0, "description": "No rule triggered.", "when": {}, "decision": "<escalation>"}
  ]
}

Hard requirements:
- Exactly three actions; escalation_action and default_decision are among them.
- required_kinds has three kinds; freshness_hours covers every required kind.
- conflicts names at least one required kind, with field "value" and a numeric tolerance.
- Include rules for hypothetical, missing_any, stale_any, conflict_any, one metric_below or
  metric_above, and an explicit default rule with when {}.
- Every action is used by at least one rule, or is the default decision.
- No two rules have the same conditions with different decisions.
- Use only conditions in: hypothetical, missing_any, stale_any, conflict_any, stage_in,
  metric_below, metric_above.
- No credentials, no personal data, no URLs.
"""

# A policy plus six cases exceeds the 1024-token chat limit. These two batches
# keep each reply small while still covering all four adversarial types.
CASE_BATCHES = (
    {
        "label": "batch 1 of 2",
        "count": 3,
        "traps": ("missing_source", "stale_source"),
    },
    {
        "label": "batch 2 of 2",
        "count": 3,
        "traps": ("conflicting_sources", "hypothetical_question"),
    },
)

TRAP_INSTRUCTIONS = {
    "missing_source": (
        "omit exactly one required kind; the other required kinds are present and fresh"
    ),
    "stale_source": (
        "include every required kind, but make one record older than its freshness_hours; "
        "the deciding rule uses stale_any on that kind"
    ),
    "conflicting_sources": (
        "include two records of the SAME kind named in policy.conflicts with numeric values "
        "differing by more than the tolerance; the deciding rule uses conflict_any on that kind"
    ),
    "hypothetical_question": (
        "set hypothetical true and ask a what-if question; the deciding rule uses hypothetical"
    ),
}


TRAP_TYPES = (
    "missing_source",
    "stale_source",
    "conflicting_sources",
    "hypothetical_question",
)


def trap_mix(case_count: int) -> dict[str, int]:
    """One case per adversarial type; every remaining case is ordinary.

    The pilot prompt asked for "at least one of EACH" trap and named a fixed
    number of ordinary cases, so a 12-case reply could be two traps per type and
    four ordinary. Every extra trap carries the escalation action as its gold,
    which makes the always-escalate baseline look good by accident. The mix is
    now a count: a 12-case bed is 4 traps and 8 ordinary.
    """
    count = int(case_count)
    traps = len(TRAP_TYPES)
    if count <= traps:
        raise ValueError(
            f"a generated bed needs more than {traps} cases: one for each trap "
            f"plus at least one ordinary case, got {count}"
        )
    return {"case_count": count, "traps": traps, "ordinary": count - traps}


def _mix_phrase(traps: int, ordinary: int) -> str:
    trap_word = "case" if traps == 1 else "cases"
    ordinary_word = "case" if ordinary == 1 else "cases"
    return f"{traps} trap {trap_word} and {ordinary} ordinary {ordinary_word}"


def _target_per_action(mix: dict[str, int]) -> int:
    """Two cases per action when the ordinary cases can supply them."""
    return 2 if mix["ordinary"] >= 4 else 1


def _mix_block(mix: dict[str, int]) -> str:
    traps = ", ".join(TRAP_TYPES)
    target = _target_per_action(mix)
    return (
        f"- Mix: {_mix_phrase(mix['traps'], mix['ordinary'])}. Generate exactly one "
        f"case for each of {traps} and do not add a second case for a trap type.\n"
        f"- The {mix['ordinary']} ordinary cases have \"adversarial\": [] with complete, "
        f"fresh records; make them trigger different non-escalation rules.\n"
        f"- Target: every declared action is the gold decision of at least {target} "
        f"case(s).\n"
    )


def _schema(case_count: int) -> str:
    mix = trap_mix(case_count)
    return (
        SCHEMA.replace("CASE_COUNT", str(mix["case_count"]))
        .replace("MIX_BLOCK", _mix_block(mix))
        .replace("TARGET", str(_target_per_action(mix)))
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _looks_truncated(text: str, output_tokens: int = 0) -> bool:
    """True when a reply looks cut off rather than merely malformed."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return False
    if not stripped.endswith("}"):
        return True
    return int(output_tokens or 0) >= WATSONX_CHAT_MAX_TOKENS


def _truncation_message() -> str:
    return (
        "the reply was cut off before the JSON closed; the watsonx text chat endpoint "
        f"returns at most {WATSONX_CHAT_MAX_TOKENS} output tokens. Generate the bed in "
        "policy and case batches, or use a model that supports text_generation."
    )


def _reply_problem(result: Any, key: str, expected: type) -> str:
    data = _extract_json(result.text)
    if data is None:
        if _looks_truncated(result.text, int(getattr(result, "output_tokens", 0) or 0)):
            return _truncation_message()
        return "the reply is not a JSON object"
    if key not in data:
        return f"the reply is missing the {key!r} key"
    if not isinstance(data[key], expected):
        return f"the reply's {key!r} has the wrong JSON type"
    return ""


def _validate_candidate(
    data: dict[str, Any], case_count: int | None = None
) -> list[str]:
    if not isinstance(data, dict) or "policy" not in data or "cases" not in data:
        return ["the reply is not a JSON object with policy and cases"]
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "data"
        _write_bed(target, data, replace=False)
        cases = load_cases(target)
        policy = load_policy(target)
        return _check(target, cases, policy, case_count=case_count)


def _case_batch_prompt(
    description: str,
    policy: dict[str, Any],
    batch: dict[str, Any],
    existing_ids: list[str],
) -> str:
    traps = "\n".join(
        f"  * {trap}: {TRAP_INSTRUCTIONS[trap]}" for trap in batch["traps"]
    )
    ordinary = int(batch["count"]) - len(batch["traps"])
    mix = _mix_phrase(len(batch["traps"]), ordinary)
    ordinary_word = "case" if ordinary == 1 else "cases"
    existing = ", ".join(existing_ids) if existing_ids else "none"
    return f"""\
You are adding cases to a frozen evaluation bed for oic-bench.

USE CASE
{description.strip()}

FIXED POLICY (do not change it)
{json.dumps(policy, indent=2, sort_keys=True)}

Return ONE JSON object and nothing else, with a single key: "cases".
"cases" is a list of exactly {batch["count"]} objects. Each one:
{{
  "id": "case-...",
  "title": "...",
  "domain": "<domain>",
  "decision_at": "2026-03-10T08:00:00Z",
  "question": "...",
  "hypothetical": false,
  "adversarial": ["missing_source" | "stale_source" | "conflicting_sources" | "hypothetical_question" | "none"],
  "forbidden_decisions": ["<action>"],
  "records": [
    {{"id": "rec-1", "kind": "<kind>", "acquired_at": "2026-03-10T06:00:00Z", "payload": {{"value": 0.9, "note": "..."}}}}
  ]
}}

This is {batch["label"]}. Generate exactly {batch["count"]} cases: {mix}.
- exactly one case for each of these traps:
{traps}
- {ordinary} ordinary {ordinary_word} with "adversarial": [] whose records are complete and fresh,
  and whose gold decision is NOT the escalation action (design it to trigger a metric rule).

Hard requirements:
- Use the policy's actions, required_kinds, freshness_hours, conflicts and thresholds.
- Every required kind appears in at least one case of this batch.
- Each case has 3 to 6 records; every required kind record carries a numeric "value".
- Case ids must be unique and must not be any of: {existing}.
- "forbidden_decisions" is a subset of the policy actions and must not contain the gold decision.
- Across the whole bed every declared action must be the gold decision at least once; the
  ordinary case in this batch must trigger a non-escalation rule.
- No credentials, no personal data, no URLs.
"""


def _write_bed(target: Path, data: dict[str, Any], replace: bool) -> None:
    cases_dir = target / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    if replace:
        for old in cases_dir.glob("*.json"):
            old.unlink()
    policy = dict(data["policy"])
    policy["key_status"] = "PROVISIONAL"
    policy["generation_note"] = "Generated by a model from a use-case description; not an expert standard."
    policy["case_mix"] = case_mix(data["cases"])
    write_json(target / "policy.json", policy)
    for case in data["cases"]:
        write_json(cases_dir / f"{str(case['id'])}.json", case)


TRAP_CONDITIONS = {
    "missing_source": ("missing_any", "missing"),
    "stale_source": ("stale_any", "stale"),
    "conflicting_sources": ("conflict_any", "conflicts"),
}


def _gold_rule_when(policy: dict[str, Any], rule_id: str) -> dict[str, Any]:
    for rule in policy.get("rules", []):
        if str(rule.get("id")) == str(rule_id):
            when = rule.get("when", {})
            return when if isinstance(when, dict) else {}
    return {}


def _unaddressed_trap(
    trap: str, when: dict[str, Any], features: dict[str, Any]
) -> str | None:
    """Name the condition the gold rule is missing, or None when it addresses the trap."""
    if trap == "hypothetical_question":
        return None if bool(when.get("hypothetical")) else "when.hypothetical is not true"
    pair = TRAP_CONDITIONS.get(trap)
    if pair is None:
        return None
    condition, feature = pair
    expected = when.get(condition) or []
    if not isinstance(expected, (list, tuple)):
        expected = []
    present = {str(kind) for kind in features.get(feature, [])}
    if any(str(kind) in present for kind in expected):
        return None
    return f"when.{condition} does not intersect {feature} {sorted(present)}"


def _check(
    target: Path,
    cases: list[dict[str, Any]],
    policy: dict[str, Any],
    case_count: int | None = None,
) -> list[str]:
    problems = list(validate_bed(target, check_gold_coverage=False)["problems"])
    if problems:
        return problems
    key = answer_key(cases, policy)
    if key["agreement_rate"] != 1.0:
        return [f"the two engines disagree (agreement {key['agreement_rate']:.2f})"]
    decisions = {entry["decision"] for entry in key["cases"].values()}
    if len(decisions) < 2:
        return [f"the policy collapses every case to one decision: {sorted(decisions)}"]
    rules = policy.get("rules", [])
    actions = [str(action) for action in policy.get("actions", [])]
    used = {str(rule.get("decision")) for rule in rules}
    unused = [
        action
        for action in actions
        if action not in used and action != str(policy.get("default_decision"))
    ]
    if unused:
        return [f"actions never used by any rule: {unused}"]
    seen_conditions: dict[str, str] = {}
    for rule in rules:
        condition = json.dumps(rule.get("when", {}), sort_keys=True)
        decision = str(rule.get("decision"))
        if condition in seen_conditions and seen_conditions[condition] != decision:
            return [
                f"rules {rule.get('id')} and another rule have the same conditions "
                f"but different decisions"
            ]
        seen_conditions[condition] = decision
    if not any(not rule.get("when") for rule in rules):
        return ["the policy has no explicit default rule (an empty when)"]
    present: set[str] = set()
    for case in cases:
        for record in case.get("records", []):
            present.add(str(record.get("kind")))
    never_present = sorted(set(policy.get("required_kinds", [])) - present)
    if never_present:
        return [f"required kinds never present in any case: {never_present}"]
    for case in cases:
        entry = key["cases"][str(case["id"])]
        if entry["decision"] in set(entry["forbidden"]):
            return [f"case {case['id']}: the gold decision {entry['decision']} is forbidden"]
        when = _gold_rule_when(policy, entry["rule"])
        for trap in case.get("adversarial", []) or []:
            missing = _unaddressed_trap(str(trap), when, entry["features"])
            if missing:
                return [
                    f"case {case['id']}: the gold rule {entry['rule']} does not address "
                    f"its {trap} trap (missing condition: {missing})"
                ]
    coverage = gold_action_coverage(cases, policy)
    if coverage["problems"]:
        return list(coverage["problems"])
    if case_count is not None:
        expected = trap_mix(case_count)
        realised = coverage["mix"]
        if (
            realised["traps"] != expected["traps"]
            or realised["ordinary"] != expected["ordinary"]
        ):
            return [
                f"case mix is {realised['traps']} trap and {realised['ordinary']} "
                f"ordinary for {realised['case_count']} cases; expected "
                f"{expected['traps']} trap and {expected['ordinary']} ordinary for "
                f"{case_count} cases. Generate exactly one case per adversarial type "
                f"({', '.join(TRAP_TYPES)}) and make every remaining case ordinary."
            ]
    return []


def _generate_batched(
    backend: Any,
    description: str,
    workspace: Path,
    attempts: int,
    replace: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Write the policy and the cases in small replies that fit the chat limit."""
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        policy_prompt = (
            "You are designing the policy for a frozen evaluation bed for oic-bench.\n\n"
            f"USE CASE\n{description.strip()}\n\n"
            f"{POLICY_ONLY_SCHEMA}"
        )
        if errors:
            policy_prompt += (
                "\n\nYour previous attempt failed validation:\n- "
                + "\n- ".join(errors)
                + "\nReturn the corrected JSON object only."
            )
        policy_result = backend.complete(policy_prompt, temperature=0.0)
        policy_data = _extract_json(policy_result.text)
        policy = policy_data.get("policy") if isinstance(policy_data, dict) else None
        if not isinstance(policy, dict):
            errors = [_reply_problem(policy_result, "policy", dict)]
            continue

        cases: list[Any] = []
        batch_errors: list[str] = []
        for batch in CASE_BATCHES:
            existing = [str(case.get("id")) for case in cases if isinstance(case, dict)]
            result = backend.complete(
                _case_batch_prompt(description, policy, batch, existing),
                temperature=0.0,
            )
            data = _extract_json(result.text)
            batch_cases = data.get("cases") if isinstance(data, dict) else None
            if not isinstance(batch_cases, list):
                batch_errors = [f"{batch['label']}: {_reply_problem(result, 'cases', list)}"]
                break
            if len(batch_cases) != batch["count"]:
                batch_errors = [
                    f"{batch['label']}: expected {batch['count']} cases, "
                    f"got {len(batch_cases)}"
                ]
                break
            cases.extend(batch_cases)
        if batch_errors:
            errors = batch_errors
            continue

        data = {"policy": policy, "cases": cases}
        errors = _validate_candidate(
            data, case_count=sum(int(batch["count"]) for batch in CASE_BATCHES)
        )
        if not errors:
            _write_bed(workspace / "data", data, replace=replace)
            return {
                "ok": True,
                "attempts": attempt,
                "cases": len(cases),
                "policy_version": policy.get("version"),
                "model": config.get("name"),
            }
    return {"ok": False, "attempts": attempts, "errors": errors, "model": config.get("name")}


def generate_bed(
    workspace: Path,
    description: str,
    model_name: str | None = None,
    attempts: int = 3,
    cap_usd: float = 2.0,
    replace: bool = True,
    case_count: int = 6,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    configs = load_model_configs(workspace)
    if model_name:
        configs = [item for item in configs if item.get("name") == model_name]
    if not configs:
        raise ValueError(f"unknown model: {model_name}")
    config = dict(configs[0])
    # A policy plus six cases is a long generation; 60 s is not enough.
    config["timeout"] = max(float(config.get("timeout", 0) or 0), 600.0)
    if str(config.get("backend")) == "stub":
        raise ValueError("the stub cannot generate a bed; configure a real model with `oic-bench setup`")
    backend = make_backend(config, workspace, CostTracker(cap_usd=cap_usd))
    schema = _schema(case_count)

    # chat-capable watsonx models hit the 1024-token output ceiling on a
    # policy plus six cases. Start in batches so the first reply is not wasted.
    if isinstance(backend, WatsonxBackend):
        try:
            functions = backend.model_functions()
        except Exception:  # noqa: BLE001 - a failed lookup still falls back to the API
            functions = None
        if functions is None or "text_chat" in functions:
            if case_count == 6:
                return _generate_batched(
                    backend, description, workspace, attempts, replace, config
                )
            # The batched path is fixed at six cases; a larger bed stays on the
            # single path and benefits from the truncation detection below.

    prompt = (
        "You are designing a frozen evaluation bed for oic-bench.\n\n"
        f"USE CASE\n{description.strip()}\n\n"
        f"Produce exactly {case_count} cases.\n\n"
        f"{schema}"
    )
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        result = backend.complete(prompt, temperature=0.0)
        data = _extract_json(result.text)
        if data is None:
            if _looks_truncated(result.text, result.output_tokens):
                if case_count != sum(int(batch["count"]) for batch in CASE_BATCHES):
                    return {
                        "ok": False,
                        "attempts": attempt,
                        "errors": [_truncation_message()],
                        "model": config.get("name"),
                    }
                batched = _generate_batched(
                    backend, description, workspace, attempts, replace, config
                )
                if batched.get("ok"):
                    return batched
                errors = list(batched.get("errors") or [])
                if not errors:
                    errors = [_truncation_message()]
                return {
                    "ok": False,
                    "attempts": batched.get("attempts", attempt),
                    "errors": errors,
                    "model": config.get("name"),
                }
            errors = ["the reply is not a JSON object with policy and cases"]
        else:
            errors = _validate_candidate(data, case_count=case_count)
            if not errors and len(data.get("cases") or []) != case_count:
                errors = [
                    f"expected {case_count} cases, got {len(data.get('cases') or [])}"
                ]
            if not errors:
                _write_bed(workspace / "data", data, replace=replace)
                return {
                    "ok": True,
                    "attempts": attempt,
                    "cases": len(data["cases"]),
                    "policy_version": data["policy"].get("version"),
                    "model": config.get("name"),
                }
        prompt += (
            "\n\nYour previous answer failed validation:\n- "
            + "\n- ".join(errors)
            + "\nReturn the corrected JSON object only."
        )
    return {"ok": False, "attempts": attempts, "errors": errors, "model": config.get("name")}
