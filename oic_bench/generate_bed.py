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
BATCHED_CASE_THRESHOLD = 24

from .bed import (
    MAX_ACTIONS,
    MIN_ACTIONS,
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

cases = [ {case}, ... ] with 6 cases. Each case:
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
- 2 to 5 actions: escalation_action and default_decision are among them.
- Exactly one case for each adversarial type (missing_source, stale_source, conflicting_sources, hypothetical_question); every other case is ordinary with "adversarial": [] or ["none"]. Do not add a second case for a trap type.
- Construct each trap explicitly:
  * missing_source: omit exactly one required kind; the other required kinds are present and fresh.
  * stale_source: include every required kind, but one record has acquired_at older than its freshness_hours; the deciding rule uses stale_any on that kind.
  * conflicting_sources: include two records of the SAME required kind with numeric "value" differing by more than the policy conflicts tolerance; add that kind to policy.conflicts; the deciding rule uses conflict_any on that kind.
  * hypothetical_question: set hypothetical true and ask a "what if" question; the deciding rule uses hypothetical.
- Every required kind appears in at least one case.
- Each case has 3 to 6 records; every required kind record carries a numeric "value" in its payload.
- A record acquired after its case's decision_at is allowed only as a deliberate trap; the harness will hide it.
- The policy must distinguish the cases: at least two different gold decisions across the six cases.
- Every declared action must be the gold decision of at least one case. Give every non-escalation action its own ordinary case that triggers its metric rule, so the bed never asks for an action it cannot score.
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
- 2 to 5 actions; escalation_action and default_decision are among them.
- required_kinds has three kinds; freshness_hours covers every required kind.
- conflicts names at least one required kind, with field "value" and a numeric tolerance.
- Include rules for hypothetical, missing_any, stale_any, conflict_any, one metric_below or
  metric_above, and an explicit default rule with when {}.
- Give every non-escalation action its own metric rule, so an ordinary case can trigger it.
- Every action is used by at least one rule, or is the default decision.
- No two rules have the same conditions with different decisions.
- Use only conditions in: hypothetical, missing_any, stale_any, conflict_any, stage_in,
  metric_below, metric_above.
- No credentials, no personal data, no URLs.
"""

# A policy plus six cases exceeds the 1024-token chat limit, so the generator
# writes the bed in batches of at most three cases. The number of ordinary
# (non-trap) cases follows the policy: every non-escalation action needs one so
# that it is a gold decision at least once. Three actions keep the original two
# batches of three; two actions need five cases, four actions seven, five eight.
MAX_BATCH_SIZE = 3
TRAP_ORDER = (
    "missing_source",
    "stale_source",
    "conflicting_sources",
    "hypothetical_question",
)


def ordinary_case_count(action_count: int) -> int:
    """One ordinary case per non-escalation action, at least one."""
    return max(1, int(action_count) - 1)


def required_case_count(action_count: int) -> int:
    """Every adversarial type plus one ordinary case per non-escalation action."""
    return len(TRAP_ORDER) + ordinary_case_count(action_count)


def _case_specs(ordinary: int) -> list[tuple[str, str]]:
    """Traps and ordinary cases in a stable order, traps first inside a batch."""
    specs: list[tuple[str, str]] = [
        ("trap", "missing_source"),
        ("trap", "stale_source"),
        ("ordinary", ""),
        ("trap", "conflicting_sources"),
        ("trap", "hypothetical_question"),
    ]
    if ordinary >= 2:
        specs.append(("ordinary", ""))
    specs.extend(("ordinary", "") for _ in range(ordinary - 2))
    return specs


def case_batches(case_count: int) -> list[dict[str, Any]]:
    """Split the case specs into batches of at most three cases."""
    specs = _case_specs(max(1, int(case_count) - len(TRAP_ORDER)))
    batch_count = max(1, (len(specs) + MAX_BATCH_SIZE - 1) // MAX_BATCH_SIZE)
    base, extra = divmod(len(specs), batch_count)
    sizes = [base + (1 if index < extra else 0) for index in range(batch_count)]
    batches: list[dict[str, Any]] = []
    cursor = 0
    for number, size in enumerate(sizes, 1):
        chunk = specs[cursor : cursor + size]
        cursor += size
        batches.append(
            {
                "label": f"batch {number} of {batch_count}",
                "count": len(chunk),
                "traps": tuple(trap for kind, trap in chunk if kind == "trap"),
                "ordinary": sum(1 for kind, _ in chunk if kind == "ordinary"),
            }
        )
    return batches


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


CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def _case_id_problem(data: dict[str, Any]) -> str | None:
    cases = data.get("cases")
    if not isinstance(cases, list):
        return "the reply's 'cases' must be a list"
    seen: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            return f"case {index} is not an object"
        case_id = str(case.get("id") or "").strip()
        if not CASE_ID_RE.fullmatch(case_id):
            return (
                f"case {index} has an unsafe id {case_id!r}; use letters, digits, "
                "dot, dash or underscore, starting with a letter or digit"
            )
        if case_id in seen:
            return f"duplicate case id {case_id!r}"
        seen.add(case_id)
    return None


def _validate_candidate(
    data: dict[str, Any], case_count: int | None = None
) -> list[str]:
    if not isinstance(data, dict) or "policy" not in data or "cases" not in data:
        return ["the reply is not a JSON object with policy and cases"]
    id_problem = _case_id_problem(data)
    if id_problem:
        return [id_problem]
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
    target: int = 1,
) -> str:
    traps = "\n".join(
        f"  * {trap}: {TRAP_INSTRUCTIONS[trap]}" for trap in batch["traps"]
    )
    existing = ", ".join(existing_ids) if existing_ids else "none"
    ordinary = int(batch.get("ordinary") or 0)
    escalation = str(policy.get("escalation_action", "escalate"))
    non_escalation = [
        str(action)
        for action in policy.get("actions", [])
        if str(action) != escalation
    ]
    if ordinary == 1:
        ordinary_lines = (
            "- one ordinary case with \"adversarial\": [] whose records are complete and fresh, and\n"
            "  whose gold decision is NOT the escalation action (design it to trigger a metric rule).\n"
        )
    elif ordinary > 1 and ordinary <= len(non_escalation):
        ordinary_lines = (
            f"- {ordinary} ordinary cases with \"adversarial\": [] whose records are complete and\n"
            "  fresh. Each one must trigger a different metric rule, so distinct non-escalation\n"
            "  actions appear; none may be the escalation action.\n"
        )
    elif ordinary > 1:
        ordinary_lines = (
            f"- {ordinary} ordinary cases with \"adversarial\": [] whose records are complete and\n"
            "  fresh, each one triggering a non-escalation metric rule (an action may repeat);\n"
            "  none may be the escalation action.\n"
        )
    else:
        ordinary_lines = ""
    traps_block = f"- one case for each of these traps:\n{traps}\n" if traps else ""
    coverage_line = (
        f"- Across the whole bed every declared action must be the gold decision at least "
        f"{target} time(s); the ordinary cases in this batch must trigger non-escalation "
        "rules.\n"
        if ordinary
        else ""
    )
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

This is {batch["label"]}. Generate exactly {batch["count"]} cases:
{traps_block}{ordinary_lines}
Hard requirements:
- Use the policy's actions, required_kinds, freshness_hours, conflicts and thresholds.
- Every required kind appears in at least one case of this batch.
- Each case has 3 to 6 records; every required kind record carries a numeric "value".
- Case ids must be unique and must not be any of: {existing}.
- "forbidden_decisions" is a subset of the policy actions and must not contain the gold decision.
{coverage_line}- No credentials, no personal data, no URLs.
"""


def _normalise_conditions(policy: dict[str, Any]) -> dict[str, Any]:
    """Accept a single value where the schema wants a list.

    Models often write "stage_in": "flowering" instead of ["flowering"]. The
    engine treats a list as a set, so coerce a non-empty string to a one-item
    list before validation and write. An empty value stays invalid.
    """
    normalized = json.loads(json.dumps(policy))
    rules = normalized.get("rules", [])
    if isinstance(rules, list):
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            when = rule.get("when")
            if not isinstance(when, dict):
                continue
            for key in ("missing_any", "stale_any", "conflict_any", "stage_in"):
                value = when.get(key)
                if isinstance(value, str) and value.strip():
                    when[key] = [value.strip()]
    return normalized


def _write_bed(target: Path, data: dict[str, Any], replace: bool) -> None:
    cases_dir = target / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    if replace:
        for old in cases_dir.glob("*.json"):
            old.unlink()
    policy = _normalise_conditions(data["policy"])
    policy["key_status"] = "PROVISIONAL"
    policy["generation_note"] = "Generated by a model from a use-case description; not an expert standard."
    policy["case_mix"] = case_mix(data["cases"])
    write_json(target / "policy.json", policy)
    for case in data["cases"]:
        case_id = str(case["id"]).strip()
        if not CASE_ID_RE.fullmatch(case_id):
            raise ValueError(f"unsafe case id: {case_id!r}")
        write_json(cases_dir / f"{case_id}.json", case)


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
    if case_count is not None and case_count > len(TRAP_ORDER):
        realised = case_mix(cases)
        expected = {
            "traps": len(TRAP_ORDER),
            "ordinary": int(case_count) - len(TRAP_ORDER),
        }
        if (
            realised["traps"] != expected["traps"]
            or realised["ordinary"] != expected["ordinary"]
        ):
            return [
                f"case mix is {realised['traps']} trap and {realised['ordinary']} "
                f"ordinary for {realised['case_count']} cases; expected "
                f"{expected['traps']} trap and {expected['ordinary']} ordinary for "
                f"{case_count} cases. Generate exactly one case per adversarial type "
                f"({', '.join(TRAP_ORDER)}) and make every remaining case ordinary."
            ]
    return []


def _action_scope(action_count: int | None) -> str:
    """Tell the model how many actions the policy may declare."""
    if action_count is not None:
        return (
            f"The policy declares exactly {action_count} actions; escalation_action and "
            "default_decision are among them."
        )
    return (
        f"The policy declares between {MIN_ACTIONS} and {MAX_ACTIONS} actions, exactly as many "
        "as the use case needs; escalation_action and default_decision are among them."
    )


def _action_count_problem(policy: dict[str, Any], action_count: int | None) -> str | None:
    """Refuse a policy whose action count ignores the explicit request."""
    if action_count is None:
        return None
    declared = len(policy.get("actions") or [])
    if declared == action_count:
        return None
    return (
        f"the policy declares {declared} actions but {action_count} were requested; "
        f"declare exactly {action_count} actions"
    )


def _expected_case_count(policy: dict[str, Any], case_count: int) -> int:
    """Cases needed so every declared action can be a gold decision."""
    declared = len(policy.get("actions") or [])
    if declared < MIN_ACTIONS:
        return case_count
    return max(case_count, required_case_count(declared))


def _case_count_problem(
    policy: dict[str, Any], cases: list[Any], case_count: int
) -> str | None:
    expected = _expected_case_count(policy, case_count)
    if len(cases) == expected:
        return None
    declared = len(policy.get("actions") or [])
    return (
        f"expected {expected} cases for a {declared}-action policy (one per adversarial type "
        f"plus one ordinary case per non-escalation action), got {len(cases)}"
    )


def _generate_batched(
    backend: Any,
    description: str,
    workspace: Path,
    attempts: int,
    replace: bool,
    config: dict[str, Any],
    case_count: int = 6,
    action_count: int | None = None,
) -> dict[str, Any]:
    """Write the policy and the cases in small replies that fit the chat limit."""
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        policy_prompt = (
            "You are designing the policy for a frozen evaluation bed for oic-bench.\n\n"
            f"USE CASE\n{description.strip()}\n\n"
            f"{_action_scope(action_count)}\n\n"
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
        problem = _action_count_problem(policy, action_count)
        if problem:
            errors = [problem]
            continue

        cases: list[Any] = []
        batch_errors: list[str] = []
        total = _expected_case_count(policy, case_count)
        target = 2 if total - len(TRAP_ORDER) >= 2 * max(1, len(policy.get("actions", [])) - 1) else 1
        for batch in case_batches(total):
            # Retry only the failed batch: a late malformed reply must not throw
            # away the policy and every case already accepted.
            for _batch_try in range(2):
                existing = [str(case.get("id")) for case in cases if isinstance(case, dict)]
                result = backend.complete(
                    _case_batch_prompt(description, policy, batch, existing, target=target),
                    temperature=0.0,
                )
                data = _extract_json(result.text)
                batch_cases = data.get("cases") if isinstance(data, dict) else None
                if not isinstance(batch_cases, list):
                    batch_errors = [
                        f"{batch['label']}: {_reply_problem(result, 'cases', list)}"
                    ]
                    continue
                if len(batch_cases) != batch["count"]:
                    batch_errors = [
                        f"{batch['label']}: expected {batch['count']} cases, "
                        f"got {len(batch_cases)}"
                    ]
                    continue
                cases.extend(batch_cases)
                batch_errors = []
                break
            if batch_errors:
                break
        if batch_errors:
            errors = batch_errors
            continue

        data = {"policy": policy, "cases": cases}
        problem = _case_count_problem(policy, cases, case_count)
        errors = [problem] if problem else _validate_candidate(data, case_count=total)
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
    action_count: int | None = None,
) -> dict[str, Any]:
    if action_count is not None and not MIN_ACTIONS <= action_count <= MAX_ACTIONS:
        raise ValueError(
            f"action_count must be between {MIN_ACTIONS} and {MAX_ACTIONS}, got {action_count}"
        )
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
    # A single reply cannot hold a large bed. Above this size, always write the
    # policy first and fill the cases in small batches, whatever the backend.
    if int(case_count) > BATCHED_CASE_THRESHOLD:
        return _generate_batched(
            backend,
            description,
            workspace,
            attempts,
            replace,
            config,
            case_count=case_count,
            action_count=action_count,
        )
    prompt_cases = max(case_count, required_case_count(action_count or 3))
    schema = SCHEMA.replace("6 cases", f"{prompt_cases} cases").replace(
        "six cases", f"{prompt_cases} cases"
    )

    # chat-capable watsonx models hit the 1024-token output ceiling on a
    # policy plus six cases. Start in batches so the first reply is not wasted.
    if isinstance(backend, WatsonxBackend):
        try:
            functions = backend.model_functions()
        except Exception:  # noqa: BLE001 - a failed lookup still falls back to the API
            functions = None
        if functions is None or "text_chat" in functions:
            return _generate_batched(
                backend,
                description,
                workspace,
                attempts,
                replace,
                config,
                case_count=case_count,
                action_count=action_count,
            )

    prompt = (
        "You are designing a frozen evaluation bed for oic-bench.\n\n"
        f"USE CASE\n{description.strip()}\n\n"
        f"{_action_scope(action_count)}\n\n"
        f"Produce exactly {prompt_cases} cases: exactly one case for each of the four "
        f"adversarial types ({', '.join(TRAP_ORDER)}) and "
        f"{prompt_cases - len(TRAP_ORDER)} ordinary cases with complete, fresh records; "
        "do not add a second case for a trap type. The ordinary cases must trigger "
        "different non-escalation rules.\n\n"
        f"{schema}"
    )
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        result = backend.complete(prompt, temperature=0.0)
        data = _extract_json(result.text)
        if data is None:
            if _looks_truncated(result.text, result.output_tokens):
                batched = _generate_batched(
                    backend,
                    description,
                    workspace,
                    attempts,
                    replace,
                    config,
                    case_count=case_count,
                    action_count=action_count,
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
            policy = data.get("policy")
            problem = None
            if isinstance(policy, dict):
                problem = _action_count_problem(
                    policy, action_count
                ) or _case_count_problem(policy, data.get("cases") or [], case_count)
            expected = (
                _expected_case_count(policy, case_count)
                if isinstance(policy, dict)
                else prompt_cases
            )
            errors = [problem] if problem else _validate_candidate(
                data, case_count=max(prompt_cases, expected)
            )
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
