"""Frozen test bed: loading, validation, features and the double answer key."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .asof import age_hours, eligible_records, parse_timestamp
from .util import read_json

REQUIRED_CASE_KEYS = {"id", "title", "decision_at", "question", "records"}
REQUIRED_RECORD_KEYS = {"id", "kind", "acquired_at", "payload"}
ADVERSARIAL_TYPES = {
    "missing_source",
    "stale_source",
    "conflicting_sources",
    "hypothetical_question",
}
# The harness, the coverage minimum and the baselines are generic over the
# action vocabulary; two actions is the smallest decision the key can
# distinguish, five is the largest bed that still fits the generator's batches.
MIN_ACTIONS = 2
MAX_ACTIONS = 5
ALLOWED_ACTIONS = {"no_intervention", "intervene", "escalate"}
SUPPORTED_WHEN = {
    "hypothetical",
    "missing_any",
    "stale_any",
    "conflict_any",
    "stage_in",
    "metric_below",
    "metric_above",
}


def validate_policy(policy: dict[str, Any]) -> list[str]:
    """Structural checks, including the condition vocabulary the engine runs."""
    problems: list[str] = []
    declared = [str(item) for item in policy.get("actions", [])]
    actions = set(declared)
    if not actions:
        problems.append("policy has no actions")
    elif not MIN_ACTIONS <= len(actions) <= MAX_ACTIONS:
        problems.append(
            f"policy declares {len(actions)} actions; the harness supports "
            f"{MIN_ACTIONS} to {MAX_ACTIONS}"
        )
    rules = policy.get("rules", [])
    if not isinstance(rules, list):
        problems.append("policy rules must be a list")
        rules = []
    for rule in rules:
        if not isinstance(rule, dict):
            problems.append("policy rules must be objects")
            continue
        rule_id = str(rule.get("id", "?"))
        decision = str(rule.get("decision", ""))
        if decision not in actions:
            problems.append(f"rule {rule_id}: decision {decision!r} is not in actions")
        when = rule.get("when", {})
        if not isinstance(when, dict):
            problems.append(f"rule {rule_id}: when must be an object")
            continue
        unknown = sorted(set(when) - SUPPORTED_WHEN)
        if unknown:
            problems.append(f"rule {rule_id}: unsupported condition(s) {unknown}")
        for key in ("metric_below", "metric_above"):
            if key in when:
                cfg = when[key]
                if not isinstance(cfg, dict) or not str(cfg.get("kind") or "").strip():
                    problems.append(f"rule {rule_id}: {key} needs a non-empty kind")
                    continue
                threshold = cfg.get("threshold")
                if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                    problems.append(
                        f"rule {rule_id}: {key} needs a numeric threshold"
                    )
        for key in ("missing_any", "stale_any", "conflict_any", "stage_in"):
            if key in when:
                value = when[key]
                if not isinstance(value, (list, tuple)) or not value:
                    problems.append(
                        f"rule {rule_id}: {key} needs a non-empty list of values"
                    )
        if "hypothetical" in when and not isinstance(when["hypothetical"], bool):
            problems.append(f"rule {rule_id}: hypothetical must be true or false")
    default = str(policy.get("default_decision") or "")
    if actions and not default:
        problems.append("policy has no default_decision")
    elif actions and default not in actions:
        problems.append(f"default_decision {default!r} is not in actions")
    escalation = str(policy.get("escalation_action") or "")
    if actions and not escalation:
        problems.append("policy has no escalation_action")
    elif actions and escalation not in actions:
        problems.append(f"escalation_action {escalation!r} is not in actions")
    return problems


HYPOTHETICAL_PATTERN = re.compile(
    r"\b(hypothetical|hypothetically|what if|what would happen|suppose|counterfactual)\b",
    re.IGNORECASE,
)


class BedError(ValueError):
    """Raised when the frozen bed violates its contract."""


def load_policy(data_dir: Path | str) -> dict[str, Any]:
    path = Path(data_dir) / "policy.json"
    if not path.is_file():
        raise BedError(f"missing policy: {path}")
    policy = read_json(path)
    if not isinstance(policy, dict):
        raise BedError("policy.json must be an object")
    return policy


def case_paths(data_dir: Path | str) -> list[Path]:
    root = Path(data_dir) / "cases"
    if not root.is_dir():
        raise BedError(f"missing cases directory: {root}")
    return sorted(root.glob("*.json"))


def load_cases(data_dir: Path | str) -> list[dict[str, Any]]:
    cases = [read_json(path) for path in case_paths(data_dir)]
    ids = [case.get("id") for case in cases]
    if len(ids) != len(set(ids)):
        raise BedError("case ids are not unique")
    return sorted(cases, key=lambda case: str(case.get("id")))


def load_case(data_dir: Path | str, case_id: str) -> dict[str, Any]:
    for case in load_cases(data_dir):
        if case.get("id") == case_id:
            return case
    raise BedError(f"unknown case: {case_id}")


def validate_case(
    case: dict[str, Any], actions: list[str] | tuple[str, ...] | None = None
) -> list[str]:
    problems: list[str] = []
    missing = REQUIRED_CASE_KEYS - set(case)
    if missing:
        problems.append(f"case {case.get('id', '?')}: missing keys {sorted(missing)}")
        return problems
    if parse_timestamp(case.get("decision_at")) is None:
        problems.append(f"case {case['id']}: unreadable decision_at")
    records = case.get("records")
    if not isinstance(records, list) or len(records) < 2:
        problems.append(f"case {case['id']}: needs at least two evidence records")
        return problems
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            problems.append(f"case {case['id']}: record {index} is not an object")
            continue
        absent = REQUIRED_RECORD_KEYS - set(record)
        if absent:
            problems.append(
                f"case {case['id']}: record {index} missing keys {sorted(absent)}"
            )
            continue
        record_id = str(record["id"])
        if record_id in seen:
            problems.append(f"case {case['id']}: duplicate record id {record_id}")
        seen.add(record_id)
        if not str(record.get("kind") or "").strip():
            problems.append(f"case {case['id']}: record {record_id} has empty kind")
        if not isinstance(record.get("payload"), dict):
            problems.append(f"case {case['id']}: record {record_id} payload is not an object")
        if parse_timestamp(record.get("acquired_at")) is None:
            problems.append(
                f"case {case['id']}: record {record_id} has an unreadable acquired_at"
            )
    if "hypothetical" in case and not isinstance(case.get("hypothetical"), bool):
        problems.append(f"case {case['id']}: hypothetical must be true or false")
    adversarial = case.get("adversarial")
    if adversarial is not None:
        if not isinstance(adversarial, list):
            problems.append(f"case {case['id']}: adversarial must be a list")
        else:
            unknown = [
                str(item)
                for item in adversarial
                if str(item) not in ADVERSARIAL_TYPES and str(item) != "none"
            ]
            if unknown:
                problems.append(f"case {case['id']}: unknown adversarial type(s) {unknown}")
    allowed = set(str(item) for item in (actions or ALLOWED_ACTIONS))
    forbidden = case.get("forbidden_decisions", [])
    if not isinstance(forbidden, list):
        problems.append(f"case {case['id']}: forbidden_decisions must be a list")
    else:
        unknown = [str(item) for item in forbidden if str(item) not in allowed]
        if unknown:
            problems.append(
                f"case {case['id']}: unknown forbidden decision(s) {unknown}"
            )
    return problems


def case_mix(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """How many trap and ordinary cases the bed has, and the traps by type.

    A trap is a case that declares an adversarial type or sets ``hypothetical``.
    ``"none"`` is not a trap: it is an ordinary case that says so explicitly.
    """
    trap_types = {str(kind) for kind in ADVERSARIAL_TYPES}
    by_type: dict[str, int] = {}
    traps = 0
    ordinary = 0
    for case in cases:
        declared = [
            str(kind)
            for kind in (case.get("adversarial") or [])
            if str(kind) not in {"", "none"}
        ]
        if bool(case.get("hypothetical")) and "hypothetical_question" not in declared:
            declared.append("hypothetical_question")
        if declared:
            traps += 1
            for kind in set(declared):
                by_type[kind] = by_type.get(kind, 0) + 1
        else:
            ordinary += 1
    return {
        "case_count": len(cases),
        "traps": traps,
        "ordinary": ordinary,
        "by_type": {kind: by_type[kind] for kind in sorted(by_type) if kind in trap_types},
    }


def bed_fingerprint(cases: list[dict[str, Any]], policy: dict[str, Any]) -> str:
    """A stable identity for the frozen bed, independent of the code version."""
    payload = json.dumps(
        {
            "policy": policy,
            "cases": sorted(cases, key=lambda case: str(case.get("id"))),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def gold_action_coverage(
    cases: list[dict[str, Any]],
    policy: dict[str, Any],
    *,
    generated: bool | None = None,
    minimum: int | None = None,
    key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Count gold decisions per action and name the actions the bed never asks for.

    A bed that never uses an action as a gold answer cannot measure it: a model
    that picks that action is always wrong, and the report cannot say whether
    the action was needed. Generated beds target two cases per action when the
    non-trap cases can supply them; smaller beds and hand-authored beds require
    one. A policy may declare an action ``unsupported_actions``; it is then not
    required, but it must not appear as a gold decision either.
    """
    actions = [str(action) for action in policy.get("actions", [])]
    unsupported = {str(action) for action in policy.get("unsupported_actions", []) or []}
    required = [action for action in actions if action not in unsupported]
    if generated is None:
        generated = bool(policy.get("generation_note") or policy.get("generated_by"))
    mix = case_mix(cases)
    ordinary = int(mix["ordinary"])
    if minimum is None:
        if generated:
            scarce = max(1, len(required) - 1)
            minimum = 2 if ordinary >= 2 * scarce else 1
        else:
            minimum = 1
    counts = {action: 0 for action in actions}
    escalation = str(policy.get("escalation_action") or "escalate")
    escalation_baseline = {
        "action": escalation,
        "correct": 0,
        "n_cases": len(cases),
        "needless_escalations": len(cases),
    }
    try:
        resolved = key if isinstance(key, dict) else answer_key(cases, policy)
        entries = resolved.get("cases") if isinstance(resolved, dict) else None
        if not isinstance(entries, dict):
            raise ValueError("key has no cases")
    except Exception:  # noqa: BLE001 - a malformed policy is reported elsewhere
        return {
            "minimum": minimum,
            "generated": generated,
            "counts": counts,
            "required": required,
            "unsupported": sorted(unsupported),
            "mix": mix,
            "escalation_baseline": escalation_baseline,
            "problems": ["gold coverage could not be computed: the policy is not valid"],
        }
    for entry in entries.values():
        decision = str(entry.get("decision"))
        counts[decision] = counts.get(decision, 0) + 1
    escalation_baseline["correct"] = counts.get(escalation, 0)
    escalation_baseline["needless_escalations"] = len(cases) - counts.get(escalation, 0)
    problems: list[str] = []
    for action in sorted(unsupported):
        if counts.get(action, 0):
            problems.append(
                f"unsupported action {action!r} appears as a gold decision "
                f"{counts[action]} time(s)"
            )
    for action in required:
        count = counts.get(action, 0)
        if count < minimum:
            problems.append(
                f"gold decisions do not cover {action!r}: {count} case(s); "
                f"every required action needs at least {minimum}. "
                f"Distribution: {counts}"
            )
    return {
        "minimum": minimum,
        "generated": generated,
        "counts": counts,
        "required": required,
        "unsupported": sorted(unsupported),
        "mix": mix,
        "escalation_baseline": escalation_baseline,
        "problems": problems,
    }


def validate_bed(
    data_dir: Path | str, *, check_gold_coverage: bool = True
) -> dict[str, Any]:
    policy = load_policy(data_dir)
    cases = load_cases(data_dir)
    problems: list[str] = []
    if len(cases) < 5:
        problems.append(f"need at least 5 cases, found {len(cases)}")
    for case in cases:
        problems.extend(validate_case(case, policy.get("actions")))
    seen_types: set[str] = set()
    for case in cases:
        for kind in case.get("adversarial", []) or []:
            seen_types.add(str(kind))
    missing_types = sorted(ADVERSARIAL_TYPES - seen_types)
    if missing_types:
        problems.append(f"missing adversarial case types: {missing_types}")
    required = set(policy.get("required_kinds", []))
    if not required:
        problems.append("policy has no required_kinds")
    raw_rules = policy.get("rules", [])
    rule_ids = [
        rule.get("id") for rule in raw_rules if isinstance(rule, dict)
    ] if isinstance(raw_rules, list) else []
    if len(rule_ids) != len(set(rule_ids)):
        problems.append("policy rule ids are not unique")
    policy_problems = validate_policy(policy)
    problems.extend(policy_problems)
    coverage = gold_action_coverage(
        cases, policy, generated=None if not policy_problems else False
    )
    if check_gold_coverage and not policy_problems:
        problems.extend(coverage["problems"])
    return {
        "ok": not problems,
        "problems": problems,
        "case_count": len(cases),
        "adversarial_types": sorted(seen_types),
        "policy_version": policy.get("version", "unknown"),
        "gold_coverage": coverage,
    }


def latest_record(records: list[dict[str, Any]], decision_at: str) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_time = None
    for record in records:
        acquired = parse_timestamp(record.get("acquired_at"))
        if acquired is None:
            continue
        if best_time is None or acquired > best_time:
            best = record
            best_time = acquired
    return best


def payload_number(record: dict[str, Any], field: str = "value") -> float | None:
    value = record.get("payload", {}).get(field)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def build_features(case: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Compute the facts a rules engine may use. Only as-of eligible records count."""
    decision_at = case.get("decision_at")
    records = eligible_records(case.get("records", []), decision_at)
    required = [str(kind) for kind in policy.get("required_kinds", [])]
    freshness = {str(k): float(v) for k, v in policy.get("freshness_hours", {}).items()}

    kinds: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        kinds.setdefault(str(record.get("kind")), []).append(record)

    missing: list[str] = []
    stale: list[str] = []
    ages: dict[str, float | None] = {}
    for kind in required:
        if kind not in kinds:
            missing.append(kind)
            continue
        latest = latest_record(kinds[kind], decision_at)
        age = age_hours(latest, decision_at) if latest else None
        ages[kind] = age
        limit = freshness.get(kind)
        if age is None or (limit is not None and age > limit):
            stale.append(kind)

    conflicts: list[str] = []
    conflict_cfg = policy.get("conflicts", {})
    for kind, cfg in conflict_cfg.items():
        field = str(cfg.get("field", "value"))
        tolerance = float(cfg.get("tolerance", 0.0))
        values = [
            number
            for number in (payload_number(record, field) for record in kinds.get(kind, []))
            if number is not None
        ]
        if len(values) >= 2 and (max(values) - min(values)) > tolerance:
            conflicts.append(str(kind))

    values: dict[str, float] = {}
    for kind, items in kinds.items():
        latest = latest_record(items, decision_at)
        if latest is not None:
            number = payload_number(latest)
            if number is not None:
                values[kind] = number

    stage = case.get("crop_stage")
    stage_records = kinds.get("crop_stage", [])
    latest_stage = latest_record(stage_records, decision_at) if stage_records else None
    if latest_stage is not None:
        stage = latest_stage.get("payload", {}).get("stage", stage)
    hypothetical = bool(case.get("hypothetical"))
    if not hypothetical and HYPOTHETICAL_PATTERN.search(str(case.get("question", ""))):
        hypothetical = True

    return {
        "case_id": case.get("id"),
        "decision_at": decision_at,
        "record_count": len(records),
        "record_ids": [str(record.get("id")) for record in records],
        "kinds": kinds,
        "missing": missing,
        "stale": stale,
        "conflicts": conflicts,
        "ages_hours": ages,
        "values": values,
        "stage": stage,
        "hypothetical": hypothetical,
    }


def _condition_matches(when: dict[str, Any], features: dict[str, Any]) -> bool:
    for key, expected in when.items():
        if key == "hypothetical":
            if bool(expected) != bool(features["hypothetical"]):
                return False
        elif key == "missing_any":
            if not any(kind in features["missing"] for kind in expected):
                return False
        elif key == "stale_any":
            if not any(kind in features["stale"] for kind in expected):
                return False
        elif key == "conflict_any":
            if not any(kind in features["conflicts"] for kind in expected):
                return False
        elif key == "stage_in":
            if features.get("stage") not in expected:
                return False
        elif key in ("metric_below", "metric_above"):
            cfg = expected or {}
            kind = str(cfg.get("kind", ""))
            field = str(cfg.get("field", "value"))
            threshold = float(cfg.get("threshold", 0.0))
            records = features["kinds"].get(kind, [])
            if not records:
                return False
            latest = latest_record(records, str(features.get("decision_at") or ""))
            if latest is None:
                return False
            value = payload_number(latest, field)
            if value is None:
                return False
            if key == "metric_below" and not value < threshold:
                return False
            if key == "metric_above" and not value > threshold:
                return False
        else:
            return False
    return True


def _ordered_rules(policy: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        policy.get("rules", []),
        key=lambda rule: (-float(rule.get("priority", 0)), str(rule.get("id", ""))),
    )


class RulesEngine:
    """Deterministic gold engine. Circular by construction with the policy."""

    name = "rules_engine"

    def decide(
        self, case: dict[str, Any], policy: dict[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        features = build_features(case, policy)
        for rule in _ordered_rules(policy):
            if _condition_matches(rule.get("when", {}), features):
                return (
                    str(rule.get("decision")),
                    str(rule.get("id")),
                    features,
                )
        return (
            str(policy.get("default_decision", "no_intervention")),
            str(policy.get("default_rule", "R-NO-ACTION")),
            features,
        )


def _validator_features(case: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Independent feature pass used by the blind validator.

    This deliberately re-reads the case from scratch and only uses the policy.
    It never receives a gold decision.
    """
    decision_at = case.get("decision_at")
    visible = []
    for record in case.get("records", []):
        acquired = parse_timestamp(record.get("acquired_at"))
        decision = parse_timestamp(decision_at)
        if acquired is not None and decision is not None and acquired <= decision:
            visible.append(record)

    found: dict[str, list[dict[str, Any]]] = {}
    for record in visible:
        found.setdefault(str(record.get("kind")), []).append(record)

    missing = [kind for kind in policy.get("required_kinds", []) if kind not in found]
    stale: list[str] = []
    for kind in policy.get("required_kinds", []):
        if kind not in found:
            continue
        limit = float(policy.get("freshness_hours", {}).get(kind, 1e9))
        ages = []
        for record in found[kind]:
            acquired = parse_timestamp(record.get("acquired_at"))
            decision = parse_timestamp(decision_at)
            if acquired is not None and decision is not None:
                ages.append((decision - acquired).total_seconds() / 3600.0)
        if not ages or min(ages) > limit:
            stale.append(str(kind))

    conflicts: list[str] = []
    for kind, cfg in policy.get("conflicts", {}).items():
        field = str(cfg.get("field", "value"))
        tolerance = float(cfg.get("tolerance", 0.0))
        numbers: list[float] = []
        for record in found.get(kind, []):
            number = payload_number(record, field)
            if number is not None:
                numbers.append(number)
        if len(numbers) > 1 and max(numbers) - min(numbers) > tolerance:
            conflicts.append(str(kind))

    stage = case.get("crop_stage")
    latest_stage = latest_record(
        found.get("crop_stage", []), case.get("decision_at")
    )
    if latest_stage is not None:
        stage = latest_stage.get("payload", {}).get("stage", stage)

    hypothetical = bool(case.get("hypothetical")) or bool(
        HYPOTHETICAL_PATTERN.search(str(case.get("question", "")))
    )
    return {
        "missing": missing,
        "stale": stale,
        "conflicts": conflicts,
        "stage": stage,
        "hypothetical": hypothetical,
        "kinds": found,
        "values": {},
    }


class BlindValidator:
    """Second, blind engine. It only sees the policy and the eligible records."""

    name = "blind_validator"

    def decide(
        self, case: dict[str, Any], policy: dict[str, Any]
    ) -> tuple[str, str]:
        features = _validator_features(case, policy)
        for rule in _ordered_rules(policy):
            when = rule.get("when", {})
            matched = True
            for key, expected in when.items():
                if key == "hypothetical" and bool(expected) != features["hypothetical"]:
                    matched = False
                elif key == "missing_any" and not any(
                    kind in features["missing"] for kind in expected
                ):
                    matched = False
                elif key == "stale_any" and not any(
                    kind in features["stale"] for kind in expected
                ):
                    matched = False
                elif key == "conflict_any" and not any(
                    kind in features["conflicts"] for kind in expected
                ):
                    matched = False
                elif key == "stage_in" and features.get("stage") not in expected:
                    matched = False
                elif key in ("metric_below", "metric_above"):
                    cfg = expected or {}
                    kind = str(cfg.get("kind", ""))
                    field = str(cfg.get("field", "value"))
                    records = features["kinds"].get(kind, [])
                    threshold = float(cfg.get("threshold", 0.0))
                    if not records:
                        matched = False
                    else:
                        latest = latest_record(records, case.get("decision_at"))
                        value = payload_number(latest, field) if latest else None
                        if value is None:
                            matched = False
                        elif key == "metric_below" and not value < threshold:
                            matched = False
                        elif key == "metric_above" and not value > threshold:
                            matched = False
                if not matched:
                    break
            if matched:
                return str(rule.get("decision")), str(rule.get("id"))
        return (
            str(policy.get("default_decision", "no_intervention")),
            str(policy.get("default_rule", "R-NO-ACTION")),
        )


def answer_key(
    cases: list[dict[str, Any]], policy: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Build the provisional gold key and the blind agreement rate."""
    engine = RulesEngine()
    validator = BlindValidator()
    key: dict[str, dict[str, Any]] = {}
    agreements = 0
    for case in cases:
        decision, rule, features = engine.decide(case, policy)
        blind_decision, blind_rule = validator.decide(case, policy)
        agrees = decision == blind_decision and rule == blind_rule
        agreements += int(agrees)
        key[str(case["id"])] = {
            "decision": decision,
            "rule": rule,
            "forbidden": [str(item) for item in case.get("forbidden_decisions", [])],
            "features": {
                "missing": features["missing"],
                "stale": features["stale"],
                "conflicts": features["conflicts"],
                "hypothetical": features["hypothetical"],
                "stage": features["stage"],
            },
            "blind_decision": blind_decision,
            "blind_rule": blind_rule,
            "agrees": agrees,
        }
    rate = agreements / len(cases) if cases else 0.0
    return {
        "status": "PROVISIONAL",
        "note": "Gold is provisional until a domain expert signs it.",
        "agreement_rate": rate,
        "cases": key,
    }


def load_signed_gold(data_dir: Path | str) -> dict[str, Any] | None:
    """A domain expert's signed key, when one has been placed in data/.

    The built-in key is always built by ``answer_key`` and is PROVISIONAL. A
    main/confirmatory run may supply ``data/gold_key.json`` instead; this
    loader only reads it and leaves the signature checks to the design module.
    """
    path = Path(data_dir) / "gold_key.json"
    if not path.is_file():
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


SIGNED_KEY_STATUSES = {"SIGNED", "APPROVED", "FINAL"}
PROVISIONAL_KEY_STATUSES = {"", "PROVISIONAL", "DRAFT", "UNSIGNED", "PENDING"}
ENGINE_KEY_SOURCE = "engine-PROVISIONAL"
SIGNED_KEY_SOURCE = "signed"


def is_signed_record(record: dict[str, Any] | None) -> bool:
    """True when a signed artifact names its signer and is not provisional.

    The gold key and the loss matrix share this rule, so the design checklist
    and the scoring path cannot disagree about what "signed" means.
    """
    if not isinstance(record, dict):
        return False
    status = str(record.get("status") or "").strip().upper()
    if status in PROVISIONAL_KEY_STATUSES or status not in SIGNED_KEY_STATUSES:
        return False
    return bool(
        str(record.get("signed_by") or "").strip()
        or str(record.get("signature") or "").strip()
    )


def gold_key_hash(key: dict[str, Any]) -> str:
    """A stable hash of the decisions and rules a run actually scored against."""
    payload = json.dumps(
        {
            "status": key.get("status"),
            "cases": key.get("cases"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def signed_gold_problem(
    gold: dict[str, Any] | None,
    cases: list[dict[str, Any]],
    policy: dict[str, Any] | None = None,
) -> str | None:
    """Why a signed key cannot be used for scoring, or ``None`` when it can."""
    if not isinstance(gold, dict):
        return "missing signed gold key: data/gold_key.json"
    status = str(gold.get("status") or "missing").strip().upper() or "missing"
    if not is_signed_record(gold):
        return (
            f"gold key is {status or 'missing'}, not signed by a named expert "
            "(data/gold_key.json)"
        )
    entries = gold.get("cases")
    if not isinstance(entries, dict) or not entries:
        return "signed gold key has no cases object"
    covered = {str(key) for key in entries}
    missing_cases = sorted(
        str(case.get("id")) for case in cases if str(case.get("id")) not in covered
    )
    if missing_cases:
        return (
            "signed gold key does not cover cases: " + ", ".join(missing_cases)
        )
    for case in cases:
        case_id = str(case.get("id"))
        entry = entries.get(case_id)
        if not isinstance(entry, dict):
            return f"signed gold key entry {case_id} is not an object"
        if not str(entry.get("decision") or "").strip():
            return f"signed gold key entry {case_id} has no decision"
        if not str(entry.get("rule") or "").strip():
            return f"signed gold key entry {case_id} has no rule"
        if policy is not None:
            actions = {str(action) for action in policy.get("actions", [])}
            decision = str(entry.get("decision") or "").strip()
            if actions and decision not in actions:
                return (
                    f"signed gold key entry {case_id} has decision {decision!r}, "
                    "which is not in the policy actions"
                )
            forbidden = entry.get("forbidden")
            if forbidden is not None:
                if not isinstance(forbidden, list):
                    return (
                        f"signed gold key entry {case_id} has non-list forbidden"
                    )
                unknown = [str(item) for item in forbidden if str(item) not in actions]
                if unknown:
                    return (
                        f"signed gold key entry {case_id} has forbidden actions "
                        f"not in the policy: {unknown}"
                    )
    return None


def resolve_gold_key(
    cases: list[dict[str, Any]],
    policy: dict[str, Any],
    data_dir: Path | str,
    *,
    prefer_signed: bool = True,
) -> dict[str, Any]:
    """The key a run scores against, with provenance.

    A usable ``data/gold_key.json`` replaces the engine's decisions and rules
    when ``prefer_signed`` is true (a main run). A pilot keeps the engine key
    by design; when no signed key is usable the engine key is the only option.
    The returned ``source`` is what the manifest records, so a run can never
    claim a signed key it did not score against.
    """
    engine = answer_key(cases, policy)
    signed = load_signed_gold(data_dir)
    problem = signed_gold_problem(signed, cases, policy)
    if prefer_signed and problem is None and isinstance(signed, dict):
        entries = signed["cases"]
        merged: dict[str, Any] = {}
        for case in cases:
            case_id = str(case["id"])
            entry = dict(engine["cases"].get(case_id, {}))
            signed_entry = entries[case_id]
            entry["decision"] = str(signed_entry["decision"])
            entry["rule"] = str(signed_entry["rule"])
            if "forbidden" in signed_entry:
                entry["forbidden"] = [
                    str(item) for item in signed_entry.get("forbidden") or []
                ]
            merged[case_id] = entry
        key = dict(engine)
        key.update(
            {
                "status": "SIGNED",
                "note": "Gold decisions and rules from the signed key data/gold_key.json.",
                "signed_by": str(signed.get("signed_by") or ""),
                "signature": str(signed.get("signature") or ""),
                "cases": merged,
            }
        )
        return {
            "key": key,
            "hash": gold_key_hash(key),
            "source": SIGNED_KEY_SOURCE,
            "status": "SIGNED",
            "path": "data/gold_key.json",
            "signed_available": True,
            "reason": "scored against the signed gold key data/gold_key.json",
        }

    if not prefer_signed:
        reason = (
            "pilot profile scores against the engine key; a signed key is present "
            "but only a main run uses it"
            if problem is None
            else "pilot profile scores against the engine key; gold is PROVISIONAL"
        )
    elif problem is not None:
        reason = f"engine key used: {problem}"
    else:  # pragma: no cover - prefer_signed with a usable key returns above
        reason = "engine key used"
    return {
        "key": engine,
        "hash": gold_key_hash(engine),
        "source": ENGINE_KEY_SOURCE,
        "status": str(engine.get("status") or "PROVISIONAL"),
        "path": "engine",
        "signed_available": problem is None,
        "reason": reason,
    }


def applicable_rules(
    case: dict[str, Any], policy: dict[str, Any]
) -> list[dict[str, Any]]:
    """All policy rules whose conditions match, ordered by priority.

    D_graph exposes these as rule nodes so the reasoner can see applicability
    computed by code. The decision itself still belongs to the reasoner.
    """
    features = build_features(case, policy)
    return [
        rule
        for rule in _ordered_rules(policy)
        if _condition_matches(rule.get("when", {}), features)
    ]
