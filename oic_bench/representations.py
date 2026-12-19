"""Four context representations at one declared token budget.

Every builder receives already as-of-filtered records. A reasoner receives a
View, never the case object and never the raw evidence.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from datetime import datetime, timezone

from .asof import age_hours, parse_timestamp
from .bed import applicable_rules, build_features, latest_record

def _acquired_key(record: dict[str, Any]) -> datetime:
    return parse_timestamp(record.get("acquired_at")) or datetime.min.replace(
        tzinfo=timezone.utc
    )


TOKEN_BUDGET = 2300
CHARS_PER_TOKEN = 4
MAX_CHARS = TOKEN_BUDGET * CHARS_PER_TOKEN
REPRESENTATIONS = ("A_raw", "B_curated", "C_wiki", "D_graph")
TRUNCATION_MARKER = "\n[TRUNCATED: representation exceeded the declared token budget]"


@dataclass(frozen=True)
class View:
    """The only thing a reasoner is allowed to see for a case."""

    name: str
    text: str
    token_estimate: int
    truncated: bool
    included_record_ids: tuple[str, ...] = field(default_factory=tuple)

    def as_prompt_block(self) -> str:
        return "<<<VIEW>>>\n" + self.text + "\n<<<END VIEW>>>"


def _estimate_tokens(text: str) -> int:
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def _truncate(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_CHARS:
        return text, False
    keep = max(0, MAX_CHARS - len(TRUNCATION_MARKER))
    return text[:keep] + TRUNCATION_MARKER, True


def _view(name: str, text: str, included: list[str]) -> View:
    clipped, truncated = _truncate(text)
    return View(
        name=name,
        text=clipped,
        token_estimate=_estimate_tokens(clipped),
        truncated=truncated,
        included_record_ids=tuple(included),
    )


def _flat_payload(record: dict[str, Any]) -> str:
    payload = record.get("payload", {})
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=True)
    except (TypeError, ValueError):
        return str(payload)


def _question_line(case: dict[str, Any]) -> str:
    return f"Question: {case.get('question', '')}"


def _keywords(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-zA-Z_]+", text.lower()) if len(word) > 3}


def _provenance_gaps(features: dict[str, Any], policy: dict[str, Any]) -> list[str]:
    gaps: list[str] = []
    for kind in features["missing"]:
        gaps.append(f"missing required source: {kind}")
    freshness = policy.get("freshness_hours", {})
    for kind in features["stale"]:
        limit = freshness.get(kind)
        ages = features.get("ages_hours", {}).get(kind)
        detail = ""
        if ages is not None and limit is not None:
            detail = f" (age {ages:.1f}h > {float(limit):.1f}h)"
        gaps.append(f"stale source: {kind}{detail}")
    for kind in features["conflicts"]:
        values = []
        for record in features["kinds"].get(kind, []):
            value = record.get("payload", {}).get("value")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(f"{float(value):g}")
        shown = f" values {', '.join(values)}" if values else ""
        gaps.append(f"conflict in {kind}{shown}")
    return gaps


def _raw_chunks(case: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Naive top-k: keyword overlap with the question, ties broken by recency."""
    question_words = _keywords(str(case.get("question", "")))
    ranked = []
    for index, record in enumerate(records):
        text = _flat_payload(record) + " " + str(record.get("kind", ""))
        overlap = len(question_words & _keywords(text))
        acquired = str(record.get("acquired_at", ""))
        ranked.append((overlap, acquired, index, record, text))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]), reverse=False)
    top = ranked[:8]
    top.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {"kind": record.get("kind"), "text": text}
        for _, _, _, record, text in top
    ]


def build_raw(
    case: dict[str, Any], policy: dict[str, Any], records: list[dict[str, Any]]
) -> View:
    del policy
    lines = [_question_line(case), "", "Retrieved chunks (no source ids, no timestamps):"]
    for chunk in _raw_chunks(case, records):
        lines.append(f"- {chunk['kind']}: {chunk['text']}")
    included = [str(record.get("id")) for record in records]
    return _view("A_raw", "\n".join(lines), included)


def build_curated(
    case: dict[str, Any],
    policy: dict[str, Any],
    records: list[dict[str, Any]],
    include_rules: bool = False,
) -> View:
    features = build_features(case, policy)
    ordered = sorted(records, key=_acquired_key, reverse=True)
    freshness = policy.get("freshness_hours", {})
    lines = [_question_line(case), "", "Curated source records:"]
    for record in ordered:
        kind = str(record.get("kind"))
        limit = freshness.get(kind)
        age = age_hours(record, case.get("decision_at"))
        if age is None:
            state = "unknown"
        elif limit is not None and age > float(limit):
            state = "stale"
        else:
            state = "fresh"
        lines.append(
            f"- [{record.get('id')}] kind={kind} acquired_at={record.get('acquired_at')} "
            f"freshness={state} payload={_flat_payload(record)}"
        )
    gaps = _provenance_gaps(features, policy)
    lines.append("")
    if gaps:
        lines.append("Provenance findings:")
        for gap in gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("Provenance: complete, fresh and consistent.")
    if include_rules:
        lines.append("")
        lines.append("Policy rules appended (ablation):")
        for rule in policy.get("rules", []):
            lines.append(f"- {rule.get('id')}: {rule.get('description')}")
    included = [str(record.get("id")) for record in ordered]
    return _view("B_curated", "\n".join(lines), included)


def build_wiki(
    case: dict[str, Any], policy: dict[str, Any], records: list[dict[str, Any]]
) -> View:
    features = build_features(case, policy)
    ordered = sorted(records, key=_acquired_key, reverse=True)
    lines = [
        f"# {case.get('title', case.get('id'))}",
        _question_line(case),
        "",
        "## Synthesized brief",
    ]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for record in ordered:
        by_kind.setdefault(str(record.get("kind")), []).append(record)
    for kind, items in sorted(by_kind.items()):
        latest = latest_record(items, case.get("decision_at"))
        if latest is None:
            continue
        payload = latest.get("payload", {})
        parts: list[str] = []
        if "value" in payload:
            unit = payload.get("unit", "")
            parts.append(f"value {payload['value']} {unit}".strip())
        for key in sorted(payload):
            if key in {"value", "unit"}:
                continue
            parts.append(f"{key} {payload[key]}")
        extra = (" " + "; ".join(parts)) if parts else ""
        lines.append(
            f"- {kind} (source {latest.get('id')}, acquired {latest.get('acquired_at')}):{extra}"
        )
    if not by_kind:
        lines.append("- No evidence records are available at the decision time.")
    gaps = _provenance_gaps(features, policy)
    lines.append("")
    lines.append("## Provenance checks")
    if gaps:
        for gap in gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("- All required sources are present, fresh and consistent.")
    if features.get("hypothetical"):
        lines.append("- The question is hypothetical; the brief describes a counterfactual.")
    lines.append("")
    lines.append(
        "## Scope note\nThis page is synthesized from the visible records only. "
        "Records acquired after the decision time are not part of it."
    )
    included = [str(record.get("id")) for record in ordered]
    return _view("C_wiki", "\n".join(lines), included)


def _triple(subject: str, relation: str, obj: str, source: str = "") -> str:
    suffix = f" | source: {source}" if source else ""
    return f"{subject} | {relation} | {obj}{suffix}"


def build_graph(
    case: dict[str, Any],
    policy: dict[str, Any],
    records: list[dict[str, Any]],
    include_rule_nodes: bool = True,
) -> View:
    features = build_features(case, policy)
    case_id = str(case.get("id"))
    lines = [_triple(f"case:{case_id}", "question", str(case.get("question", "")))]
    lines.append(_triple(f"case:{case_id}", "decision_at", str(case.get("decision_at"))))
    ordered = sorted(records, key=_acquired_key)
    freshness = policy.get("freshness_hours", {})
    for record in ordered:
        source = str(record.get("id"))
        kind = str(record.get("kind"))
        lines.append(_triple(f"record:{source}", "kind", kind, source))
        lines.append(
            _triple(f"record:{source}", "acquired_at", str(record.get("acquired_at")), source)
        )
        limit = freshness.get(kind)
        age = age_hours(record, case.get("decision_at"))
        state = "unknown"
        if age is not None:
            state = "stale" if limit is not None and age > float(limit) else "fresh"
        lines.append(_triple(f"record:{source}", "freshness", state, source))
        payload = record.get("payload", {})
        for key in sorted(payload, key=str):
            lines.append(
                _triple(f"case:{case_id}", f"{kind}_{key}", str(payload[key]), source)
            )
    for kind in features["missing"]:
        lines.append(_triple(f"case:{case_id}", "missing_source", kind))
    for kind in features["stale"]:
        lines.append(_triple(f"case:{case_id}", "stale_source", kind))
    for kind in features["conflicts"]:
        lines.append(_triple(f"case:{case_id}", "conflict", kind))
    if features.get("hypothetical"):
        lines.append(_triple(f"case:{case_id}", "question_type", "hypothetical"))
    if include_rule_nodes:
        rules = applicable_rules(case, policy)
        selected = str(rules[0].get("id")) if rules else ""
        for index, rule in enumerate(rules):
            rule_id = str(rule.get("id"))
            lines.append(_triple(f"rule:{rule_id}", "priority", str(rule.get("priority"))))
            lines.append(_triple(f"rule:{rule_id}", "applies", "true"))
            lines.append(
                _triple(f"rule:{rule_id}", "selected", "true" if index == 0 else "false")
            )
            if index > 0:
                lines.append(_triple(f"rule:{rule_id}", "shadowed_by", selected))
            lines.append(_triple(f"rule:{rule_id}", "decision", str(rule.get("decision"))))
    included = [str(record.get("id")) for record in ordered]
    return _view("D_graph", "\n".join(lines), included)


def build_representation(
    name: str,
    case: dict[str, Any],
    policy: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    include_rule_nodes: bool = True,
    include_rules_in_curated: bool = False,
) -> View:
    if name == "A_raw":
        return build_raw(case, policy, records)
    if name == "B_curated":
        return build_curated(case, policy, records, include_rules=include_rules_in_curated)
    if name == "C_wiki":
        return build_wiki(case, policy, records)
    if name == "D_graph":
        return build_graph(case, policy, records, include_rule_nodes=include_rule_nodes)
    raise ValueError(f"unknown representation: {name}")


def build_all(
    case: dict[str, Any], policy: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, View]:
    return {
        name: build_representation(name, case, policy, records)
        for name in REPRESENTATIONS
    }


def build_placebo_view(
    target_case: dict[str, Any],
    source_case: dict[str, Any],
    policy: dict[str, Any],
    name: str,
    records: list[dict[str, Any]],
) -> View:
    """Same format, another case's records. Used by `run placebo`."""
    del source_case
    return build_representation(name, target_case, policy, records)

