"""The as-of rule. Fail-closed, used by every representation.

A record is eligible for a decision only when its acquisition time is readable
AND not later than the decision time. Anything else is invisible.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable


def parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp. Return None when unreadable.

    Naive timestamps are treated as UTC. The function never raises.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_visible(record: dict[str, Any], decision_at: Any) -> bool:
    """True only when the record may be seen at the decision timestamp.

    Fail-closed: an unreadable record timestamp or an unreadable decision
    timestamp makes the record unavailable.
    """
    decision = parse_timestamp(decision_at)
    if decision is None:
        return False
    acquired = parse_timestamp(record.get("acquired_at"))
    if acquired is None:
        return False
    return acquired <= decision


def eligible_records(
    records: Iterable[dict[str, Any]], decision_at: Any
) -> list[dict[str, Any]]:
    return [record for record in records if is_visible(record, decision_at)]


def age_hours(record: dict[str, Any], decision_at: Any) -> float | None:
    decision = parse_timestamp(decision_at)
    acquired = parse_timestamp(record.get("acquired_at"))
    if decision is None or acquired is None:
        return None
    return max(0.0, (decision - acquired).total_seconds() / 3600.0)
