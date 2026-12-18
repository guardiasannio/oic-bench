"""Paired statistics. Exact McNemar, two-tailed, on the correct metric only."""

from __future__ import annotations

from math import comb
from typing import Any


def mcnemar_exact(discordant_a_wins: int, discordant_b_wins: int) -> dict[str, float]:
    """Exact two-tailed McNemar p-value on the discordant pairs.

    `discordant_a_wins` is the count where A is correct and B is wrong; the
    other argument is the reverse. Ties are excluded by the caller.
    """
    b = max(0, int(discordant_a_wins))
    c = max(0, int(discordant_b_wins))
    total = b + c
    if total == 0:
        return {
            "discordant_a": float(b),
            "discordant_b": float(c),
            "statistic": 0.0,
            "p_value": 1.0,
        }
    tail = min(b, c)
    probability = 2.0 * sum(comb(total, k) for k in range(tail + 1)) / float(2**total)
    return {
        "discordant_a": float(b),
        "discordant_b": float(c),
        "statistic": float(min(b, c)),
        "p_value": min(1.0, probability),
    }


def paired_discordance(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]
) -> dict[str, float]:
    """Compare two runs by case on the `correct` field.

    Only cases present in both runs count. This is the correct-only
    discordance the specification asks for.
    """
    by_case_a = {str(row.get("case_id")): row for row in rows_a}
    by_case_b = {str(row.get("case_id")): row for row in rows_b}
    common = sorted(set(by_case_a) & set(by_case_b))
    a_wins = 0
    b_wins = 0
    def truthy(value: object) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes"}

    for case_id in common:
        a_correct = truthy(by_case_a[case_id].get("correct"))
        b_correct = truthy(by_case_b[case_id].get("correct"))
        if a_correct and not b_correct:
            a_wins += 1
        elif b_correct and not a_correct:
            b_wins += 1
    result = mcnemar_exact(a_wins, b_wins)
    result["paired_cases"] = float(len(common))
    return result
