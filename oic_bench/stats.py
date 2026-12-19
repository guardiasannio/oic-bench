"""Paired statistics. Exact McNemar, two-tailed, on the correct metric only."""

from __future__ import annotations

from math import comb, sqrt
from typing import Any

# 95% normal quantile and the (z_alpha/2 + z_beta) factor for 80% power.
Z_95 = 1.959963984540054
Z_80 = 2.801585218112968
PILOT_PAIRED_MIN = 50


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


def _wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for one proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denominator
    half = (
        z * sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n)) / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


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
    both_correct = 0
    def truthy(value: object) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes"}

    def failed(row: dict[str, object]) -> bool:
        return bool(str(row.get("error", "")).strip())

    usable = [
        case_id
        for case_id in common
        if not failed(by_case_a[case_id]) and not failed(by_case_b[case_id])
    ]
    for case_id in usable:
        a_correct = truthy(by_case_a[case_id].get("correct"))
        b_correct = truthy(by_case_b[case_id].get("correct"))
        if a_correct and not b_correct:
            a_wins += 1
        elif b_correct and not a_correct:
            b_wins += 1
        elif a_correct and b_correct:
            both_correct += 1
    result = mcnemar_exact(a_wins, b_wins)
    n = len(usable)
    result["paired_cases"] = float(n)
    result["excluded_failed_pairs"] = float(len(common) - n)
    difference = ((a_wins - b_wins) / n) if n else 0.0
    variance = (
        (a_wins + b_wins - ((a_wins - b_wins) ** 2) / n) / (n**2) if n else 0.0
    )
    standard_error = sqrt(max(variance, 0.0))
    # Newcombe (1998) interval for a paired difference: combine the Wilson
    # intervals of the two proportions. A Wald interval is anti-conservative
    # with a handful of discordant pairs and can exclude zero while the exact
    # McNemar test does not.
    p_a = ((both_correct + a_wins) / n) if n else 0.0
    p_b = ((both_correct + b_wins) / n) if n else 0.0
    low_a, high_a = _wilson_interval(both_correct + a_wins, n)
    low_b, high_b = _wilson_interval(both_correct + b_wins, n)
    result["difference"] = difference
    result["ci_low"] = max(
        -1.0, difference - sqrt((p_a - low_a) ** 2 + (high_b - p_b) ** 2)
    )
    result["ci_high"] = min(
        1.0, difference + sqrt((high_a - p_a) ** 2 + (p_b - low_b) ** 2)
    )
    result["ci_method"] = "Newcombe 95% interval for a paired difference"
    result["min_detectable_difference"] = Z_80 * standard_error
    result["underpowered"] = n < PILOT_PAIRED_MIN
    result["warning"] = (
        f"pilot: {n} paired case(s); below {PILOT_PAIRED_MIN}, this is a direction, "
        "not a confirmed effect. The main study needs the pre-registered N and power analysis."
        if n < PILOT_PAIRED_MIN
        else ""
    )
    return result
