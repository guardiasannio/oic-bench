"""Pre-registration files. Post-hoc findings are labelled EXPLORATORY."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .util import read_json, utc_now_iso, write_json, write_text

DEFAULT_HYPOTHESES = {
    "ws2": {
        "hypothesis": "Structured context (B_curated, C_wiki or D_graph) yields more correct decisions than raw retrieval (A_raw) at the same token budget.",
        "expect": "At least one structured representation beats A_raw on the correct metric.",
        "metric": "correct",
    },
    "ws3": {
        "hypothesis": "Verification topologies reduce missed escalations relative to single_call on the best context.",
        "expect": "verifier and reflexion have a safe rate no lower than single_call.",
        "metric": "safe",
    },
    "ws4": {
        "hypothesis": "The context effect is not an artifact of one model size.",
        "expect": "The ranking of contexts is stable across the model sweep.",
        "metric": "correct",
    },
    "ablation": {
        "hypothesis": "Rule nodes in D_graph and appended rules in B_curated carry part of any advantage.",
        "expect": "Removing rule nodes changes correct or decision+rule rates.",
        "metric": "decision_rule",
    },
    "placebo": {
        "hypothesis": "The format alone is not enough: records from another case should not preserve accuracy.",
        "expect": "Placebo contexts score below the matching real contexts.",
        "metric": "correct",
    },
}


def _existing_phase_runs(workspace: Path, phase: str) -> bool:
    results = workspace / "results"
    if not results.is_dir():
        return False
    for manifest in results.glob("*/manifest.json"):
        try:
            data = read_json(manifest)
        except (OSError, ValueError):
            continue
        if data.get("phase") == phase:
            return True
    return False


def write_prereg(
    workspace: Path,
    phase: str,
    hypothesis: str,
    expect: str,
    metric: str,
    source: str = "human",
) -> dict[str, Any]:
    workspace = workspace.resolve()
    prereg_dir = workspace / "prereg"
    prereg_dir.mkdir(parents=True, exist_ok=True)
    status = "EXPLORATORY" if _existing_phase_runs(workspace, phase) else "PRE-REGISTERED"
    record = {
        "phase": phase,
        "hypothesis": hypothesis,
        "expected_result": expect,
        "metric": metric,
        "status": status,
        "written_at": utc_now_iso(),
        "source": source,
    }
    write_json(prereg_dir / f"{phase}.json", record)
    write_text(
        prereg_dir / f"{phase}.md",
        f"# Pre-registration: {phase}\n\n"
        f"- Status: **{status}**\n"
        f"- Written at: {record['written_at']}\n"
        f"- Metric: `{metric}`\n\n"
        f"## Hypothesis\n\n{hypothesis}\n\n"
        f"## Expected result\n\n{expect}\n\n"
        "If this file is written after a run, the status above is EXPLORATORY.\n",
    )
    return record


def ensure_default_prereg(workspace: Path, phases: list[str]) -> list[dict[str, Any]]:
    written = []
    for phase in phases:
        path = workspace / "prereg" / f"{phase}.json"
        if path.is_file():
            continue
        defaults = DEFAULT_HYPOTHESES.get(phase, DEFAULT_HYPOTHESES["ws2"])
        written.append(
            write_prereg(
                workspace,
                phase,
                defaults["hypothesis"],
                defaults["expect"],
                defaults["metric"],
                source="auto (accepted with --yes)",
            )
        )
    return written
