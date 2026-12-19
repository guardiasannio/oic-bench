"""Pilot/exploratory and main/confirmatory design profiles.

The pilot profile is the default: any declared case count, a PROVISIONAL gold
key, every topology, selectable model groups and 1-5 temperature-0 repeats. It
is always reported as exploratory.

The main profile is opt-in. It checks the inputs a confirmatory run needs and
refuses to call the run confirmatory when one is missing. A forced run is
allowed only with an explicit flag and is labelled ``main with unmet
preconditions`` everywhere, never silently promoted to confirmatory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .bed import (
    gold_action_coverage,
    is_signed_record,
    load_policy,
    load_signed_gold,
    resolve_gold_key,
    signed_gold_problem,
    validate_policy,
)
from .topologies import TOPOLOGIES
from .util import read_json, utc_now_iso, write_json

DESIGNS = ("pilot", "main")
PILOT = "pilot"
MAIN = "main"
MAIN_MIN_CASES = 200
MAIN_REQUIRED_TOPOLOGIES = ("single_call", "plan_execute", "verifier")
PILOT_MIN_REPEATS = 1
PILOT_MAX_REPEATS = 5
MAIN_REPEAT_FRACTION_MIN = 0.05
MAIN_REPEAT_FRACTION_MAX = 0.20
PREREGISTERED_STATUSES = {"PRE-REGISTERED", "PREREGISTERED", "REGISTERED"}

MODEL_MANIFEST_FIELDS = (
    "family",
    "size",
    "total_parameters",
    "active_parameters",
    "checkpoint",
)


class DesignRefused(ValueError):
    """The main profile was requested with unmet preconditions and no force."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        unmet = result.get("unmet") or []
        lines = [
            f"{item.get('id')}: {item.get('detail')}" for item in unmet
        ] or ["unknown precondition"]
        super().__init__(
            "main design refused: unmet preconditions:\n  - "
            + "\n  - ".join(lines)
            + "\nUse --force-main to run anyway; the report will say "
            "'main with unmet preconditions'."
        )


def _mix_detail(coverage: dict[str, Any], minimum: int) -> str:
    """Say how many traps and ordinary cases the bed has, and the floor they set.

    A trap-heavy bed makes the escalation baseline look good by accident: every
    trap is gold ``escalate``, so the mix belongs next to the coverage counts.
    """
    mix = coverage.get("mix") or {}
    baseline = coverage.get("escalation_baseline") or {}
    traps = int(mix.get("traps") or 0)
    ordinary = int(mix.get("ordinary") or 0)
    by_type = mix.get("by_type") or {}
    parts = [f"{traps} trap, {ordinary} ordinary case(s)"]
    if by_type:
        rendered = ", ".join(f"{kind}={by_type[kind]}" for kind in sorted(by_type))
        parts.append(f"traps by type: {rendered}")
    parts.append(
        f"every required action appears at least {minimum} time(s): "
        f"{coverage.get('counts')}"
    )
    if baseline:
        action = str(baseline.get("action") or "escalate")
        parts.append(
            f"the always_escalate baseline ({action}) is correct "
            f"{baseline.get('correct')}/{baseline.get('n_cases')} with "
            f"{baseline.get('needless_escalations')} needless escalations"
        )
    return "; ".join(parts)


def normalise_design(value: str | None) -> str:
    name = str(value or PILOT).strip().lower()
    aliases = {
        "pilot": PILOT,
        "exploratory": PILOT,
        "main": MAIN,
        "confirmatory": MAIN,
    }
    if name not in aliases:
        raise ValueError(
            f"unknown design profile {value!r}; choose from {', '.join(DESIGNS)}"
        )
    return aliases[name]


def prompt_design(ask: Any = input) -> str:
    """Ask for the profile interactively; empty input keeps the pilot default."""
    print("Design profile:")
    print("  1. pilot / exploratory (default; any declared case count)")
    print("  2. main / confirmatory (needs signed key, loss matrix, model manifest, protocol)")
    answer = str(ask("choice [1]: ")).strip().lower()
    if answer in {"2", "main", "m", "confirmatory"}:
        return MAIN
    return PILOT


def _object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_loss_matrix(workspace: Path) -> dict[str, Any] | None:
    """The signed loss matrix, either its own file or embedded in the gold key."""
    own = _object(workspace / "data" / "loss_matrix.json")
    if own is not None:
        return own
    gold = load_signed_gold(workspace / "data")
    if isinstance(gold, dict):
        embedded = gold.get("loss_matrix")
        if isinstance(embedded, dict):
            if "actions" in embedded or "costs" in embedded:
                return embedded
            return {"actions": gold.get("actions"), "costs": embedded}
    return None


def load_protocol(workspace: Path) -> dict[str, Any] | None:
    return _object(workspace / "prereg" / "protocol.json")


def load_model_manifest(workspace: Path) -> dict[str, Any] | None:
    """A model manifest from data/model_manifest.json, if one is supplied."""
    data = _object(workspace / "data" / "model_manifest.json")
    if data is None:
        return None
    models = data.get("models") if "models" in data else data.get("entries")
    if models is None and isinstance(data.get("model"), dict):
        models = [data["model"]]
    if isinstance(models, dict):
        models = [
            dict(value, name=key) if isinstance(value, dict) else value
            for key, value in models.items()
        ]
    if not isinstance(models, list):
        return None
    data = dict(data)
    data["models"] = [item for item in models if isinstance(item, dict)]
    return data


def _is_signed(record: dict[str, Any] | None) -> bool:
    return is_signed_record(record)


def _text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("hypothesis") or value.get("description") or value.get("text")
    return str(value or "").strip()


def _gold_problems(
    workspace: Path, cases: list[dict[str, Any]], policy: dict[str, Any] | None = None
) -> tuple[list[str], str]:
    gold = load_signed_gold(workspace / "data")
    status = (
        str(gold.get("status") or "missing").strip().upper() or "missing"
        if isinstance(gold, dict)
        else "missing"
    )
    problem = signed_gold_problem(gold, cases, policy)
    return ([problem] if problem else []), status


def _loss_problems(loss: dict[str, Any] | None) -> list[str]:
    if not isinstance(loss, dict):
        return ["missing loss matrix: data/loss_matrix.json"]
    if not _is_signed(loss):
        return [
            "loss matrix is not signed by a named expert (data/loss_matrix.json)"
        ]
    actions = [str(action) for action in (loss.get("actions") or [])]
    costs = loss.get("costs")
    problems: list[str] = []
    if not actions:
        problems.append("loss matrix has no actions")
    if not isinstance(costs, dict):
        problems.append("loss matrix has no costs object")
        return problems
    for actual in actions:
        row = costs.get(actual)
        if not isinstance(row, dict):
            problems.append(f"loss matrix has no row for {actual!r}")
            continue
        for predicted in actions:
            value = row.get(predicted)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                problems.append(
                    f"loss matrix costs[{actual!r}][{predicted!r}] is not a non-negative number"
                )
    return problems


def _protocol_problems(
    protocol: dict[str, Any] | None,
    cases: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Protocol problems and the declared topology set (when valid)."""
    if not isinstance(protocol, dict):
        return ["missing pre-registered protocol: prereg/protocol.json"], []
    problems: list[str] = []
    status = str(protocol.get("status") or "").strip().upper()
    if status not in PREREGISTERED_STATUSES:
        problems.append(
            f"protocol status is {status or 'missing'}; it must be PRE-REGISTERED"
        )
    for name, label in (
        ("h1", "H1 context hypothesis"),
        ("h2", "H2 scale-association hypothesis"),
        ("h3", "H3 combination hypothesis"),
    ):
        if not _text(protocol.get(name)):
            problems.append(f"protocol has no {label} ({name})")
    if not _text(protocol.get("analysis_plan")):
        problems.append("protocol has no analysis plan")

    declared_n = protocol.get("n_cases", protocol.get("sample_size"))
    power = protocol.get("power_analysis")
    if len(cases) < MAIN_MIN_CASES:
        if status not in PREREGISTERED_STATUSES or declared_n is None:
            problems.append(
                f"bed has {len(cases)} cases; main needs at least {MAIN_MIN_CASES} "
                "or a PRE-REGISTERED N with a power analysis"
            )
        else:
            try:
                declared = int(declared_n)
            except (TypeError, ValueError):
                declared = -1
            if declared != len(cases):
                problems.append(
                    f"pre-registered N ({declared_n}) does not equal the bed's "
                    f"{len(cases)} cases"
                )
            if not power:
                problems.append(
                    "pre-registered N needs a power analysis (power_analysis)"
                )

    topologies = protocol.get("topologies")
    declared_topologies: list[str] = []
    if not isinstance(topologies, list) or not topologies:
        problems.append("protocol must declare the pre-registered topologies")
    else:
        declared_topologies = [str(item) for item in topologies]
        unknown = sorted(set(declared_topologies) - set(TOPOLOGIES))
        duplicates = sorted(
            {name for name in declared_topologies if declared_topologies.count(name) > 1}
        )
        if unknown:
            problems.append(f"protocol has unknown topologies: {unknown}")
        if duplicates:
            problems.append(f"protocol repeats topologies: {duplicates}")
        explicit = bool(protocol.get("topologies_explicit"))
        if not set(MAIN_REQUIRED_TOPOLOGIES).issubset(set(declared_topologies)) and not explicit:
            problems.append(
                "protocol topology set must be the three required topologies "
                f"({', '.join(MAIN_REQUIRED_TOPOLOGIES)}) or be explicitly declared "
                "with topologies_explicit: true"
            )
    return problems, declared_topologies


def _repeat_problems(protocol: dict[str, Any] | None, repeats: int) -> list[str]:
    if repeats < 1:
        return ["technical repeats must be at least 1"]
    if repeats != 1:
        return ["main design uses 1 primary repeat per case"]
    technical = protocol.get("technical_repeats") if isinstance(protocol, dict) else None
    if isinstance(technical, dict):
        primary = technical.get("primary", 1)
        fraction = technical.get("fraction")
    else:
        primary = technical if technical is not None else 1
        fraction = None
    problems: list[str] = []
    try:
        primary_int = int(primary)
    except (TypeError, ValueError):
        primary_int = -1
    if primary_int != 1:
        problems.append("technical repeats primary must be 1")
    try:
        fraction_float = float(fraction) if fraction is not None else None
    except (TypeError, ValueError):
        fraction_float = None
    if fraction_float is None:
        problems.append(
            "protocol must declare technical_repeats.fraction of about 10% "
            "(between 5% and 20%)"
        )
    elif not (
        MAIN_REPEAT_FRACTION_MIN <= fraction_float <= MAIN_REPEAT_FRACTION_MAX
    ):
        problems.append(
            f"technical_repeats.fraction {fraction_float:.2f} is not about 10% "
            f"({MAIN_REPEAT_FRACTION_MIN:.0%}-{MAIN_REPEAT_FRACTION_MAX:.0%})"
        )
    return problems


def _model_problems(
    configs: list[dict[str, Any]], manifest: dict[str, Any] | None
) -> list[str]:
    if not configs:
        return ["no selected model to describe"]
    if not isinstance(manifest, dict):
        return ["missing model manifest: data/model_manifest.json"]
    entries = [item for item in manifest.get("models", []) if isinstance(item, dict)]
    lookup: dict[str, dict[str, Any]] = {}
    for entry in entries:
        for key in ("name", "model", "model_id"):
            value = str(entry.get(key) or "").strip()
            if value:
                lookup.setdefault(value, entry)
    problems: list[str] = []
    for config in configs:
        keys = [str(config.get(key) or "").strip() for key in ("name", "model", "model_id")]
        entry = next((lookup[key] for key in keys if key in lookup), None)
        label = keys[0] or "model"
        if entry is None:
            problems.append(f"{label}: missing model manifest entry")
            continue
        missing = [field for field in MODEL_MANIFEST_FIELDS if not str(entry.get(field) or "").strip()]
        quantization = entry.get("quantization")
        if isinstance(quantization, dict):
            local = str(quantization.get("local") or "").strip()
        else:
            local = str(quantization or "").strip()
        if not local:
            missing.append("quantization.local")
        if missing:
            problems.append(f"{label}: model manifest missing {', '.join(missing)}")
    return problems


def _check(
    check_id: str,
    title: str,
    problems: list[str],
    detail_ok: str,
    *,
    required: bool = True,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "title": title,
        "required": required,
        "ok": not problems,
        "detail": detail_ok if not problems else "; ".join(problems),
    }


def _case_content_signature(case: dict[str, Any]) -> str:
    import hashlib
    import json as _json

    payload = _json.dumps(
        {
            "question": case.get("question"),
            "decision_at": case.get("decision_at"),
            "hypothetical": case.get("hypothetical"),
            "adversarial": case.get("adversarial"),
            "records": [
                {
                    "kind": record.get("kind"),
                    "acquired_at": record.get("acquired_at"),
                    "payload": record.get("payload"),
                }
                for record in case.get("records", [])
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate_design(
    workspace: Path,
    design: str = PILOT,
    *,
    repeats: int = 1,
    cases: list[dict[str, Any]] | None = None,
    model_configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the checklist for a profile without running anything."""
    workspace = Path(workspace).resolve()
    profile = normalise_design(design)
    if cases is None:
        from .bed import load_cases

        cases = load_cases(workspace / "data")
    if model_configs is None:
        from .backends import load_model_configs

        model_configs = load_model_configs(workspace)

    policy = load_policy(workspace / "data")
    policy_problems = validate_policy(policy)
    coverage = gold_action_coverage(cases, policy)
    main_coverage = gold_action_coverage(cases, policy, minimum=2)
    protocol = load_protocol(workspace)
    gold_problem_list, gold_status = _gold_problems(workspace, cases, policy)
    try:
        key_usage = resolve_gold_key(
            cases, policy, workspace / "data", prefer_signed=(profile == MAIN)
        )
    except Exception as exc:  # noqa: BLE001 - a malformed policy is reported below
        key_usage = {
            "source": "invalid-policy",
            "status": "INVALID",
            "path": "",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    if key_usage.get("status") == "SIGNED":
        coverage = gold_action_coverage(cases, policy, key=key_usage.get("key"))
        main_coverage = gold_action_coverage(
            cases, policy, minimum=2, key=key_usage.get("key")
        )
    loss_problems = _loss_problems(load_loss_matrix(workspace))
    protocol_problems, declared_topologies = _protocol_problems(protocol, cases)
    repeat_problems = _repeat_problems(protocol, repeats)
    model_problems = _model_problems(
        model_configs, load_model_manifest(workspace)
    )

    checks: list[dict[str, Any]] = []
    checks.append(
        _check(
            "valid_policy",
            "Policy structure",
            policy_problems,
            "policy validates",
        )
    )
    if profile == PILOT:
        checks.append(
            _check(
                "case_count",
                "Declared case count",
                [] if cases else ["bed has no cases"],
                f"{len(cases)} independent cases; any declared count is allowed in pilot",
            )
        )
        unique_cases = len({_case_content_signature(case) for case in cases})
        duplicate_cases = len(cases) - unique_cases
        checks.append(
            _check(
                "case_duplication",
                "Independent case content",
                []
                if not duplicate_cases
                else [
                    f"{duplicate_cases} case(s) duplicate another case's content; "
                    "the paired statistics treat them as independent"
                ],
                f"{unique_cases} unique case content(s) of {len(cases)}",
                required=False,
            )
        )
        checks.append(
            _check(
                "gold_key",
                "Gold key",
                [],
                f"{gold_status}; PROVISIONAL is allowed in pilot",
                required=False,
            )
        )
        checks.append(
            _check(
                "gold_action_coverage",
                "Every declared action is a gold decision",
                coverage["problems"],
                _mix_detail(coverage, coverage["minimum"]),
                required=False,
            )
        )
        checks.append(
            _check(
                "loss_matrix",
                "Loss matrix",
                [],
                "not required in pilot",
                required=False,
            )
        )
        checks.append(
            _check(
                "model_manifest",
                "Model manifest",
                [],
                "not required in pilot; the run records model and backend only",
                required=False,
            )
        )
        checks.append(
            _check(
                "prereg_protocol",
                "Pre-registered protocol",
                [],
                "not required in pilot; post-hoc findings are labelled EXPLORATORY",
                required=False,
            )
        )
        checks.append(
            _check(
                "topologies",
                "All nine topologies",
                [] if list(TOPOLOGIES) else ["no topologies are registered"],
                f"{len(TOPOLOGIES)} topologies: {', '.join(TOPOLOGIES)}",
            )
        )
        repeat_ok = PILOT_MIN_REPEATS <= int(repeats) <= PILOT_MAX_REPEATS
        checks.append(
            _check(
                "technical_repeats",
                "Temperature-0 technical repeats",
                []
                if repeat_ok
                else [
                    f"pilot repeats must be {PILOT_MIN_REPEATS}-{PILOT_MAX_REPEATS}; "
                    f"got {repeats}"
                ],
                f"temperature 0.0, {repeats} repeat(s) per case",
            )
        )
        topologies = list(TOPOLOGIES)
        repeat_fraction = 0.0
    else:
        case_problems = [
            problem
            for problem in protocol_problems
            if "case" in problem.lower() or "power" in problem.lower()
        ]
        if len(cases) < MAIN_MIN_CASES and protocol is None:
            case_problems = [
                f"bed has {len(cases)} cases; main needs at least {MAIN_MIN_CASES} "
                "or a pre-registered N with a power analysis"
            ]
        checks.append(
            _check(
                "case_count",
                f"At least {MAIN_MIN_CASES} cases, or a PRE-REGISTERED N + power",
                case_problems,
                f"{len(cases)} declared cases"
                + (
                    f"; pre-registered N with power analysis"
                    if len(cases) < MAIN_MIN_CASES
                    else ""
                ),
            )
        )
        checks.append(
            _check(
                "gold_key",
                "Signed gold key (not PROVISIONAL)",
                gold_problem_list,
                f"{gold_status} signed gold key covers {len(cases)} cases",
                required=False,
            )
        )
        checks.append(
            _check(
                "gold_action_coverage",
                "Every declared action is a gold decision at least twice",
                main_coverage["problems"],
                _mix_detail(main_coverage, main_coverage["minimum"]),
            )
        )
        checks.append(
            _check(
                "loss_matrix",
                "Signed loss matrix",
                loss_problems,
                "signed loss matrix covers the declared actions",
                required=False,
            )
        )
        checks.append(
            _check(
                "model_manifest",
                "Model manifest: family, size, parameters, checkpoint, local quantization",
                model_problems,
                f"manifest describes {len(model_configs)} selected model(s)",
                required=False,
            )
        )
        prereg_problems = [
            problem
            for problem in protocol_problems
            if not any(
                token in problem.lower()
                for token in ("case", "power", "topolog")
            )
        ]
        checks.append(
            _check(
                "prereg_protocol",
                "Pre-registered protocol: H1 context, H2 scale, H3 combination, analysis plan",
                prereg_problems,
                "PRE-REGISTERED protocol declares H1, H2, H3 and the analysis plan",
                required=False,
            )
        )
        topology_problems = [
            problem
            for problem in protocol_problems
            if "topolog" in problem.lower()
        ]
        if protocol is None and not topology_problems:
            topology_problems = [
                "protocol must declare the pre-registered topologies"
            ]
        checks.append(
            _check(
                "topologies",
                "Three pre-registered topologies or an explicit set",
                topology_problems,
                f"declared topologies: {', '.join(declared_topologies)}",
                required=False,
            )
        )
        checks.append(
            _check(
                "technical_repeats",
                "1 primary repeat + about 10% technical repeats at T=0",
                repeat_problems,
                "temperature 0.0, 1 primary repeat plus the declared ~10% subset",
                required=False,
            )
        )
        topologies = []
        for name in declared_topologies:
            if name in TOPOLOGIES and name not in topologies:
                topologies.append(name)
        topologies = topologies or list(MAIN_REQUIRED_TOPOLOGIES)
        repeat_fraction = 0.0
        if isinstance(protocol, dict):
            technical = protocol.get("technical_repeats")
            if isinstance(technical, dict):
                try:
                    repeat_fraction = float(technical.get("fraction") or 0.0)
                except (TypeError, ValueError):
                    repeat_fraction = 0.0

    unmet = [
        {"id": check["id"], "detail": check["detail"]}
        for check in checks
        if check["required"] and not check["ok"]
    ]
    advisory = [
        {"id": check["id"], "detail": check["detail"]}
        for check in checks
        if not check["required"] and not check["ok"]
    ]
    if profile == PILOT:
        status = "pilot (exploratory)"
    elif unmet:
        status = "main with unmet preconditions"
    elif advisory:
        status = "main study (advisory gaps)"
    else:
        status = "confirmatory"
    return {
        "profile": profile,
        "status": status,
        "forced": False,
        "gold_status": gold_status,
        "key_source": key_usage["source"],
        "key_status": key_usage["status"],
        "key_path": key_usage["path"],
        "key_reason": key_usage["reason"],
        "case_count": len(cases),
        "repeats": int(repeats),
        "repeat_fraction": repeat_fraction,
        "topologies": topologies,
        "preconditions": checks,
        "unmet": unmet,
        "advisory": advisory,
    }


def resolve_design(
    workspace: Path,
    design: str = PILOT,
    *,
    force: bool = False,
    repeats: int = 1,
    cases: list[dict[str, Any]] | None = None,
    model_configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a profile and refuse a main run unless it is forced or complete."""
    result = evaluate_design(
        workspace,
        design,
        repeats=repeats,
        cases=cases,
        model_configs=model_configs,
    )
    if result["profile"] == MAIN and result["unmet"]:
        if not force:
            raise DesignRefused(result)
        result["forced"] = True
        result["status"] = "main with unmet preconditions"
    return result


def design_summary(result: dict[str, Any]) -> dict[str, Any]:
    """The subset stored on selection.json and every manifest."""
    return {
        "profile": result.get("profile"),
        "status": result.get("status"),
        "forced": bool(result.get("forced")),
        "gold_status": result.get("gold_status"),
        "key_source": result.get("key_source"),
        "key_status": result.get("key_status"),
        "key_path": result.get("key_path"),
        "key_reason": result.get("key_reason"),
        "case_count": result.get("case_count"),
        "repeats": result.get("repeats"),
        "repeat_fraction": result.get("repeat_fraction"),
        "topologies": list(result.get("topologies") or []),
        "preconditions": list(result.get("preconditions") or []),
        "unmet": list(result.get("unmet") or []),
    }


def record_design(workspace: Path, result: dict[str, Any]) -> Path:
    """Merge the design checklist into results/selection.json.

    A standalone phase run (``run --phase full``) does not go through
    ``run_all``; recording the checklist keeps a later ``score``/``report``
    from silently presenting that run as an unlabelled design.
    """
    path = Path(workspace).resolve() / "results" / "selection.json"
    record: dict[str, Any] = {}
    if path.is_file():
        try:
            data = read_json(path)
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            record = data
    record["design_profile"] = design_summary(result)
    record.setdefault("generated_at", utc_now_iso())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return path


def describe(result: dict[str, Any]) -> str:
    """A short human-readable checklist for the terminal."""
    lines = [f"design: {result.get('status')}"]
    for check in result.get("preconditions", []):
        marker = "ok" if check.get("ok") else ("FAIL" if check.get("required") else "n/a")
        lines.append(f"  [{marker}] {check.get('title')}: {check.get('detail')}")
    return "\n".join(lines)
