"""The three selectable test-model groups.

CurveBend is the primary/generation path. Local Ollama, CurveBend test models
and watsonx.ai are independent groups: each can be on or off, and a group that
is off contributes no model, endpoint or credential requirement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .util import env_value

GROUPS = ("local", "curvebend", "watsonx")
GROUP_LABELS = {
    "local": "Local / on-prem (Ollama)",
    "curvebend": "CurveBend test models",
    "watsonx": "watsonx.ai",
}


def _validated(values: list[str] | tuple[str, ...] | None) -> list[str]:
    chosen: list[str] = []
    for value in values or []:
        name = str(value).strip().lower()
        if name not in GROUPS:
            raise ValueError(
                f"unknown test-model group {value!r}; choose from {', '.join(GROUPS)}"
            )
        if name not in chosen:
            chosen.append(name)
    return chosen


def group_of(config: dict[str, Any]) -> str:
    """The explicit group, or the one implied by the backend.

    Existing ``models.json`` files predate groups, so the backend is the
    fallback: Ollama is local, watsonx is watsonx and an OpenAI-compatible
    endpoint (including CurveBend) is the hosted test group.
    """
    explicit = str(config.get("group") or "").strip().lower()
    if explicit:
        return explicit
    backend = str(config.get("backend", "stub")).strip().lower()
    if backend == "ollama":
        return "local"
    if backend == "watsonx":
        return "watsonx"
    if backend == "openai_compatible":
        return "curvebend"
    return backend or "stub"


def normalise_groups(
    enabled: list[str] | tuple[str, ...] | None,
    disabled: list[str] | tuple[str, ...] | None = None,
    configs: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Resolve the on/off flags into an ordered list of enabled groups.

    With no positive selection, every group present in the configuration is
    enabled, which keeps the historical behaviour for existing workspaces.
    An explicit positive selection enables exactly those groups. ``disabled``
    always wins, so ``--group watsonx --no-group watsonx`` means off.
    """
    positive = _validated(enabled)
    negative = set(_validated(disabled))
    if enabled is None:
        present = {group_of(config) for config in (configs or [])}
        chosen = [group for group in GROUPS if group in present]
    else:
        chosen = [group for group in GROUPS if group in set(positive)]
    return [group for group in chosen if group not in negative]


def unavailable_reason(config: dict[str, Any], workspace: Path) -> str | None:
    """Why this configured model cannot run, without making a network call.

    A local Ollama endpoint needs no key. Hosted groups need their credential
    (environment variable or the gitignored ``.env``); watsonx also needs a
    project id. The reason never contains the credential value.
    """
    group = group_of(config)
    backend = str(config.get("backend", "stub")).strip().lower()
    name = str(config.get("name", config.get("model", "model")))
    if backend == "stub":
        return None
    if backend == "ollama":
        if not str(config.get("base_url") or "").strip():
            return f"{group} group: missing Ollama base URL (model {name})"
        return None
    if backend == "openai_compatible":
        key_env = str(config.get("key_env") or "OPENAI_API_KEY")
        if not str(config.get("base_url") or "").strip():
            return f"{group} group: missing base URL (model {name})"
        if not env_value(key_env, workspace):
            return (
                f"{group} group: missing environment variable: {key_env} "
                f"(model {name})"
            )
        return None
    if backend == "watsonx":
        key_env = str(config.get("key_env") or "WATSONX_APIKEY")
        if not env_value(key_env, workspace):
            return (
                f"{group} group: missing environment variable: {key_env} "
                f"(model {name})"
            )
        if not str(config.get("project") or "").strip():
            return f"{group} group: missing project id (model {name})"
        return None
    return f"unknown backend {backend!r} (model {name})"


def select_models(
    workspace: Path,
    configs: list[dict[str, Any]],
    enabled: list[str] | tuple[str, ...] | None = None,
    disabled: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(selected, skipped)`` for the enabled groups.

    Skipped entries carry a reason and are reported, never fatal: a group that
    is on but missing its key is ``not measured`` rather than an invented run.
    The ungrouped demo stub is kept only when no explicit group filter is given.
    """
    chosen = set(normalise_groups(enabled, disabled, configs))
    explicit_filter = enabled is not None
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for config in configs:
        group = group_of(config)
        if group in GROUPS:
            if group not in chosen:
                continue
            reason = unavailable_reason(config, workspace)
            if reason:
                skipped.append(
                    {
                        "group": group,
                        "model": str(config.get("name", config.get("model", ""))),
                        "reason": reason,
                    }
                )
                continue
        elif explicit_filter:
            # A stub or another ungrouped model is demo plumbing, not a
            # selectable study group. Explicit selection means only groups.
            continue
        selected.append(config)
    return selected, skipped


def prompt_groups(
    default: list[str] | tuple[str, ...] | None = None,
    ask: Any = input,
) -> list[str]:
    """Ask one yes/no question per group; empty input keeps the default.

    This is the interactive twin of ``--group`` / ``--no-group``: every group
    is asked independently, so turning watsonx off never implies anything
    about the local or CurveBend group.
    """
    defaults = list(GROUPS) if default is None else _validated(default)
    enabled: list[str] = []
    for group in GROUPS:
        include_by_default = group in defaults
        marker = "Y/n" if include_by_default else "y/N"
        answer = str(ask(f"Include {GROUP_LABELS[group]}? [{marker}] ")).strip().lower()
        include = include_by_default if not answer else answer in {"y", "yes"}
        if include:
            enabled.append(group)
    return enabled


def selection_record(
    all_configs: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    enabled: list[str] | tuple[str, ...] | None = None,
    disabled: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """The persisted record of what was on, what was off and what was skipped."""
    enabled_groups = normalise_groups(enabled, disabled, all_configs)
    return {
        "enabled_groups": enabled_groups,
        "disabled_groups": [group for group in GROUPS if group not in enabled_groups],
        "selected_models": [
            {
                "name": str(config.get("name")),
                "group": group_of(config),
                "model": str(config.get("model", config.get("name"))),
            }
            for config in selected
        ],
        "skipped": list(skipped),
    }
