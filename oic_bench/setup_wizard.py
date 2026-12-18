"""Interactive setup: use case, provider, credentials, first model.

Credentials are written to ``.env`` (gitignored) and never printed, logged or
committed. The wizard verifies the provider before saving it; ``--skip-verify``
is available for an offline machine.
"""

from __future__ import annotations

import getpass
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .backends import CostTracker, WatsonxBackend, load_model_configs, models_path
from .util import env_value
from .workspace import init_workspace

USE_CASE_NOTE = (
    "The frozen bed for this use case lives in `data/cases/` with its policy in "
    "`data/policy.json`. The gold key is PROVISIONAL until a domain expert signs it."
)

ENV_EXAMPLE = """\
# Copy to .env (gitignored). Never commit real keys.
WATSONX_APIKEY=
WATSONX_PROJECT_ID=
OPENAI_API_KEY=
CURVEBENDER_API_KEY=
"""

CURVEBEND_URL = "https://litellm.cb.ete.res.ibm.com/v1"
CURVEBEND_DEFAULT_MODEL = "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017"


def _ask(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or (default or "")


def _ask_secret(label: str) -> str:
    return getpass.getpass(f"{label} (not echoed): ").strip()


def save_credential(root: Path, key_env: str, credential: str) -> None:
    """Persist one credential in the gitignored .env (mode 0600)."""
    _write_env(root, key_env, credential)


def save_use_case(root: Path, description: str) -> None:
    """Persist the use case so a rerun reuses it instead of asking again."""
    (root / "USE_CASE.md").write_text(
        "# Use case\n\n" + description.strip() + "\n\n" + USE_CASE_NOTE + "\n",
        encoding="utf-8",
    )


def load_use_case(root: Path) -> str:
    """Read the saved use-case paragraph, without the wizard's boilerplate."""
    path = root / "USE_CASE.md"
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if USE_CASE_NOTE in text:
        text = text.split(USE_CASE_NOTE, 1)[0]
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return " ".join(lines).strip()


def _write_env(root: Path, key: str, value: str) -> None:
    path = root / ".env"
    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if line.strip().startswith(f"{key}="):
            lines[index] = f"{key}={value}"
            replaced = True
            break
    if not replaced:
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    os.environ[key] = value


def _write_models(root: Path, config: dict[str, Any] | None, keep_stub: bool) -> None:
    """Write the primary model, keeping the WS4 sweep a previous run saved.

    The first entry in ``models.json`` is the primary: it runs WS1-WS3. Every
    later entry is part of the WS4 sweep. A rerun replaces the primary and keeps
    the sweep, so models added for WS4 are not silently dropped.
    """
    models: list[dict[str, Any]] = []
    if keep_stub:
        models.append(
            {
                "name": "stub",
                "backend": "stub",
                "model": "stub-1",
                "label": "stub (deterministic plumbing, not evidence about a model)",
            }
        )
    if config:
        models.append(config)
        existing = load_model_configs(root) if models_path(root).is_file() else []
        names = {str(item.get("name")) for item in models}
        for index, item in enumerate(existing):
            if index == 0:
                # The previous primary is replaced by the model chosen now.
                continue
            entry = dict(item)
            name = str(entry.get("name"))
            if name in names or str(entry.get("backend")) == "stub":
                continue
            models.append(entry)
            names.add(name)
    path = models_path(root)
    path.write_text(
        json.dumps({"models": models}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _get_json(url: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(url, method="GET")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _verify_ollama(url: str, model: str) -> str | None:
    try:
        data = _get_json(f"{url.rstrip('/')}/api/tags")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return f"cannot reach Ollama at {url}: {exc}"
    names = [str(item.get("name", "")) for item in data.get("models", [])]
    if model not in names:
        return f"Ollama is reachable but {model!r} is not pulled (run: ollama pull {model})"
    return None


def _verify_watsonx(
    key_env: str, project: str, url: str, workspace: Path | None = None
) -> str | None:
    if not env_value(key_env, workspace):
        return f"{key_env} is empty"
    if not project:
        return "watsonx project id is empty"
    try:
        backend = WatsonxBackend(
            model="ibm/granite-3-8b-instruct",
            tracker=CostTracker(cap_usd=0.0),
            project=project,
            url=url,
            key_env=key_env,
            workspace=workspace,
        )
        token = backend._token()  # noqa: SLF001 - the wizard verifies the credential
    except Exception as exc:  # noqa: BLE001
        return f"watsonx credential check failed: {type(exc).__name__}: {exc}"
    return None if token else "IAM returned no token"


def _verify_openai(url: str, key_env: str, workspace: Path | None = None) -> str | None:
    key = env_value(key_env, workspace)
    if not key:
        return f"{key_env} is empty"
    try:
        _get_json(
            f"{url.rstrip('/')}/models",
            {"Authorization": f"Bearer {key}"},
        )
    except Exception as exc:  # noqa: BLE001
        return f"OpenAI-compatible endpoint check failed: {type(exc).__name__}: {exc}"
    return None


def run_setup(
    root: Path,
    *,
    description: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    url: str | None = None,
    key_env: str | None = None,
    project: str | None = None,
    credential: str | None = None,
    keep_stub: bool = False,
    skip_verify: bool = False,
    yes: bool = False,
) -> dict[str, Any]:
    root = root.resolve()
    init_workspace(root, demo=not bool(description))
    env_example = root / ".env.example"
    if not env_example.exists():
        env_example.write_text(ENV_EXAMPLE, encoding="utf-8")

    if description is None and not yes:
        description = input(
            "Use case in one paragraph (decision, domain, evidence sources): "
        ).strip()
    if description:
        save_use_case(root, description)

    provider = provider or ("ollama" if yes else _ask("Provider (ollama/watsonx/openai-compatible/skip)", "ollama"))
    config: dict[str, Any] | None = None
    verification: str | None = None

    if provider == "skip":
        _write_models(root, None, keep_stub)
        return {"provider": "skip", "config": None, "verification": "skipped"}

    if provider == "ollama":
        model = model or ("granite4.1:8b" if yes else _ask("Ollama model", "granite4.1:8b"))
        url = url or ("http://localhost:11434" if yes else _ask("Ollama URL", "http://localhost:11434"))
        config = {
            "name": f"ollama-{model}",
            "backend": "ollama",
            "model": model,
            "base_url": url,
            "label": f"ollama:{model}",
        }
        if not skip_verify:
            verification = _verify_ollama(url, model)

    elif provider == "watsonx":
        model = model or (
            "ibm/granite-3-8b-instruct" if yes else _ask("watsonx model id", "ibm/granite-3-8b-instruct")
        )
        key_env = key_env or ("WATSONX_APIKEY" if yes else _ask("Credential variable name", "WATSONX_APIKEY"))
        project = project or os.environ.get("WATSONX_PROJECT_ID") or ("" if yes else _ask("watsonx project id"))
        url = url or (
            "https://us-south.ml.cloud.ibm.com"
            if yes
            else _ask("watsonx URL", "https://us-south.ml.cloud.ibm.com")
        )
        if credential:
            _write_env(root, key_env, credential)
        elif not os.environ.get(key_env) and not yes:
            secret = _ask_secret(key_env)
            if secret:
                _write_env(root, key_env, secret)
        if project:
            _write_env(root, "WATSONX_PROJECT_ID", project)
        config = {
            "name": f"watsonx-{model}",
            "backend": "watsonx",
            "model": model,
            "project": project,
            "url": url,
            "key_env": key_env,
            "label": f"watsonx:{model}",
        }
        if not skip_verify:
            verification = _verify_watsonx(key_env, project or "", url, root)

    elif provider == "curvebend":
        # The colleague has the key, not our wrapper script. The endpoint and
        # the default model are built in; only the key is asked for.
        url = url or CURVEBEND_URL
        key_env = key_env or "CURVEBENDER_API_KEY"
        model = model or CURVEBEND_DEFAULT_MODEL
        if credential:
            _write_env(root, key_env, credential)
        elif not os.environ.get(key_env) and not yes:
            secret = _ask_secret(key_env)
            if secret:
                _write_env(root, key_env, secret)
        config = {
            "name": f"curvebend-{model}",
            "backend": "openai_compatible",
            "model": model,
            "base_url": url,
            "key_env": key_env,
            "label": f"curvebend:{model}",
        }
        if not skip_verify:
            verification = _verify_openai(url, key_env, root)

    elif provider == "openai-compatible":
        if not url:
            if yes:
                raise ValueError("--url is required with --yes for openai-compatible")
            url = _ask("Base URL (ends before /chat/completions)")
        if not model:
            if yes:
                raise ValueError("--model is required with --yes for openai-compatible")
            model = _ask("Model id")
        key_env = key_env or ("OPENAI_API_KEY" if yes else _ask("Credential variable name", "OPENAI_API_KEY"))
        if credential:
            _write_env(root, key_env, credential)
        elif not os.environ.get(key_env) and not yes:
            secret = _ask_secret(key_env)
            if secret:
                _write_env(root, key_env, secret)
        config = {
            "name": f"openai-compatible-{model}",
            "backend": "openai_compatible",
            "model": model,
            "base_url": url,
            "key_env": key_env,
            "label": f"openai-compatible:{model}",
        }
        if not skip_verify:
            verification = _verify_openai(url, key_env, root)
    else:
        raise ValueError(f"unknown provider: {provider}")

    if verification and not skip_verify:
        # Do not save a model that cannot answer. The error names the fix.
        raise RuntimeError(verification)

    _write_models(root, config, keep_stub)
    return {
        "provider": provider,
        "config": config,
        "verification": "ok",
        "env": str(root / ".env"),
        "description": description,
    }
