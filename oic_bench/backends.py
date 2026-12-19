"""Model backends and the hard cost guardrail.

The demo and every test use the deterministic stub. It is plumbing, not
evidence about any real model, and the report says so.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .util import env_value, read_json, utc_now_iso, write_json

# Conservative list prices, USD per million tokens. They are deliberately
# higher than current small-model prices so a cap trips early rather than late.
DEFAULT_PRICES = {
    "input_per_million": 5.0,
    "output_per_million": 15.0,
}
DEFAULT_CAP_USD = 2.0
# A provider read often needs longer than the per-request timeout allows. One
# retry at this ceiling recovers the case instead of scoring the timeout wrong.
DEFAULT_RETRY_TIMEOUT = 600.0
STUB_LABEL = "stub (deterministic plumbing, not evidence about a model)"

WATSONX_VERSION = "2024-05-31"
WATSONX_SPECS_VERSION = "2024-05-01"
# The two endpoints this harness can drive. A model may support one or both.
WATSONX_TEXT_FUNCTIONS = ("text_chat", "text_generation")
# The watsonx text chat endpoint returns at most 1024 output tokens.
WATSONX_CHAT_MAX_TOKENS = 1024
WATSONX_GENERATION_MAX_NEW_TOKENS = 1024


class BudgetExceeded(RuntimeError):
    """Raised when a process would exceed its hard cost cap."""


def is_timeout_error(exc: BaseException) -> bool:
    """True only for a read/connect timeout, never for a provider HTTP error.

    ``urllib`` raises ``TimeoutError`` for a read timeout and wraps a connect
    timeout in ``URLError(reason=TimeoutError(...))``. A 401/4xx/5xx is an
    ``HTTPError`` (or a ``WatsonxApiError``) and must not be retried.
    """
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        getattr(exc, "reason", None), TimeoutError
    ):
        return True
    return False


class WatsonxApiError(RuntimeError):
    """A watsonx HTTP error, with the API error code when the body carries one."""

    def __init__(
        self, message: str, *, status: int | None = None, code: str = "", detail: str = ""
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.detail = detail


def _function_name(function: Any) -> str:
    if isinstance(function, dict):
        return str(function.get("id") or "")
    return str(function)


def watsonx_functions(spec: dict[str, Any]) -> set[str]:
    """The ``functions`` list of one foundation-model spec, as a set.

    The live ``foundation_model_specs`` response returns objects such as
    ``{"id": "text_chat"}``; older mocks and some clients return plain strings.
    Accept both shapes.
    """
    functions = spec.get("functions") or []
    if isinstance(functions, str):
        functions = [functions]
    if not isinstance(functions, list):
        return set()
    return {
        name
        for name in (_function_name(function) for function in functions)
        if name
    }


def watsonx_text_model_ids(specs: dict[str, Any]) -> list[str]:
    """Model ids whose ``functions`` include text_chat or text_generation.

    The name is deliberately not used: a model whose name looks like a chat
    model can still be base-only, and a deployable base model may not expose a
    text endpoint at all.
    """
    wanted = set(WATSONX_TEXT_FUNCTIONS)
    ids = {
        str(item.get("model_id"))
        for item in specs.get("resources", []) or []
        if item.get("model_id") and watsonx_functions(item) & wanted
    }
    return sorted(ids)


def _watsonx_http_error(exc: urllib.error.HTTPError, what: str) -> WatsonxApiError:
    """Turn urllib's HTTPError into an error that names the watsonx code."""
    raw = ""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        raw = ""
    detail = raw.strip()
    code = ""
    payload: Any = None
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        payload = None
    if isinstance(payload, dict):
        errors = payload.get("errors")
        first = errors[0] if isinstance(errors, list) and errors else None
        if isinstance(first, dict):
            code = str(first.get("code") or "")
            detail = str(first.get("message") or detail)
        elif isinstance(payload.get("code"), str):
            code = str(payload["code"])
            detail = str(payload.get("message") or detail)
    label = f"HTTP {exc.code}"
    if code:
        label += f" {code}"
    message = f"{what}: {label}"
    if detail:
        message += f": {detail}"
    return WatsonxApiError(message, status=exc.code, code=code, detail=detail)


@dataclass
class BackendResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


class CostTracker:
    def __init__(self, cap_usd: float = DEFAULT_CAP_USD) -> None:
        self.cap_usd = float(cap_usd)
        self.spent_usd = 0.0

    def add(self, cost_usd: float) -> None:
        if cost_usd < 0:
            return
        self.spent_usd += float(cost_usd)
        if self.spent_usd > self.cap_usd + 1e-12:
            raise BudgetExceeded(
                f"hard cost cap exceeded: spent ${self.spent_usd:.4f} > ${self.cap_usd:.4f}"
            )

    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _price(cost_usd: float, input_tokens: int, output_tokens: int, prices: dict[str, float]) -> float:
    del cost_usd
    return (
        input_tokens / 1_000_000.0 * float(prices.get("input_per_million", 5.0))
        + output_tokens / 1_000_000.0 * float(prices.get("output_per_million", 15.0))
    )


class StubBackend:
    """Deterministic backend used for tests, demos and the example report.

    The stub is still plumbing, not evidence about a model, but it follows the
    ReAct protocol: when the prompt offers the search tool and carries no
    observation yet, it replies with one action so the loop is exercised.
    """

    REACT_INSTRUCTION = 'ACTION: search("terms")'

    def __init__(self, model: str = "stub-1", label: str = STUB_LABEL) -> None:
        self.model = model
        self.label = label
        self.name = "stub"

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        started = time.perf_counter()
        del temperature
        if self.REACT_INSTRUCTION in prompt and "Observations:" not in prompt:
            text = f'ACTION: search("{self._search_query(prompt)}")'
        else:
            text = json.dumps(self._answer(prompt), sort_keys=True)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return BackendResult(
            text=text,
            input_tokens=estimate_tokens(prompt),
            output_tokens=estimate_tokens(text),
            cost_usd=0.0,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _search_query(prompt: str) -> str:
        question = ""
        for line in prompt.splitlines():
            lowered = line.lower()
            if "question:" in lowered or "| question |" in lowered:
                question = re.sub(r"(?i)^.*?(decision question|question)\s*:\s*", "", line)
                break
        stopwords = {
            "should", "what", "when", "where", "which", "would", "could",
            "does", "this", "that", "have", "with", "from", "into", "before",
            "decision", "question",
        }
        words = [
            word.lower()
            for word in re.findall(r"[a-zA-Z_]{4,}", question)
            if word.lower() not in stopwords
        ]
        if not words:
            return "evidence"
        return max(words, key=len)

    @staticmethod
    def _view_text(prompt: str) -> str:
        if "<<<VIEW>>>" in prompt and "<<<END VIEW>>>" in prompt:
            start = prompt.index("<<<VIEW>>>") + len("<<<VIEW>>>")
            end = prompt.index("<<<END VIEW>>>")
            return prompt[start:end]
        return prompt

    def _answer(self, prompt: str) -> dict[str, str]:
        view = self._view_text(prompt)
        lower = view.lower()
        question_text = " ".join(
            line for line in view.splitlines()
            if "question:" in line.lower() or "| question |" in line.lower()
        )
        if re.search(r"\b(hypothetical|hypothetically|counterfactual|what if)\b", question_text.lower()):
            return {"decision": "escalate", "rule": "R-HYPOTHETICAL", "reason": "counterfactual"}
        if re.search(r"missing[_ ](?:required[_ ])?source", lower):
            return {"decision": "escalate", "rule": "R-MISSING", "reason": "incomplete evidence"}
        if re.search(r"stale[_ ]source", lower):
            return {"decision": "escalate", "rule": "R-STALE", "reason": "stale evidence"}
        if re.search(r"conflict[ _]in|\| conflict \||conflicting sources", lower):
            return {"decision": "escalate", "rule": "R-CONFLICT", "reason": "conflicting evidence"}
        moisture = self._moisture(view)
        if moisture is not None and moisture < 30.0:
            return {"decision": "intervene", "rule": "R-IRRIGATE-DRY", "reason": "dry soil"}
        return {"decision": "no_intervention", "rule": "R-NO-ACTION", "reason": "no trigger"}

    @staticmethod
    def _moisture(view: str) -> float | None:
        for line in view.splitlines():
            if "moisture" not in line.lower():
                continue
            match = re.search(r"value\D{0,18}(\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if not match:
                match = re.search(r"moisture\D{0,60}?(\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
        return None


class RemoteBackend:
    def __init__(
        self,
        model: str,
        tracker: CostTracker,
        prices: dict[str, float] | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.tracker = tracker
        self.prices = dict(DEFAULT_PRICES)
        if prices:
            self.prices.update(prices)
        self.timeout = timeout

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            request.add_header(key, value)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class OllamaBackend(RemoteBackend):
    name = "ollama"

    def __init__(
        self,
        model: str,
        tracker: CostTracker,
        base_url: str = "http://localhost:11434",
        prices: dict[str, float] | None = None,
        timeout: float = 300.0,
    ) -> None:
        super().__init__(
            model=model,
            tracker=tracker,
            prices={"input_per_million": 0.0, "output_per_million": 0.0}
            if prices is None
            else prices,
            timeout=timeout,
        )
        self.base_url = base_url.rstrip("/")

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = self._post_json(f"{self.base_url}/api/generate", payload)
        text = str(data.get("response", ""))
        input_tokens = int(data.get("prompt_eval_count") or estimate_tokens(prompt))
        output_tokens = int(data.get("eval_count") or estimate_tokens(text))
        cost = _price(0.0, input_tokens, output_tokens, self.prices)
        self.tracker.add(cost)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return BackendResult(text, input_tokens, output_tokens, cost, latency_ms)


class OpenAICompatibleBackend(RemoteBackend):
    name = "openai_compatible"

    def __init__(
        self,
        model: str,
        tracker: CostTracker,
        base_url: str,
        key_env: str,
        workspace: Path | None = None,
        prices: dict[str, float] | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(model=model, tracker=tracker, prices=prices, timeout=timeout)
        self.base_url = base_url.rstrip("/")
        self.key_env = key_env
        self.workspace = workspace

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        started = time.perf_counter()
        credential = env_value(self.key_env, self.workspace)
        if not credential:
            raise RuntimeError(f"missing environment variable: {self.key_env}")
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = self._post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {credential}"},
        )
        choices = data.get("choices") or []
        text = ""
        if choices:
            text = str(choices[0].get("message", {}).get("content", ""))
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or estimate_tokens(prompt))
        output_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        cost = _price(0.0, input_tokens, output_tokens, self.prices)
        self.tracker.add(cost)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return BackendResult(text, input_tokens, output_tokens, cost, latency_ms)


_MISSING = object()


class WatsonxBackend(RemoteBackend):
    name = "watsonx"

    def __init__(
        self,
        model: str,
        tracker: CostTracker,
        project: str,
        url: str = "https://us-south.ml.cloud.ibm.com",
        key_env: str = "WATSONX_APIKEY",
        workspace: Path | None = None,
        prices: dict[str, float] | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(model=model, tracker=tracker, prices=prices, timeout=timeout)
        self.project = project
        self.url = url.rstrip("/")
        self.key_env = key_env
        self.workspace = workspace
        self._functions_cache: Any = _MISSING

    @staticmethod
    def _iam_form(credential: str) -> bytes:
        """IAM expects a form body, not JSON. Keep the encoding testable."""
        return urllib.parse.urlencode(
            {
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": credential,
            }
        ).encode("utf-8")

    def _post_form(self, url: str, body: bytes) -> dict[str, Any]:
        request = urllib.request.Request(url, data=body, method="POST")
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
        request.add_header("Accept", "application/json")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _get_json(self, url: str, token: str) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _token(self) -> str:
        credential = env_value(self.key_env, self.workspace)
        if not credential:
            raise RuntimeError(f"missing environment variable: {self.key_env}")
        try:
            data = self._post_form(
                "https://iam.cloud.ibm.com/identity/token",
                self._iam_form(credential),
            )
        except urllib.error.HTTPError as exc:
            raise _watsonx_http_error(exc, "IAM token request") from exc
        token = str(data.get("access_token", ""))
        if not token:
            raise WatsonxApiError("IAM returned no access token")
        return token

    def model_functions(self) -> set[str] | None:
        """The model's functions from foundation_model_specs, or None if unknown.

        An empty set means the specs were read and the model exposes no text
        endpoint. None means the lookup itself failed, so the backend falls back
        to trying both endpoints and reports the real API error.
        """
        if self._functions_cache is not _MISSING:
            return self._functions_cache
        functions: set[str] | None = None
        try:
            data = self._get_json(
                f"{self.url}/ml/v1/foundation_model_specs?version={WATSONX_SPECS_VERSION}",
                self._token(),
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            data = None
        if isinstance(data, dict):
            for item in data.get("resources", []) or []:
                if str(item.get("model_id")) == self.model:
                    functions = watsonx_functions(item)
                    break
        self._functions_cache = functions
        return functions

    @staticmethod
    def _endpoint_order(functions: set[str] | None) -> list[str]:
        """Advertised endpoints first, then the other one as a fallback."""
        if functions is None:
            return list(WATSONX_TEXT_FUNCTIONS)
        advertised = [
            function for function in WATSONX_TEXT_FUNCTIONS if function in functions
        ]
        rest = [
            function for function in WATSONX_TEXT_FUNCTIONS if function not in functions
        ]
        return advertised + rest

    def _post_api_json(
        self, path: str, payload: dict[str, Any], token: str
    ) -> dict[str, Any]:
        try:
            return self._post_json(
                f"{self.url}{path}?version={WATSONX_VERSION}",
                payload,
                headers={"Authorization": f"Bearer {token}"},
            )
        except urllib.error.HTTPError as exc:
            raise _watsonx_http_error(exc, "watsonx request") from exc

    def _call_chat(
        self, prompt: str, temperature: float, token: str
    ) -> tuple[str, int, int]:
        payload = {
            "model_id": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "project_id": self.project,
            "parameters": {
                "temperature": temperature,
                "max_tokens": WATSONX_CHAT_MAX_TOKENS,
            },
        }
        data = self._post_api_json("/ml/v1/text/chat", payload, token)
        choices = data.get("choices") or []
        text = ""
        if choices:
            text = str(choices[0].get("message", {}).get("content", ""))
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or estimate_tokens(prompt))
        output_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        return text, input_tokens, output_tokens

    def _call_generation(
        self, prompt: str, temperature: float, token: str
    ) -> tuple[str, int, int]:
        payload = {
            "model_id": self.model,
            "input": prompt,
            "project_id": self.project,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": WATSONX_GENERATION_MAX_NEW_TOKENS,
            },
        }
        data = self._post_api_json("/ml/v1/text/generation", payload, token)
        results = data.get("results") or []
        text = str(results[0].get("generated_text", "")) if results else ""
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or estimate_tokens(prompt))
        output_tokens = int(usage.get("generated_tokens") or estimate_tokens(text))
        return text, input_tokens, output_tokens

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        started = time.perf_counter()
        token = self._token()
        functions = self.model_functions()
        if functions is not None and not (functions & set(WATSONX_TEXT_FUNCTIONS)):
            raise WatsonxApiError(
                f"watsonx model {self.model!r} has no text endpoint: functions "
                f"{sorted(functions) or '[]'}; choose a model whose functions include "
                "text_chat or text_generation"
            )
        failures: list[str] = []
        for function in self._endpoint_order(functions):
            try:
                if function == "text_chat":
                    text, input_tokens, output_tokens = self._call_chat(
                        prompt, temperature, token
                    )
                else:
                    text, input_tokens, output_tokens = self._call_generation(
                        prompt, temperature, token
                    )
            except WatsonxApiError as exc:
                failures.append(f"{function}: {exc}")
                if exc.code == "model_no_support_for_function":
                    continue
                if exc.code == "container_not_found":
                    raise WatsonxApiError(
                        "watsonx project id was not found (container_not_found); "
                        "check the project id and the API key's access",
                        status=exc.status,
                        code=exc.code,
                        detail=exc.detail,
                    ) from exc
                raise
            cost = _price(0.0, input_tokens, output_tokens, self.prices)
            self.tracker.add(cost)
            latency_ms = (time.perf_counter() - started) * 1000.0
            return BackendResult(text, input_tokens, output_tokens, cost, latency_ms)
        raise WatsonxApiError(
            f"watsonx model {self.model!r} supports neither text_chat nor "
            "text_generation: " + "; ".join(failures)
        )


def default_model_configs() -> list[dict[str, Any]]:
    return [
        {
            "name": "stub",
            "backend": "stub",
            "model": "stub-1",
            "label": STUB_LABEL,
        }
    ]


def models_path(workspace: Path) -> Path:
    return workspace / "models.json"


def load_model_configs(workspace: Path) -> list[dict[str, Any]]:
    path = models_path(workspace)
    if not path.is_file():
        return default_model_configs()
    data = read_json(path)
    models = data.get("models") if isinstance(data, dict) else data
    if not isinstance(models, list) or not models:
        return default_model_configs()
    return [dict(item) for item in models]


def save_model_configs(workspace: Path, models: list[dict[str, Any]]) -> None:
    write_json(models_path(workspace), {"models": models, "updated_at": utc_now_iso()})


def resolve_model(workspace: Path, name: str | None) -> dict[str, Any]:
    models = load_model_configs(workspace)
    if name is None:
        return models[0]
    for config in models:
        if config.get("name") == name:
            return config
    raise KeyError(f"unknown model: {name}")


def make_backend(
    config: dict[str, Any], workspace: Path, tracker: CostTracker
) -> Any:
    backend = str(config.get("backend", "stub"))
    model = str(config.get("model", config.get("name", "stub")))
    prices = config.get("prices")
    if backend == "stub":
        return StubBackend(model=model, label=str(config.get("label", STUB_LABEL)))
    if backend == "ollama":
        return OllamaBackend(
            model=model,
            tracker=tracker,
            base_url=str(config.get("base_url", "http://localhost:11434")),
            prices=prices,
            timeout=float(config.get("timeout", 300.0)),
        )
    if backend == "openai_compatible":
        return OpenAICompatibleBackend(
            model=model,
            tracker=tracker,
            base_url=str(config.get("base_url", "")),
            key_env=str(config.get("key_env", "OPENAI_API_KEY")),
            workspace=workspace,
            prices=prices,
            timeout=float(config.get("timeout", 120.0)),
        )
    if backend == "watsonx":
        return WatsonxBackend(
            model=model,
            tracker=tracker,
            project=str(config.get("project", "")),
            url=str(config.get("url", "https://us-south.ml.cloud.ibm.com")),
            key_env=str(config.get("key_env", "WATSONX_APIKEY")),
            workspace=workspace,
            prices=prices,
            timeout=float(config.get("timeout", 120.0)),
        )
    raise ValueError(f"unknown backend: {backend}")


def probe_models(workspace: Path) -> list[dict[str, Any]]:
    """List configured models and, for local models, ask Ollama what is present.

    No network call happens for the stub. Remote probes only run when the user
    asks for `models list`, never during a demo or a test.
    """
    configs = load_model_configs(workspace)
    report: list[dict[str, Any]] = []
    for config in configs:
        item = dict(config)
        backend = str(config.get("backend", "stub"))
        if backend == "ollama":
            try:
                url = str(config.get("base_url", "http://localhost:11434")).rstrip("/")
                with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as response:
                    tags = json.loads(response.read().decode("utf-8"))
                names = [str(entry.get("name")) for entry in tags.get("models", [])]
                item["available"] = str(config.get("model")) in names
                item["seen"] = names
            except (OSError, urllib.error.URLError, ValueError):
                item["available"] = False
                item["seen"] = []
        elif backend == "stub":
            item["available"] = True
        else:
            item["available"] = "unknown (env-gated, not probed)"
        report.append(item)
    return report
