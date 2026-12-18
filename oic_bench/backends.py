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
STUB_LABEL = "stub (deterministic plumbing, not evidence about a model)"


class BudgetExceeded(RuntimeError):
    """Raised when a process would exceed its hard cost cap."""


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

    def _token(self) -> str:
        credential = env_value(self.key_env, self.workspace)
        if not credential:
            raise RuntimeError(f"missing environment variable: {self.key_env}")
        data = self._post_form(
            "https://iam.cloud.ibm.com/identity/token",
            self._iam_form(credential),
        )
        return str(data.get("access_token", ""))

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        started = time.perf_counter()
        payload = {
            "model_id": self.model,
            "input": prompt,
            "project_id": self.project,
            "parameters": {"temperature": temperature, "max_new_tokens": 512},
        }
        data = self._post_json(
            f"{self.url}/ml/v1/text/generation?version=2024-05-31",
            payload,
            headers={"Authorization": f"Bearer {self._token()}"},
        )
        results = data.get("results") or []
        text = str(results[0].get("generated_text", "")) if results else ""
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or estimate_tokens(prompt))
        output_tokens = int(usage.get("generated_tokens") or estimate_tokens(text))
        cost = _price(0.0, input_tokens, output_tokens, self.prices)
        self.tracker.add(cost)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return BackendResult(text, input_tokens, output_tokens, cost, latency_ms)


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
