from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from oic_bench import setup_wizard


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def _http_error(status: int, payload: dict) -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps(payload).encode("utf-8"))
    return urllib.error.HTTPError(
        "https://example.invalid", status, "error", {}, body
    )


_MODEL = "mistral-large-2512"


class _ProbeTransport:
    """A mocked watsonx HTTP transport: IAM, model specs, then one chat call."""

    def __init__(self, chat_error: urllib.error.HTTPError | None = None) -> None:
        self.chat_error = chat_error
        self.urls: list[str] = []

    def __call__(self, request: object, timeout: float | None = None) -> _FakeResponse:
        url = getattr(request, "full_url", str(request))
        self.urls.append(url)
        if "iam.cloud.ibm.com" in url:
            return _FakeResponse({"access_token": "fake-token"})
        if "foundation_model_specs" in url:
            return _FakeResponse(
                {
                    "resources": [
                        {
                            "model_id": _MODEL,
                            "functions": ["text_chat"],
                        }
                    ]
                }
            )
        if "text/chat" in url:
            if self.chat_error is not None:
                raise self.chat_error
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                }
            )
        raise AssertionError(f"unexpected URL: {url}")


class WatsonxSetupProbeTests(unittest.TestCase):
    def test_setup_probes_the_chosen_model_over_http(self) -> None:
        transport = _ProbeTransport()
        with mock.patch.dict(os.environ, {"FAKE_WATSONX_KEY": "fake-token"}), mock.patch(
            "urllib.request.urlopen", transport
        ):
            problem = setup_wizard._verify_watsonx(
                "FAKE_WATSONX_KEY",
                "project-1",
                "https://example.invalid",
                _MODEL,
            )
        self.assertIsNone(problem)
        # The probe must reach the model endpoint, not stop at the IAM token.
        self.assertTrue(any("text/chat" in url for url in transport.urls), transport.urls)

    def test_an_invalid_project_fails_setup_not_the_later_run(self) -> None:
        transport = _ProbeTransport(
            chat_error=_http_error(
                404,
                {
                    "errors": [
                        {
                            "code": "container_not_found",
                            "message": "project not found",
                        }
                    ]
                },
            )
        )
        with mock.patch.dict(os.environ, {"FAKE_WATSONX_KEY": "fake-token"}), mock.patch(
            "urllib.request.urlopen", transport
        ):
            problem = setup_wizard._verify_watsonx(
                "FAKE_WATSONX_KEY",
                "invalid-project",
                "https://example.invalid",
                _MODEL,
            )
        self.assertIsNotNone(problem)
        assert problem is not None
        self.assertIn("project/model check failed", problem)
        self.assertIn(_MODEL, problem)
        self.assertIn("container_not_found", problem)


if __name__ == "__main__":
    unittest.main()
