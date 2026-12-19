from __future__ import annotations

import io
import json
import unittest
import urllib.error

from oic_bench.backends import (
    CostTracker,
    WatsonxApiError,
    WatsonxBackend,
    watsonx_functions,
    watsonx_text_model_ids,
)


def _http_error(status: int, payload: dict) -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps(payload).encode("utf-8"))
    return urllib.error.HTTPError(
        "https://example.invalid", status, "error", {}, body
    )


class WatsonxAuthTests(unittest.TestCase):
    def test_iam_body_is_form_encoded_not_json(self) -> None:
        # A fake credential, composed from pieces so secret scanners do not flag it.
        credential = "".join(["fake", "-", "api", "key"])
        body = WatsonxBackend._iam_form(credential).decode("utf-8")
        self.assertTrue(body.startswith("grant_type="))
        self.assertIn("grant_type=urn%3Aibm%3Aparams%3Aoauth%3Agrant-type%3Aapikey", body)
        self.assertIn("apikey=" + credential, body)
        self.assertNotIn("{", body)


class WatsonxEndpointTests(unittest.TestCase):
    def _backend(self) -> WatsonxBackend:
        backend = WatsonxBackend(
            "mistral-large-2512",
            CostTracker(cap_usd=1.0),
            "project-1",
            key_env="FAKE_WATSONX_KEY",
        )
        backend._token = lambda: "fake-token"  # type: ignore[method-assign]
        return backend

    def test_text_chat_is_used_when_the_model_declares_it(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: {"text_chat"}  # type: ignore[method-assign]
        calls: list[str] = []

        def post(url: str, payload: dict, headers: dict | None = None) -> dict:
            calls.append(url)
            return {
                "choices": [{"message": {"content": "chat answer"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }

        backend._post_json = post  # type: ignore[method-assign]
        result = backend.complete("hello")
        self.assertEqual(result.text, "chat answer")
        self.assertEqual(len(calls), 1)
        self.assertIn("/ml/v1/text/chat", calls[0])
        self.assertEqual(result.input_tokens, 7)
        self.assertEqual(result.output_tokens, 3)

    def test_text_generation_is_used_when_the_model_only_declares_it(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: {"text_generation"}  # type: ignore[method-assign]
        calls: list[str] = []

        def post(url: str, payload: dict, headers: dict | None = None) -> dict:
            calls.append(url)
            return {
                "results": [{"generated_text": "generation answer"}],
                "usage": {"input_tokens": 5, "generated_tokens": 2},
            }

        backend._post_json = post  # type: ignore[method-assign]
        result = backend.complete("hello")
        self.assertEqual(result.text, "generation answer")
        self.assertEqual(len(calls), 1)
        self.assertIn("/ml/v1/text/generation", calls[0])

    def test_unsupported_endpoint_falls_back_to_the_other_one(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: {"text_generation"}  # type: ignore[method-assign]
        calls: list[str] = []

        def post(url: str, payload: dict, headers: dict | None = None) -> dict:
            calls.append(url)
            if "text/generation" in url:
                raise _http_error(
                    400,
                    {
                        "errors": [
                            {
                                "code": "model_no_support_for_function",
                                "message": "model does not support text_generation",
                            }
                        ]
                    },
                )
            return {
                "choices": [{"message": {"content": "fallback answer"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            }

        backend._post_json = post  # type: ignore[method-assign]
        result = backend.complete("hello")
        self.assertEqual(result.text, "fallback answer")
        self.assertEqual([("text/chat" if "text/chat" in url else "text/generation") for url in calls],
                         ["text/generation", "text/chat"])

    def test_a_model_with_no_text_function_is_rejected_before_any_call(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: {  # type: ignore[method-assign]
            "base_foundation_model_deployable",
            "lora_fine_tune_trainable",
        }
        calls: list[str] = []
        backend._post_json = lambda *args, **kwargs: calls.append("called")  # type: ignore[method-assign]
        with self.assertRaises(WatsonxApiError) as caught:
            backend.complete("hello")
        self.assertIn("no text endpoint", str(caught.exception))
        self.assertIn("text_chat", str(caught.exception))
        self.assertEqual(calls, [])

    def test_an_invalid_project_is_named(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: None  # type: ignore[method-assign]

        def post(url: str, payload: dict, headers: dict | None = None) -> dict:
            raise _http_error(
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

        backend._post_json = post  # type: ignore[method-assign]
        with self.assertRaises(WatsonxApiError) as caught:
            backend.complete("hello")
        self.assertIn("project id", str(caught.exception))
        self.assertIn("container_not_found", str(caught.exception))

    def test_both_endpoints_unsupported_gives_a_clear_error(self) -> None:
        backend = self._backend()
        backend.model_functions = lambda: None  # type: ignore[method-assign]

        def post(url: str, payload: dict, headers: dict | None = None) -> dict:
            raise _http_error(
                400,
                {
                    "errors": [
                        {
                            "code": "model_no_support_for_function",
                            "message": "not supported",
                        }
                    ]
                },
            )

        backend._post_json = post  # type: ignore[method-assign]
        with self.assertRaises(WatsonxApiError) as caught:
            backend.complete("hello")
        self.assertIn("supports neither", str(caught.exception))


class WatsonxModelFilterTests(unittest.TestCase):
    def test_functions_accept_live_objects_and_mock_strings(self) -> None:
        live = {
            "functions": [
                {"id": "autoai_rag"},
                {"id": "text_chat"},
                {"id": "text_generation"},
            ]
        }
        self.assertEqual(
            watsonx_functions(live),
            {"autoai_rag", "text_chat", "text_generation"},
        )
        self.assertEqual(
            watsonx_functions({"functions": ["text_chat", "embedding"]}),
            {"text_chat", "embedding"},
        )
        self.assertEqual(watsonx_functions({"functions": "text_chat"}), {"text_chat"})
        self.assertEqual(watsonx_functions({}), set())

    def test_only_models_with_a_text_function_are_listed(self) -> None:
        specs = {
            "resources": [
                {
                    "model_id": "meta-llama/llama-3-1-8b",
                    "functions": [
                        "base_foundation_model_deployable",
                        "lora_fine_tune_trainable",
                    ],
                },
                {"model_id": "mistralai/mistral-large-2512", "functions": ["text_chat"]},
                {
                    "model_id": "ibm/granite-3-8b-instruct",
                    "functions": ["text_chat", "text_generation"],
                },
                {"model_id": "intfloat/multilingual-e5-large", "functions": ["embedding"]},
                {"model_id": "no-functions-model", "functions": []},
            ]
        }
        self.assertEqual(
            watsonx_text_model_ids(specs),
            ["ibm/granite-3-8b-instruct", "mistralai/mistral-large-2512"],
        )


if __name__ == "__main__":
    unittest.main()
