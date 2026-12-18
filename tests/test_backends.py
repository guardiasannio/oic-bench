from __future__ import annotations

import unittest

from oic_bench.backends import WatsonxBackend


class WatsonxAuthTests(unittest.TestCase):
    def test_iam_body_is_form_encoded_not_json(self) -> None:
        # A fake credential, composed from pieces so secret scanners do not flag it.
        credential = "".join(["fake", "-", "api", "key"])
        body = WatsonxBackend._iam_form(credential).decode("utf-8")
        self.assertTrue(body.startswith("grant_type="))
        self.assertIn("grant_type=urn%3Aibm%3Aparams%3Aoauth%3Agrant-type%3Aapikey", body)
        self.assertIn("apikey=" + credential, body)
        self.assertNotIn("{", body)


if __name__ == "__main__":
    unittest.main()
