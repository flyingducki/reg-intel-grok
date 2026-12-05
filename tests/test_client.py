"""Unit tests for the xAI client, with the network mocked out."""

import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reg_intel_grok.client import XaiClient, XaiError, extract_json  # noqa: E402


class ExtractJsonTests(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_object(self):
        self.assertEqual(extract_json('```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})

    def test_prose_before_object(self):
        self.assertEqual(extract_json('Here you go:\n{"a": "b"}'), {"a": "b"})

    def test_nested_braces_inside_strings(self):
        payload = extract_json('{"a": "}{", "b": {"c": 2}}')
        self.assertEqual(payload["a"], "}{")

    def test_empty_response_raises(self):
        with self.assertRaises(ValueError):
            extract_json("   ")

    def test_unterminated_object_raises(self):
        with self.assertRaises(ValueError):
            extract_json('{"a": 1')


class FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(status: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.x.ai", status, "error", {}, io.BytesIO(body.encode("utf-8")))


class ClientTests(unittest.TestCase):
    def test_no_key_means_unavailable(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            client = XaiClient()
        self.assertFalse(client.available)
        with self.assertRaises(XaiError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_key_from_environment(self):
        with mock.patch.dict(os.environ, {"XAI_API_KEY": "test-key"}, clear=True):
            client = XaiClient()
        self.assertTrue(client.available)
        self.assertEqual(client.model, "grok-3-mini")

    def test_successful_chat_reads_content_and_usage(self):
        body = json.dumps(
            {
                "model": "grok-3-mini",
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
        )
        with mock.patch("reg_intel_grok.client.urllib.request.urlopen", return_value=FakeResponse(body)) as patched:
            client = XaiClient(api_key="test-key")
            result = client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(result.content, "hello")
        self.assertEqual(result.usage["total_tokens"], 10)
        self.assertEqual(result.finish_reason, "stop")

        request = patched.call_args[0][0]
        sent = json.loads(request.data)
        self.assertEqual(sent["model"], "grok-3-mini")
        self.assertEqual(sent["messages"][0]["content"], "hi")
        self.assertEqual(request.full_url, "https://api.x.ai/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")

    def test_json_mode_sets_response_format(self):
        body = json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {}})
        with mock.patch("reg_intel_grok.client.urllib.request.urlopen", return_value=FakeResponse(body)) as patched:
            client = XaiClient(api_key="test-key")
            payload, _usage = client.chat_json([{"role": "user", "content": "json please"}])

        self.assertEqual(payload, {"ok": True})
        sent = json.loads(patched.call_args[0][0].data)
        self.assertEqual(sent["response_format"], {"type": "json_object"})

    def test_client_error_is_not_retried(self):
        error = _http_error(401, '{"error": {"message": "invalid api key"}}')
        with mock.patch("reg_intel_grok.client.urllib.request.urlopen", side_effect=error) as patched:
            client = XaiClient(api_key="bad", max_retries=2)
            with self.assertRaises(XaiError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(ctx.exception.status, 401)
        self.assertIn("invalid api key", str(ctx.exception))
        self.assertEqual(patched.call_count, 1)

    def test_server_error_is_retried_then_succeeds(self):
        good = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {}})
        side_effect = [_http_error(503, "{}"), FakeResponse(good)]
        with mock.patch("reg_intel_grok.client.urllib.request.urlopen", side_effect=side_effect) as patched:
            with mock.patch("reg_intel_grok.client.time.sleep"):
                client = XaiClient(api_key="test-key", max_retries=2)
                result = client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(result.content, "ok")
        self.assertEqual(patched.call_count, 2)

    def test_non_json_success_body_raises(self):
        with mock.patch("reg_intel_grok.client.urllib.request.urlopen", return_value=FakeResponse("<html>")):
            client = XaiClient(api_key="test-key")
            with self.assertRaises(XaiError):
                client.chat([{"role": "user", "content": "hi"}])

    def test_base_url_trailing_slash_is_normalised(self):
        client = XaiClient(api_key="test-key", base_url="https://example.test/v1/")
        self.assertEqual(client.base_url, "https://example.test/v1")


if __name__ == "__main__":
    unittest.main()
