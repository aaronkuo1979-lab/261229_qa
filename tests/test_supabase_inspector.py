import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests

from supabase_inspector import ConnectionSettings, inspect_table, load_settings


SETTINGS = ConnectionSettings("https://example.supabase.co", "sb_secret_TEST_ONLY")
SCHEMA = {
    "definitions": {
        "qa_512": {
            "required": ["id", "question", "answer", "embedding"],
            "properties": {
                "id": {"format": "bigint", "description": "Primary key. <pk/>"},
                "question": {"type": "string", "format": "text"},
                "answer": {"type": "string", "format": "text"},
                "embedding": {"format": "vector"},
            },
        }
    }
}


def response(payload, *, status=200, headers=None):
    result = Mock()
    result.status_code = status
    result.json.return_value = payload
    result.headers = headers or {}
    return result


class InspectorTests(unittest.TestCase):
    def test_env_file_is_loaded_without_exposing_key_in_repr(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            env_file = Path(directory) / ".env"
            env_file.write_text(
                'SUPABASE_URL="https://example.supabase.co/"\n'
                'SUPABASE_SECRET_KEY="sb_secret_TEST_ONLY"\n',
                encoding="utf-8-sig",
            )
            settings, error = load_settings(env_file)
        self.assertIsNone(error)
        self.assertEqual(settings.url, SETTINGS.url)
        self.assertEqual(settings.key, SETTINGS.key)
        self.assertNotIn(SETTINGS.key, repr(settings))

    def test_missing_configuration(self):
        with patch.dict("os.environ", {}, clear=True):
            settings, error = load_settings(Path("__nonexistent_env_file__"))
        self.assertIsNone(settings)
        self.assertIn("SUPABASE_URL", error)

    def test_rejects_rest_path_and_embedded_credentials(self):
        for url in ["https://example.supabase.co/rest/v1", "https://user:password@example.com"]:
            with self.subTest(url=url), patch.dict(
                "os.environ", {"SUPABASE_URL": url, "SUPABASE_SECRET_KEY": SETTINGS.key}, clear=True
            ):
                settings, error = load_settings(Path("__nonexistent_env_file__"))
            self.assertIsNone(settings)
            self.assertIsNotNone(error)

    @patch("supabase_inspector.requests.get")
    def test_real_metadata_count_and_vector_sample(self, get):
        get.side_effect = [
            response(SCHEMA),
            response(
                [{"id": 1, "question": "問題", "answer": "回答", "embedding": json.dumps([0.0] * 512)}],
                headers={"Content-Range": "0-0/300"},
            ),
        ]
        result = inspect_table(SETTINGS)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.total_rows, 300)
        self.assertEqual(result.dimensions, [512])
        self.assertEqual(result.columns[3]["API 型別"], "vector")
        self.assertEqual(result.columns[0]["主鍵"], "是")
        self.assertNotIn("embedding", result.preview[0])
        for call in get.call_args_list:
            self.assertEqual(call.kwargs["headers"]["apikey"], SETTINGS.key)
            self.assertNotIn("Authorization", call.kwargs["headers"])
            self.assertFalse(call.kwargs["allow_redirects"])
        self.assertEqual(get.call_args_list[1].kwargs["params"]["limit"], 5)

    @patch("supabase_inspector.requests.get")
    def test_schema_failure_does_not_block_visible_data_count(self, get):
        get.side_effect = [response({}, status=404), response([], headers={"Content-Range": "*/0"})]
        result = inspect_table(SETTINGS)
        self.assertFalse(result.schema_available)
        self.assertTrue(result.data_available)
        self.assertEqual(result.total_rows, 0)
        self.assertEqual(len(result.errors), 1)

    @patch("supabase_inspector.requests.get")
    def test_errors_never_display_key_or_server_response(self, get):
        get.side_effect = [
            requests.ConnectionError(f"Sensitive request: {SETTINGS.key}"),
            response({"message": SETTINGS.key}, status=403),
        ]
        result = inspect_table(SETTINGS)
        self.assertEqual(len(result.errors), 2)
        self.assertNotIn(SETTINGS.key, str(result.errors))

    @patch("supabase_inspector.requests.get")
    def test_does_not_invent_total_or_sample_dimensions(self, get):
        get.side_effect = [
            response(SCHEMA),
            response([{"id": 1, "embedding": "[NaN]"}], headers={"Content-Range": "0-0/*"}),
        ]
        result = inspect_table(SETTINGS)
        self.assertIsNone(result.total_rows)
        self.assertEqual(result.dimensions, [])
        self.assertIsNone(result.preview[0]["樣本向量維度"])


if __name__ == "__main__":
    unittest.main()
