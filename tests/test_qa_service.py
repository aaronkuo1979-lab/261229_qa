from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from qa_service import SearchError, _build_knowledge_base, _read_cloud, encode_question, load_knowledge_base, rank_answers
from supabase_inspector import ConnectionSettings


def unit_vector(index=0):
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1
    return vector


def record(index, vector):
    return {"id": index, "question": f"問題 {index}", "answer": f"回答 {index}", "embedding": vector.tolist()}


class SearchTests(unittest.TestCase):
    def test_ranks_and_filters_by_cosine_similarity(self):
        base = _build_knowledge_base([record(1, unit_vector()), record(2, unit_vector(1))], "test")
        results = rank_answers(unit_vector(), base)
        self.assertEqual([row["id"] for row in results], [1])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertEqual(rank_answers(-unit_vector(), base), [])

    def test_rejects_invalid_dimensions_nonfinite_and_zero_vectors(self):
        for vector in [np.zeros(384), np.zeros(512), np.full(512, float("nan"))]:
            with self.subTest(size=len(vector)), self.assertRaises(SearchError):
                _build_knowledge_base([record(1, vector)], "test")

    def test_encodes_input_as_512_normalized_dimensions(self):
        model = Mock()
        model.tokenizer.return_value = {"input_ids": [1, 2, 3]}
        model.max_seq_length = 512
        model.encode.return_value = np.array([unit_vector() * 2])
        actual = encode_question("  請問裝修流程？  ", model)
        self.assertEqual(actual.shape, (512,))
        self.assertEqual(actual.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(actual)), 1.0)
        self.assertEqual(model.encode.call_args.args[0], ["請問裝修流程？"])
        self.assertTrue(model.encode.call_args.kwargs["normalize_embeddings"])

    def test_empty_and_long_questions_do_not_call_model(self):
        model = Mock()
        for question in ["  ", "問" * 301]:
            with self.subTest(length=len(question)), self.assertRaises(SearchError):
                encode_question(question, model)
        model.encode.assert_not_called()

    @patch("qa_service._get_json")
    def test_pagination_does_not_skip_rows_with_smaller_server_limit(self, get):
        get.side_effect = [([{"id": 1}, {"id": 2}], {"Content-Range": "0-1/3"}), ([{"id": 3}], {"Content-Range": "2-2/3"})]
        rows = _read_cloud(ConnectionSettings("https://example.supabase.co", "TEST_ONLY"))
        self.assertEqual([row["id"] for row in rows], [1, 2, 3])
        self.assertEqual(get.call_args_list[1].kwargs["params"]["offset"], 2)

    @patch("qa_service._read_local")
    @patch("qa_service._read_cloud", side_effect=SearchError("Forbidden"))
    def test_auto_fallback_is_explicitly_labeled(self, cloud, local):
        local.return_value = [record(1, unit_vector())]
        base = load_knowledge_base(Path("."), ConnectionSettings("https://example.supabase.co", "TEST_ONLY"))
        self.assertEqual(base.source, "本機展示資料")
        self.assertIn("本機展示", base.notice)

    @patch("qa_service._read_local")
    @patch("qa_service._read_cloud", side_effect=SearchError("Forbidden"))
    def test_strict_cloud_mode_never_substitutes_local_data(self, cloud, local):
        with self.assertRaises(SearchError):
            load_knowledge_base(Path("."), ConnectionSettings("https://example.supabase.co", "TEST_ONLY"), "supabase")
        local.assert_not_called()

    def test_existing_csv_has_300_valid_vectors_and_exact_question_matches(self):
        base = load_knowledge_base(Path(__file__).resolve().parents[1], None, "local")
        self.assertEqual(base.vectors.shape, (300, 512))
        self.assertEqual(len(base.records), 300)
        match = rank_answers(base.vectors[0], base)[0]
        self.assertEqual(match["id"], base.records[0]["id"])
        self.assertGreater(match["score"], 0.9999)


if __name__ == "__main__":
    unittest.main()
