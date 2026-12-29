from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from qa_service import load_knowledge_base


PROJECT = Path(__file__).resolve().parents[1]


class MainPageTests(unittest.TestCase):
    def test_examples_submit_chat_history_and_clear(self):
        base = load_knowledge_base(PROJECT, None, "local")
        model = Mock()
        model.tokenizer.return_value = {"input_ids": [1, 2, 3]}
        model.max_seq_length = 512
        model.encode.return_value = np.array([base.vectors[0]])
        with patch("qa_service.load_embedding_model", return_value=model), patch("qa_service.load_knowledge_base", return_value=base):
            app = AppTest.from_file(str(PROJECT / "main.py"), default_timeout=30).run()
            self.assertFalse(list(app.exception))
            self.assertEqual(len(app.session_state["messages"]), 1)
            app.button(key="example_0").click().run()
            self.assertEqual(app.text_area[0].value, "裝修需要申請許可證嗎？")
            next(button for button in app.button if button.label == "送出查詢").click().run()
            self.assertFalse(list(app.exception))
            messages = app.session_state["messages"]
            self.assertEqual(len(messages), 3)
            self.assertEqual(messages[1]["role"], "user")
            self.assertEqual(messages[2]["matches"][0]["id"], base.records[0]["id"])
            self.assertEqual(messages[2]["source"], "本機展示資料")
            next(button for button in app.button if button.label == "清除對話").click().run()
            self.assertFalse(list(app.exception))
            self.assertEqual(len(app.session_state["messages"]), 1)

    def test_blank_input_does_not_start_search(self):
        with patch("qa_service.load_embedding_model") as load_model:
            app = AppTest.from_file(str(PROJECT / "main.py"), default_timeout=30).run()
            next(button for button in app.button if button.label == "送出查詢").click().run()
            self.assertFalse(list(app.exception))
            self.assertEqual(len(app.warning), 1)
            self.assertEqual(len(app.session_state["messages"]), 1)
            load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
