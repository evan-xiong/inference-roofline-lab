"""Render the Streamlit page without a browser or external service."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parents[1]
TEMP_DIR = PROJECT_DIR / "build" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TEMP"] = str(TEMP_DIR)


class AppTests(unittest.TestCase):
    def test_workload_dashboard_renders_without_errors(self) -> None:
        app = AppTest.from_file(str(PROJECT_DIR / "src" / "app.py"))
        app.run(timeout=60)
        self.assertFalse(app.exception)
        self.assertIn("模型负载画像", app.title[0].value)
        self.assertEqual(len(app.tabs), 7)
        self.assertGreaterEqual(len(app.metric), 16)
        self.assertNotIn("Synthetic GQA Example", app.sidebar.multiselect[0].options)
        from app import default_model_keys, heatmap_model_default

        expected = ["glm", "kimi", "deepseek"]
        self.assertEqual(heatmap_model_default(["glm", "kimi", "deepseek", "kimi_dense"]), expected)
        self.assertEqual(default_model_keys(["glm", "kimi", "deepseek", "kimi_dense"]), expected)
        self.assertNotIn("Kimi-K3", app.sidebar.multiselect[0].value)
        self.assertGreaterEqual(len(app.dataframe), 2)
        model_selector = app.sidebar.multiselect[0]
        self.assertIn("Kimi-K3", model_selector.options)
        self.assertNotIn("DeepSeek-V4-Pro（代理）", model_selector.options)

    def test_batch_slider_recalculates_dashboard(self) -> None:
        app = AppTest.from_file(str(PROJECT_DIR / "src" / "app.py"))
        app.run(timeout=60)
        initial = app.metric[0].value
        app.sidebar.select_slider[0].set_value(8)
        app.run(timeout=60)
        self.assertFalse(app.exception)
        self.assertNotEqual(app.metric[0].value, initial)


if __name__ == "__main__":
    unittest.main()
