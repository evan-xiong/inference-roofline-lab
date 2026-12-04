"""Validate declarative custom-model configuration and generic GQA workload."""

from __future__ import annotations

import shutil
import sys
import uuid
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from analysis import compare_models  # noqa: E402
from model_catalog import MODELS, NATIVE_PRECISION_OVERRIDES, PRECISIONS, Precision  # noqa: E402
from model_config import discover_custom_models, load_model_file  # noqa: E402
from workload import workload_frame  # noqa: E402


class ModelConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = PROJECT_DIR / "build" / "test-configs" / uuid.uuid4().hex
        self.temp_dir.mkdir(parents=True)
        shutil.copy(PROJECT_DIR / "examples" / "config-to-yaml-example.yaml", self.temp_dir / "synthetic.yaml")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_example_yaml_loads_and_generates_gqa_workload(self) -> None:
        spec, precision = load_model_file(self.temp_dir / "synthetic.yaml")
        self.assertEqual(spec.attention_kind, "gqa")
        self.assertEqual(spec.kv_heads, 8)
        frame = workload_frame(spec, precision or PRECISIONS["w8kv8"], 1, 131072)
        attention = frame[frame["stage"] == "GQA 全长核心注意力"].iloc[0]
        expected_cache = 4 * 131072 * 2 * 8 * 128 / 1e9
        self.assertAlmostEqual(attention["resident_gb"], expected_cache)
        self.assertAlmostEqual(attention["cache_read_gb"], expected_cache)
        self.assertAlmostEqual(attention["flops_g"], 4 * 4 * 32 * 128 * 131072 / 1e9)
        self.assertAlmostEqual(attention["ai"], 8.0)
        self.assertGreater(frame["weight_gb"].sum(), 0)

    def test_discovery_reports_valid_models_and_errors(self) -> None:
        (self.temp_dir / "broken.yaml").write_text("model: {}\n", encoding="utf-8")
        models, precisions, errors = discover_custom_models(self.temp_dir)
        self.assertIn("synthetic_gqa", models)
        self.assertIn("synthetic_gqa", precisions)
        self.assertEqual(len(errors), 1)
        self.assertIn("broken.yaml", errors[0])

    def test_invalid_layer_partition_is_rejected(self) -> None:
        text = (self.temp_dir / "synthetic.yaml").read_text(encoding="utf-8")
        (self.temp_dir / "synthetic.yaml").write_text(text.replace("num_moe_layers: 3", "num_moe_layers: 2"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "num_moe_layers.*num_dense_layers"):
            load_model_file(self.temp_dir / "synthetic.yaml")

    def test_synthetic_example_loads_in_streamlit(self) -> None:
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        spec, precision = load_model_file(self.temp_dir / "synthetic.yaml")
        with patch("model_config.DEFAULT_CUSTOM_DIR", self.temp_dir), \
             patch("model_catalog.NATIVE_PRECISION_OVERRIDES", {spec.key: precision}):
            app = AppTest.from_file(str(PROJECT_DIR / "src" / "app.py"))
            app.run(timeout=60)
            self.assertFalse(app.exception)
            self.assertIn("Synthetic GQA Example", app.sidebar.multiselect[0].options)
            self.assertIn("Synthetic GQA Example", [model.display_name for model in __import__("model_catalog").MODELS.values()])

    def test_synthetic_config_is_not_in_production_model_directory(self) -> None:
        self.assertFalse((PROJECT_DIR / "configs" / "models" / "synthetic_gqa.yaml").exists())


if __name__ == "__main__":
    unittest.main()
