"""Regression tests for compact operator-group aggregation and model selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from analysis import compare_models  # noqa: E402
from model_catalog import DEEPSEEK, MODELS, PRIMARY_MODELS  # noqa: E402
from stage_groups import COARSE_STAGE_ORDER, coarse_stage_frame, coarse_stage_name  # noqa: E402


class StageGroupTests(unittest.TestCase):
    def test_k3_is_a_selectable_model_and_display_names_are_clean(self) -> None:
        self.assertIn("kimi_dense", PRIMARY_MODELS)
        self.assertEqual(MODELS["kimi_dense"].display_name, "Kimi-K3")
        self.assertEqual(DEEPSEEK.display_name, "DeepSeek-V4-Pro")
        self.assertNotIn("代理", DEEPSEEK.display_name)

    def test_coarse_aggregation_preserves_totals(self) -> None:
        frame, _ = compare_models(["glm", "kimi", "deepseek", "kimi_dense"], "native_w4", 8, 131072)
        for model in PRIMARY_MODELS:
            detail = frame[frame["model_key"] == model]
            coarse = coarse_stage_frame(detail)
            for column in ("flops_g", "weight_gb", "cache_read_gb", "cache_write_gb", "traffic_gb", "resident_gb", "gemm_params_b", "context_flops_g"):
                self.assertAlmostEqual(coarse[column].sum(), detail[column].sum(), places=8)
            for _, row in coarse.iterrows():
                read_gb = row["weight_gb"] + row["cache_read_gb"]
                if read_gb:
                    self.assertAlmostEqual(row["ai"], row["flops_g"] / read_gb)
                else:
                    self.assertTrue(row["ai"] != row["ai"])
            self.assertTrue(set(coarse["coarse_stage"]).issubset(set(COARSE_STAGE_ORDER)))

    def test_fused_operator_group_names(self) -> None:
        self.assertEqual(coarse_stage_name("MLA Q/KV/O 投影"), "Attention 投影与输出")
        self.assertEqual(coarse_stage_name("CSA 压缩索引扫描"), "稀疏索引与状态")
        self.assertEqual(coarse_stage_name("MoE 路由专家"), "MoE 路由专家")
        self.assertEqual(coarse_stage_name("稠密 MLA 全长核心注意力"), "Attention 核心计算")


if __name__ == "__main__":
    unittest.main()
