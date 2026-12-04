"""Regression tests for model geometry, workload scaling and workbook anchors."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from analysis import compare_models, exchange_metrics, scan_moe, scan_workload, summarize, summarize_groups  # noqa: E402
from model_catalog import DEEPSEEK, GLM, KIMI, KIMI_DENSE, PRECISIONS, precision_for_model  # noqa: E402
from workload import calculate_workload, optional_index_temporary_gb, total_static_weight_gb, unique_experts, workload_frame  # noqa: E402


class WorkloadTests(unittest.TestCase):
    def test_glm_workbook_stage_anchors_at_one_million(self) -> None:
        frame = workload_frame(GLM, precision_for_model(GLM, "native_w4"), 1, 1_000_000)
        groups = frame.groupby("group").sum(numeric_only=True)
        self.assertAlmostEqual(groups.loc["Attention", "flops_g"], 221.75926272, places=7)
        self.assertAlmostEqual(groups.loc["Attention", "weight_gb"], 6.956875776, places=8)
        self.assertAlmostEqual(groups.loc["Dense / LM", "flops_g"], 3.262119936, places=7)
        self.assertAlmostEqual(groups.loc["Attention", "resident_gb"], 47.7, places=7)
        self.assertAlmostEqual(total_static_weight_gb(GLM, precision_for_model(GLM, "native_w4")), 398.139612672, places=7)

    def test_deepseek_resident_cache_at_one_million(self) -> None:
        frame = workload_frame(DEEPSEEK, precision_for_model(DEEPSEEK, "native_w4"), 1, 1_000_000)
        resident = frame.groupby("stage")["resident_gb"].sum()
        self.assertAlmostEqual(resident["CSA 压缩索引扫描"], 0.48, places=8)
        self.assertAlmostEqual(resident["CSA 稀疏核心注意力"], 3.84147456, places=7)
        self.assertAlmostEqual(resident["HCA 压缩历史核心注意力"], 0.126015744, places=8)

    def test_kimi_dense_to_sparse_reduces_long_context_traffic(self) -> None:
        dense = workload_frame(KIMI_DENSE, precision_for_model(KIMI_DENSE, "native_w4"), 1, 1_000_000)
        sparse = workload_frame(KIMI, precision_for_model(KIMI, "native_w4"), 1, 1_000_000)
        self.assertAlmostEqual(dense["resident_gb"].sum(), 13.940158464, places=8)
        self.assertAlmostEqual(sparse["resident_gb"].sum(), 17.108158464, places=8)
        self.assertLess(sparse["traffic_gb"].sum(), dense["traffic_gb"].sum() * 0.9)
        self.assertAlmostEqual(sparse[sparse["stage"] == "KDA 循环状态 + 短卷积更新"]["resident_gb"].iloc[0], 0.116158464, places=9)

    def test_native_precision_preserves_deepseek_mixed_formats(self) -> None:
        precision = precision_for_model(DEEPSEEK, "native_w4")
        self.assertEqual(precision.matrix_weight, 1.0)
        self.assertEqual(precision.expert_weight, 0.5)
        self.assertEqual(precision.indexer, 0.5)
        self.assertEqual(total_static_weight_gb(DEEPSEEK, precision), 800.920102368)
        attention = workload_frame(DEEPSEEK, precision, 1, 1_000_000).groupby("group").sum(numeric_only=True)
        self.assertAlmostEqual(attention.loc["Attention", "flops_g"], 234.54722144, places=7)
        self.assertAlmostEqual(attention.loc["Attention", "weight_gb"], 18.845019616 + 0.0915, places=8)

    def test_gemm_active_parameters_match_workbook_ledgers(self) -> None:
        _, totals = compare_models(batch_size=1, context=131072)
        active = totals.set_index("model_key")["gemm_active_params_b"]
        self.assertAlmostEqual(active["glm"], 40.29777792, places=7)
        self.assertAlmostEqual(active["kimi"], 104.363734784, places=7)
        self.assertAlmostEqual(active["deepseek"], 48.097799648, places=7)
        self.assertAlmostEqual(active["deepseek"] + 0.00101376, 48.098813408, places=7)

    def test_batch_scales_flops_but_not_dense_weight_reads(self) -> None:
        one = workload_frame(GLM, precision_for_model(GLM, "native_w4"), 1, 131072)
        eight = workload_frame(GLM, precision_for_model(GLM, "native_w4"), 8, 131072)
        stage = "MLA Q/KV/O 投影"
        self.assertAlmostEqual(eight.loc[eight["stage"] == stage, "flops_g"].iloc[0] / one.loc[one["stage"] == stage, "flops_g"].iloc[0], 8.0)
        self.assertAlmostEqual(eight.loc[eight["stage"] == stage, "weight_gb"].iloc[0], one.loc[one["stage"] == stage, "weight_gb"].iloc[0])
        self.assertAlmostEqual(unique_experts(GLM, 1), 8.0)
        self.assertGreater(unique_experts(GLM, 8), 8.0)
        moe = workload_frame(GLM, precision_for_model(GLM, "native_w4"), 8, 131072)
        routed = moe[moe["stage"] == "MoE 路由专家"].iloc[0]
        self.assertAlmostEqual(routed["flops_g"], 8 * 2 * 75 * 8 * 37748736 / 1e9)

    def test_cache_read_write_and_residency_are_separate(self) -> None:
        frame = workload_frame(KIMI, precision_for_model(KIMI, "native_w4"), 4, 131072)
        kda = frame[frame["stage"] == "KDA 循环状态 + 短卷积更新"].iloc[0]
        self.assertAlmostEqual(kda["resident_gb"] * 2, kda["cache_read_gb"])
        self.assertGreater(kda["resident_gb"], 0)
        sparse = frame[frame["stage"] == "DSA 稀疏核心注意力"].iloc[0]
        self.assertAlmostEqual(sparse["resident_gb"], 4 * 131072 * 24 * 576 / 1e9)
        self.assertGreater(sparse["cache_write_gb"], 0)

    def test_scan_and_exchange_units(self) -> None:
        scan = scan_workload(GLM, PRECISIONS["w8kv8"], [1, 8], [32768, 131072])
        self.assertEqual(len(scan), 3 * 2 * 2)
        self.assertIn("ai", scan.columns)
        exchange = exchange_metrics(KIMI, precision_for_model(KIMI, "native_w4"), 8, 131072)
        self.assertEqual(exchange.loc[exchange["metric"] == "MoE token-expert 对数", "value"].iloc[0], 8 * 16 * 92)
        self.assertFalse(exchange["scope"].str.contains("实测").any())
        moe = scan_moe(DEEPSEEK, precision_for_model(DEEPSEEK, "native_w4"), [1, 2, 4, 8], 131072)
        self.assertTrue(moe["active_experts"].is_monotonic_increasing)
        self.assertAlmostEqual(moe.iloc[-1]["token_expert_pairs"], 48)

    def test_ai_uses_read_bytes_not_total_traffic_or_resident_capacity(self) -> None:
        frame = workload_frame(KIMI, precision_for_model(KIMI, "native_w4"), 1, 131072)
        total = summarize(frame)
        read_gb = frame["weight_gb"].sum() + frame["cache_read_gb"].sum()
        self.assertAlmostEqual(total["ai"], frame["flops_g"].sum() / read_gb)
        self.assertAlmostEqual(total["traffic_gb"], read_gb + frame["cache_write_gb"].sum())
        groups = summarize_groups(frame)
        for _, group in groups.iterrows():
            group_read = group["weight_gb"] + group["cache_read_gb"]
            self.assertAlmostEqual(group["ai"], group["flops_g"] / group_read)
        self.assertAlmostEqual(groups["flops_g"].sum() / read_gb, total["ai"])
        self.assertGreater(frame["cache_write_gb"].sum(), 0)

    def test_comparison_and_optional_spill(self) -> None:
        frame, totals = compare_models(batch_size=1, context=131072)
        self.assertEqual(len(totals), 3)
        self.assertAlmostEqual(optional_index_temporary_gb(GLM, 1, 1_000_000), 0.168638976, places=9)
        self.assertAlmostEqual(optional_index_temporary_gb(DEEPSEEK, 1, 1_000_000), 0.06013824, places=9)
        self.assertEqual(optional_index_temporary_gb(KIMI_DENSE, 1, 1_000_000), 0)
        self.assertTrue((frame["traffic_gb"] >= frame["weight_gb"]).all())


if __name__ == "__main__":
    unittest.main()
