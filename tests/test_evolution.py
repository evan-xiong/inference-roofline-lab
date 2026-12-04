"""Regression tests for explicit architecture-parameter what-if scenarios."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from evolution import apply_knob_updates, compare_scenario, parameter_scan  # noqa: E402
from model_catalog import DEEPSEEK, GLM, KIMI, precision_for_model  # noqa: E402


class EvolutionTests(unittest.TestCase):
    def test_topk_scenario_changes_attention_not_moe(self) -> None:
        spec = GLM
        precision = precision_for_model(spec, "native_w4")
        frame = compare_scenario(spec, precision, 8, 131072, {"index_topk": 4096}, 131072, "Attention")
        self.assertGreater(frame.iloc[1]["flops_g"], frame.iloc[0]["flops_g"])
        self.assertGreater(frame.iloc[1]["cache_read_gb"], frame.iloc[0]["cache_read_gb"])
        self.assertGreater(frame.iloc[1]["resident_gb"], 0)

    def test_moe_expert_count_changes_pool_not_token_compute(self) -> None:
        spec = KIMI
        precision = precision_for_model(spec, "native_w4")
        frame = compare_scenario(spec, precision, 1, 131072, {"expert_count": 1792, "experts_per_token": 16}, 131072, "MoE")
        routed_pool = spec.num_moe_layers * spec.expert_count * spec.expert_params * precision.expert_weight / 1e9
        router_delta = spec.router_layers * (spec.hidden_size + 1) * spec.expert_count * precision.router / 1e9
        self.assertAlmostEqual(frame.iloc[1]["static_weight_gb"] - frame.iloc[0]["static_weight_gb"], routed_pool + router_delta, places=7)
        from workload import unique_experts
        self.assertAlmostEqual(unique_experts(spec, 1), 16.0)
        self.assertAlmostEqual(unique_experts(spec.with_updates(expert_count=1792), 1), 16.0)
        from workload import workload_frame
        for expert_count in (896, 1792):
            changed = spec.with_updates(expert_count=expert_count)
            routed = workload_frame(changed, precision, 1, 131072)
            routed = routed[routed["stage"] == "MoE 路由专家"]
            self.assertAlmostEqual(routed["flops_g"].iloc[0], 97.240743936, places=7)

    def test_precision_and_context_are_independent_knobs(self) -> None:
        frame = compare_scenario(DEEPSEEK, precision_for_model(DEEPSEEK, "native_w4"), 16, 131072, {"kv": 2.0}, 1048576, "Attention")
        self.assertEqual(frame.iloc[1]["context"], 1048576)
        self.assertGreater(frame.iloc[1]["resident_gb"], frame.iloc[0]["resident_gb"] * 8)

    def test_parameter_scan_has_direction_and_units(self) -> None:
        scan = parameter_scan(GLM, precision_for_model(GLM, "native_w4"), 16, 131072, "index_topk", [512, 2048, 4096], "Attention")
        self.assertEqual(list(scan["value"]), [512, 2048, 4096])
        self.assertTrue(scan["cache_read_gb"].is_monotonic_increasing)
        self.assertTrue((scan["context"] == 131072).all())

    def test_route_specific_scan_options_and_values(self) -> None:
        from evolution_ui import attention_scan_options, moe_scan_options, scan_values
        glm_attention = attention_scan_options(GLM)
        self.assertIn("index_topk", glm_attention)
        self.assertNotIn("kda_layers", glm_attention)
        self.assertNotIn("csa_ratio", glm_attention)
        kimi_attention = attention_scan_options(KIMI)
        self.assertIn("kda_layers", kimi_attention)
        self.assertIn("kda_head_dim", kimi_attention)
        self.assertNotIn("csa_ratio", kimi_attention)
        deepseek_attention = attention_scan_options(DEEPSEEK)
        self.assertIn("csa_ratio", deepseek_attention)
        self.assertIn("csa_layers", deepseek_attention)
        self.assertNotIn("indexer_layers", deepseek_attention)
        self.assertIn("sliding_window", deepseek_attention)
        self.assertNotIn("kda_layers", deepseek_attention)
        self.assertIn("expert_weight", moe_scan_options(KIMI))
        self.assertEqual(scan_values(GLM, precision_for_model(GLM, "native_w4"), "context")[-1], 2097152)

    def test_new_scan_parameters_change_expected_group(self) -> None:
        for knob, values in (("context", [32768, 131072]), ("kda_head_dim", [64, 128]), ("recurrent_state", [1.0, 2.0])):
            scan = parameter_scan(KIMI, precision_for_model(KIMI, "native_w4"), 4, 131072, knob, values, "Attention")
            self.assertGreater(scan.iloc[1]["resident_gb"], scan.iloc[0]["resident_gb"])
        scan = parameter_scan(KIMI, precision_for_model(KIMI, "native_w4"), 16, 131072, "expert_weight", [0.5, 1.0], "MoE")
        self.assertGreater(scan.iloc[1]["traffic_gb"], scan.iloc[0]["traffic_gb"])
        self.assertGreater(scan.iloc[0]["ai"], scan.iloc[1]["ai"])

    def test_invalid_expert_topk_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_knob_updates(GLM, precision_for_model(GLM, "native_w4"), {"expert_count": 4, "experts_per_token": 8})


if __name__ == "__main__":
    unittest.main()
