"""Validate Plotly data views independently of browser rendering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from analysis import compare_models, scan_moe, scan_workload  # noqa: E402
from charts import COLORS, MODEL_LABELS, attention_stage_curves, context_axis_label, line_by_model, moe_activation_plot, multi_model_heatmaps, stage_breakdown, storage_breakdown_by_type  # noqa: E402
from model_catalog import MODELS, PRIMARY_MODELS, precision_for_model  # noqa: E402


class ChartTests(unittest.TestCase):
    def test_attention_overlay_has_one_trace_per_model_and_matching_bs(self) -> None:
        contexts = (32768, 131072, 1048576)
        frames = [
            scan_workload(MODELS[key], precision_for_model(MODELS[key], "native_w4"), [8], contexts)
            for key in PRIMARY_MODELS
        ]
        import pandas as pd

        scan = pd.concat(frames, ignore_index=True)
        figure = attention_stage_curves(scan, "flops_g", "test", "GFLOPs/step", "Attention", PRIMARY_MODELS)
        self.assertEqual(len(figure.data), len(PRIMARY_MODELS))
        for trace, model_key in zip(figure.data, PRIMARY_MODELS, strict=True):
            self.assertEqual(list(trace.x), list(contexts))
            self.assertTrue(all(int(bs) == 8 for bs, _ in trace.customdata))
            self.assertEqual(trace.name, MODELS[model_key].display_name)
        self.assertEqual(figure.layout.yaxis.title.text, "GFLOPs/step")
        self.assertEqual(figure.layout.yaxis.type, "linear")
        self.assertEqual(figure.layout.xaxis.type, "category")
        self.assertEqual(list(figure.layout.xaxis.ticktext), ["32K", "128K", "1M"])
        self.assertEqual(context_axis_label(65536), "64K")
        self.assertEqual(context_axis_label(1_048_576), "1M")

    def test_overlay_model_subset_and_log_axis(self) -> None:
        scan = scan_workload(MODELS["kimi_dense"], precision_for_model(MODELS["kimi_dense"], "native_w4"), [1], [32768, 131072])
        figure = attention_stage_curves(scan, "flops_g", "test", "GFLOPs/step", "Attention", ["kimi_dense"], log_y=True)
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(figure.layout.yaxis.type, "log")

    def test_overlay_changes_with_batch_size(self) -> None:
        contexts = (32768, 131072)
        one = scan_workload(MODELS["glm"], precision_for_model(MODELS["glm"], "native_w4"), [1], contexts)
        eight = scan_workload(MODELS["glm"], precision_for_model(MODELS["glm"], "native_w4"), [8], contexts)
        first = attention_stage_curves(one, "flops_g", "test", "GFLOPs/step", "Attention", ["glm"])
        second = attention_stage_curves(eight, "flops_g", "test", "GFLOPs/step", "Attention", ["glm"])
        self.assertNotEqual(list(first.data[0].y), list(second.data[0].y))
        self.assertTrue(all(int(bs) == 1 for bs, _ in first.data[0].customdata))
        self.assertTrue(all(int(bs) == 8 for bs, _ in second.data[0].customdata))

    def test_storage_breakdown_separates_weights_from_kv_state(self) -> None:
        frame, _ = compare_models(["kimi"], "native_w4", 8, 131072)
        figure = storage_breakdown_by_type(frame, "test", ["kimi"])
        self.assertEqual(len(figure.data), 4)
        attention_weight = frame[frame["group"] == "Attention"]["weight_gb"].sum()
        cache_read = frame[frame["group"] == "Attention"]["cache_read_gb"].sum()
        self.assertAlmostEqual(figure.data[0].y[0], attention_weight)
        self.assertAlmostEqual(figure.data[1].y[0], cache_read)
        self.assertGreater(cache_read, 0)
        self.assertNotEqual(attention_weight, cache_read)

    def test_stage_and_storage_colors_are_consistent(self) -> None:
        frame, _ = compare_models(["glm"], "native_w4", 1, 131072)
        for metric in ("traffic_gb", "flops_g", "weight_gb", "cache_read_gb"):
            figure = stage_breakdown(frame, metric, "test", "unit", ["glm"])
            colors = {trace.customdata[0]: trace.marker.color for trace in figure.data}
            self.assertEqual(colors["Attention" if metric != "traffic_gb" else "Attention（权重 + KV/状态）"], COLORS["Attention"])
            self.assertEqual(colors["MoE"], COLORS["MoE"])
            self.assertEqual(colors["Dense / LM"], COLORS["Dense / LM"])
        storage = storage_breakdown_by_type(frame, "test", ["glm"])
        for trace in storage.data:
            self.assertEqual(trace.marker.color, COLORS[trace.name])

    def test_chart_axes_show_model_names_not_internal_keys(self) -> None:
        frame, _ = compare_models(["glm", "kimi_dense"], "native_w4", 1, 131072)
        for figure in (
            stage_breakdown(frame, "traffic_gb", "test", "GB", ["glm", "kimi_dense"]),
            storage_breakdown_by_type(frame, "test", ["glm", "kimi_dense"]),
        ):
            self.assertEqual(list(figure.data[0].x), ["GLM-5.2 / 5.3", "Kimi-K3"])
            self.assertNotIn("kimi_dense", figure.data[0].x)

    def test_attention_batch_curve_uses_selected_context_and_metric(self) -> None:
        scan = scan_workload(MODELS["glm"], precision_for_model(MODELS["glm"], "native_w4"), [1, 2, 4, 8], [32768, 131072])
        scan = scan[(scan["context"] == 131072) & (scan["group"] == "Attention")]
        figure = line_by_model(scan, "batch_size", "flops_g", "test", "GFLOPs/step")
        self.assertEqual(list(figure.data[0].x), [1, 2, 4, 8])
        self.assertEqual(list(figure.layout.xaxis.ticktext), ["1", "2", "4", "8"])
        self.assertTrue(all(int(context) == 131072 for _, context in figure.data[0].customdata))
        self.assertEqual(list(figure.data[0].y), scan.sort_values("batch_size")["flops_g"].tolist())

    def test_moe_and_capacity_batch_axes_use_explicit_ticks(self) -> None:
        batch_sizes = [1, 2, 4, 8, 16]
        scan = scan_moe(MODELS["glm"], precision_for_model(MODELS["glm"], "native_w4"), batch_sizes, 131072)
        for figure in (
            moe_activation_plot(scan, "test"),
            line_by_model(scan, "batch_size", "expert_weight_gb", "test", "GB/step"),
        ):
            self.assertEqual(figure.layout.xaxis.type, "category")
            self.assertEqual(list(figure.layout.xaxis.ticktext), ["1", "2", "4", "8", "16"])
            self.assertEqual(figure.layout.xaxis.title.text, "Batch size")

    def test_moe_compute_and_ai_curves_use_routed_expert_values(self) -> None:
        scan = scan_moe(MODELS["glm"], precision_for_model(MODELS["glm"], "native_w4"), [1, 2, 4, 8], 131072)
        compute = line_by_model(scan, "batch_size", "expert_flops_g", "test", "GFLOPs/step")
        intensity = line_by_model(scan, "batch_size", "expert_ai", "test", "FLOPs/Byte")
        self.assertEqual(list(compute.data[0].x), [1, 2, 4, 8])
        self.assertEqual(list(compute.data[0].y), scan["expert_flops_g"].tolist())
        linear_compute = line_by_model(scan, "batch_size", "expert_flops_g", "test", "GFLOPs/step", numeric_x=True)
        self.assertEqual(linear_compute.layout.xaxis.type, "linear")
        self.assertEqual(list(linear_compute.layout.xaxis.tickvals), [1, 2, 4, 8])
        self.assertEqual(list(linear_compute.data[0].y), scan["expert_flops_g"].tolist())
        self.assertEqual(list(intensity.data[0].y), scan["expert_ai"].tolist())
        self.assertTrue(all(bs == 1 for bs, _ in compute.data[0].customdata[:1]))

    def test_multi_model_heatmaps_share_grid_and_optional_scale(self) -> None:
        import pandas as pd

        contexts = (32768, 131072)
        batches = (1, 8)
        scan = pd.concat([
            scan_workload(MODELS[key], precision_for_model(MODELS[key], "native_w4"), batches, contexts)
            for key in ("glm", "kimi_dense")
        ], ignore_index=True)
        scan = scan[scan["group"] == "Attention"]
        shared = multi_model_heatmaps(scan, "traffic_gb", "test", ["glm", "kimi_dense"], shared_color_scale=True)
        self.assertEqual(len(shared.data), 2)
        self.assertEqual(shared.data[0].zmin, shared.data[1].zmin)
        self.assertEqual(shared.data[0].zmax, shared.data[1].zmax)
        self.assertTrue(shared.data[0].showscale is False)
        self.assertTrue(shared.data[1].showscale is True)
        self.assertEqual(shared.data[0].xaxis, "x")
        self.assertEqual(shared.data[1].xaxis, "x2")
        self.assertEqual(shared.data[0].yaxis, "y")
        self.assertEqual(shared.data[1].yaxis, "y2")
        ai_figure = multi_model_heatmaps(scan, "ai", "test", ["glm", "kimi_dense"], shared_color_scale=False)
        self.assertEqual(ai_figure.data[0].colorbar.title.text, "AI (FLOPs/B)")
        expected = scan[scan["model_key"] == "glm"]["ai"].min()
        self.assertAlmostEqual(ai_figure.data[0].z.min(), expected)
        independent = multi_model_heatmaps(scan, "traffic_gb", "test", ["glm", "kimi_dense"], shared_color_scale=False)
        self.assertIsNone(independent.data[0].zmin)
        self.assertIsNone(independent.data[1].zmax)

    def test_heatmap_layout_is_two_columns_and_larger(self) -> None:
        import pandas as pd

        scan = pd.concat([
            scan_workload(MODELS[key], precision_for_model(MODELS[key], "native_w4"), [1, 8], [32768])
            for key in ("glm", "kimi", "deepseek", "kimi_dense")
        ], ignore_index=True)
        figure = multi_model_heatmaps(scan, "ai", "test", ["glm", "kimi", "deepseek", "kimi_dense"])
        self.assertEqual([trace.xaxis for trace in figure.data], ["x", "x2", "x3", "x4"])
        self.assertEqual([trace.yaxis for trace in figure.data], ["y", "y2", "y3", "y4"])
        self.assertGreaterEqual(figure.layout.height, 900)

    def test_ai_curve_and_heatmap_values_are_identical_per_model(self) -> None:
        contexts = (32768, 65536, 131072, 262144, 524288, 1048576)
        for model_key in ("glm", "kimi", "deepseek"):
            scan = scan_workload(MODELS[model_key], precision_for_model(MODELS[model_key], "native_w4"), [1], contexts)
            curve = attention_stage_curves(scan, "ai", "test", "FLOPs/B", "Attention", [model_key])
            heat = multi_model_heatmaps(scan[scan["group"] == "Attention"], "ai", "test", [model_key], shared_color_scale=False)
            self.assertEqual(list(curve.data[0].y), list(heat.data[0].z[0]))
            self.assertGreater(curve.data[0].y[-1], curve.data[0].y[0])

    def test_bs16_trends_are_stage_structure_driven(self) -> None:
        contexts = (32768, 131072, 1048576)
        trends = {}
        for key in ("glm", "kimi", "deepseek"):
            scan = scan_workload(MODELS[key], precision_for_model(MODELS[key], "native_w4"), [16], contexts)
            data = scan[scan["group"] == "Attention"]
            curve = attention_stage_curves(scan, "ai", "test", "AI", "Attention", [key])
            heat = multi_model_heatmaps(data, "ai", "test", [key], shared_color_scale=False)
            self.assertEqual(list(curve.data[0].y), list(heat.data[0].z[0]))
            trends[key] = list(curve.data[0].y)
        self.assertLess(trends["glm"][-1], trends["glm"][0])
        self.assertGreater(trends["kimi"][-1], trends["kimi"][0])
        self.assertGreater(trends["deepseek"][-1], trends["deepseek"][0])

    def test_attention_overlay_respects_metric(self) -> None:
        scan = scan_workload(MODELS["kimi_dense"], precision_for_model(MODELS["kimi_dense"], "native_w4"), [1], [32768, 131072])
        figure = attention_stage_curves(scan, "cache_read_gb", "test", "GB/step", "Attention", ["kimi_dense"])
        expected = scan[scan["group"] == "Attention"]["cache_read_gb"].tolist()
        self.assertEqual(list(figure.data[0].y), expected)


if __name__ == "__main__":
    unittest.main()
