"""Explicit what-if scenarios for architecture and expert-organization evolution."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from analysis import summarize
from model_catalog import ModelSpec, Precision
from workload import total_static_weight_gb, workload_frame


ATTENTION_KNOBS = {
    "index_topk": "稀疏注意力 TopK",
    "indexer_layers": "独立索引层数",
    "csa_ratio": "CSA 历史压缩比",
    "hca_ratio": "HCA 历史压缩比",
    "sliding_window": "局部滑动窗口",
    "kv": "KV 存储字节",
    "indexer": "Indexer 存储字节",
    "recurrent_state": "线性状态存储字节",
}
MOE_KNOBS = {
    "expert_count": "专家池规模",
    "experts_per_token": "每 token TopK",
    "shared_experts": "共享专家数",
    "expert_intermediate": "专家中间维",
    "expert_hidden": "专家输入/潜空间维度",
    "expert_weight": "路由专家权重存储字节",
}


def apply_knob_updates(
    spec: ModelSpec,
    precision: Precision,
    updates: dict[str, float | int],
) -> tuple[ModelSpec, Precision]:
    """Apply geometry and storage knobs without mutating the base model."""
    spec_fields = set(ModelSpec.__dataclass_fields__)
    precision_fields = set(Precision.__dataclass_fields__)
    spec_updates: dict[str, Any] = {}
    precision_updates: dict[str, Any] = {}
    for key, value in updates.items():
        if key in precision_fields:
            precision_updates[key] = value
        elif key in spec_fields:
            spec_updates[key] = value
        else:
            raise ValueError(f"Unsupported scenario knob: {key}")
    new_spec = replace(spec, **spec_updates)
    new_precision = replace(precision, **precision_updates)
    if new_spec.num_moe_layers + new_spec.num_dense_layers != new_spec.num_layers:
        raise ValueError("MoE and dense layers must sum to num_layers")
    if new_spec.expert_count < new_spec.experts_per_token:
        raise ValueError("expert_count must be >= experts_per_token")
    if new_spec.index_topk < 0 or new_spec.indexer_layers < 0:
        raise ValueError("TopK and indexer_layers must be nonnegative")
    if new_spec.indexer_layers > new_spec.num_layers:
        raise ValueError("indexer_layers cannot exceed num_layers")
    return new_spec, new_precision


def scenario_summary(
    spec: ModelSpec,
    precision: Precision,
    batch_size: int,
    context: int,
    group: str | None = None,
) -> dict[str, float]:
    frame = workload_frame(spec, precision, batch_size, context)
    if group is not None:
        frame = frame[frame["group"] == group]
    return {
        **summarize(frame),
        "static_weight_gb": total_static_weight_gb(spec, precision),
    }


def compare_scenario(
    base_spec: ModelSpec,
    base_precision: Precision,
    batch_size: int,
    base_context: int,
    updates: dict[str, float | int],
    scenario_context: int | None = None,
    group: str | None = None,
) -> pd.DataFrame:
    scenario_spec, scenario_precision = apply_knob_updates(base_spec, base_precision, updates)
    context = scenario_context or base_context
    rows = []
    for label, spec, precision, ctx in (
        ("当前基准", base_spec, base_precision, base_context),
        ("自定义情景", scenario_spec, scenario_precision, context),
    ):
        rows.append({"scenario": label, "batch_size": batch_size, "context": ctx, **scenario_summary(spec, precision, batch_size, ctx, group)})
    baseline = rows[0]
    for row in rows:
        for metric in ("flops_g", "traffic_gb", "weight_gb", "cache_read_gb", "resident_gb", "ai", "static_weight_gb"):
            row[f"{metric}_delta_pct"] = 100.0 * (row[metric] / baseline[metric] - 1.0) if baseline[metric] else float("nan")
    return pd.DataFrame(rows)


def parameter_scan(
    spec: ModelSpec,
    precision: Precision,
    batch_size: int,
    context: int,
    knob: str,
    values: list[float | int],
    group: str | None = None,
) -> pd.DataFrame:
    rows = []
    for value in values:
        if knob == "context":
            scenario_spec, scenario_precision = spec, precision
        else:
            scenario_spec, scenario_precision = apply_knob_updates(spec, precision, {knob: value})
        scenario_context = int(value) if knob == "context" else context
        rows.append({"knob": knob, "value": value, "context": scenario_context, "model_key": spec.key, "model": spec.display_name, **scenario_summary(scenario_spec, scenario_precision, batch_size, scenario_context, group)})
    return pd.DataFrame(rows)


def attention_drivers(spec: ModelSpec) -> list[str]:
    drivers = ["上下文长度", "稀疏TopK/索引覆盖", "KV与状态精度"]
    if spec.indexer_layers:
        drivers.append("独立索引层数与共享索引")
    if spec.family == "deepseek":
        drivers.extend(["CSA/HCA压缩比", "SWA局部窗口"])
    if spec.kda_layers:
        drivers.append("KDA固定状态与片上驻留")
    return drivers


def moe_drivers(spec: ModelSpec) -> list[str]:
    drivers = ["专家池规模", "每token TopK", "专家中间维", "专家权重精度", "路由去重/热点"]
    if spec.shared_experts:
        drivers.append("共享专家数")
    if spec.latent_moe:
        drivers.append("LatentMoE潜空间维度")
    return drivers
