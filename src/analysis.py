"""Scenario scanning and derived views for the Step 1 research application."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from model_catalog import MODELS, ModelSpec, Precision, precision_for_model
from workload import optional_index_temporary_gb, total_static_weight_gb, unique_experts, workload_frame


METRICS = {
    "flops_g": "计算量（GFLOPs/step）",
    "traffic_gb": "总访存量（GB/step）",
    "weight_gb": "权重读取（GB/step）",
    "cache_read_gb": "缓存/状态读取（GB/step）",
    "cache_write_gb": "缓存新增写入（GB/step）",
    "resident_gb": "历史缓存/状态驻留（GB）",
    "ai": "算术强度（FLOPs/Byte）",
    "active_experts": "每层独立路由专家数",
}


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    flops = float(frame["flops_g"].sum())
    traffic = float(frame["traffic_gb"].sum())
    read_gb = float(frame["weight_gb"].sum() + frame["cache_read_gb"].sum())
    return {
        "flops_g": flops,
        "traffic_gb": traffic,
        "weight_gb": float(frame["weight_gb"].sum()),
        "cache_read_gb": float(frame["cache_read_gb"].sum()),
        "cache_write_gb": float(frame["cache_write_gb"].sum()),
        "resident_gb": float(frame["resident_gb"].sum()),
        "ai": flops / read_gb if read_gb else float("nan"),
        "gemm_active_params_b": float(frame["gemm_params_b"].sum()),
        "context_flops_g": float(frame["context_flops_g"].sum()),
    }


def summarize_groups(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["model_key", "model", "group", "group_order"], as_index=False).agg(
        flops_g=("flops_g", "sum"),
        weight_gb=("weight_gb", "sum"),
        cache_read_gb=("cache_read_gb", "sum"),
        cache_write_gb=("cache_write_gb", "sum"),
        traffic_gb=("traffic_gb", "sum"),
        resident_gb=("resident_gb", "sum"),
        resident_weights_gb=("resident_weights_gb", "sum"),
    )
    read_gb = grouped["weight_gb"] + grouped["cache_read_gb"]
    grouped["ai"] = grouped["flops_g"] / read_gb.where(read_gb > 0)
    return grouped.sort_values(["model_key", "group_order"])


def compare_models(
    model_keys: Iterable[str] = ("glm", "kimi", "deepseek"),
    precision_name: str = "native_w4",
    batch_size: int = 1,
    context: int = 131072,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    totals = []
    for key in model_keys:
        spec = MODELS[key]
        precision = precision_for_model(spec, precision_name)
        frame = workload_frame(spec, precision, batch_size, context)
        frames.append(frame)
        totals.append({"model_key": key, "model": spec.display_name, "architecture": spec.architecture, "static_weight_gb": total_static_weight_gb(spec, precision), "optional_index_temp_gb": optional_index_temporary_gb(spec, batch_size, context), **summarize(frame)})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(totals)


def scan_workload(
    spec: ModelSpec,
    precision: Precision,
    batch_sizes: Iterable[int],
    contexts: Iterable[int],
) -> pd.DataFrame:
    rows = []
    for context in contexts:
        for batch_size in batch_sizes:
            frame = workload_frame(spec, precision, batch_size, context)
            for group, group_frame in frame.groupby("group"):
                rows.append({
                    "model_key": spec.key,
                    "model": spec.display_name,
                    "batch_size": batch_size,
                    "context": context,
                    "group": group,
                    **summarize(group_frame),
                })
    return pd.DataFrame(rows)


def scan_moe(spec: ModelSpec, precision: Precision, batch_sizes: Iterable[int], context: int) -> pd.DataFrame:
    rows = []
    for batch_size in batch_sizes:
        frame = workload_frame(spec, precision, batch_size, context)
        moe = frame[frame["stage"] == "MoE 路由专家"].iloc[0]
        rows.append({
            "model_key": spec.key,
            "model": spec.display_name,
            "batch_size": batch_size,
            "context": context,
            "active_experts": unique_experts(spec, batch_size),
            "activation_fraction": unique_experts(spec, batch_size) / spec.expert_count,
            "expert_weight_gb": moe["weight_gb"],
            "expert_flops_g": moe["flops_g"],
            "expert_ai": moe["ai"],
            "token_expert_pairs": batch_size * spec.experts_per_token,
            "replication_factor": batch_size * spec.experts_per_token / unique_experts(spec, batch_size),
        })
    return pd.DataFrame(rows)


def precision_comparison(spec: ModelSpec, batch_size: int, context: int) -> pd.DataFrame:
    rows = []
    for name in ("native_w4", "w8kv8", "bf16"):
        precision = precision_for_model(spec, name)
        frame = workload_frame(spec, precision, batch_size, context)
        rows.append({"precision": name, **summarize(frame), "static_weight_gb": total_static_weight_gb(spec, precision), "optional_index_temp_gb": optional_index_temporary_gb(spec, batch_size, context)})
    return pd.DataFrame(rows)


def exchange_metrics(spec: ModelSpec, precision: Precision, batch_size: int, context: int) -> pd.DataFrame:
    """Model-intrinsic exchange metrics, not physical network traffic."""
    frame = workload_frame(spec, precision, batch_size, context)
    attention = frame[frame["group"] == "Attention"]
    moe = frame[frame["group"] == "MoE"]
    unique = unique_experts(spec, batch_size)
    pairs = batch_size * spec.experts_per_token
    return pd.DataFrame([
        {
            "metric": "Attention 历史/状态读取",
            "value": attention["cache_read_gb"].sum(),
            "unit": "GB/step",
            "scope": "逻辑访存/状态访问，不等于网络流量",
            "stage": "Attention",
        },
        {
            "metric": "Attention 历史/状态驻留",
            "value": attention["resident_gb"].sum(),
            "unit": "GB",
            "scope": "随上下文和BS变化；驻留位置需后续映射",
            "stage": "Attention",
        },
        {
            "metric": "MoE token-expert 对数",
            "value": pairs * spec.num_moe_layers,
            "unit": "对/step",
            "scope": "路由扇出计数；尚未映射为EP链路字节",
            "stage": "MoE",
        },
        {
            "metric": "每层平均独立路由专家数",
            "value": unique,
            "unit": "个/层",
            "scope": "独立均匀路由的期望；非真实路由直方图",
            "stage": "MoE",
        },
        {
            "metric": "每个独立专家平均token数",
            "value": pairs / unique,
            "unit": "token/专家/层",
            "scope": "权重去重/共享收益；不代表物理广播流量",
            "stage": "MoE",
        },
        {
            "metric": "MoE 路由专家权重读取",
            "value": moe.loc[moe["stage"] == "MoE 路由专家", "weight_gb"].sum(),
            "unit": "GB/step",
            "scope": "共享单副本下按独立专家读取；真实热点未计",
            "stage": "MoE",
        },
    ])


def growth_scenarios(spec: ModelSpec, precision: Precision, context: int, batch_size: int = 1) -> pd.DataFrame:
    """Transparent what-if knobs, not forecasts of future vendor models."""
    scenarios = [
        ("当前结构", spec, precision),
        ("TopK 减半", spec.with_updates(index_topk=max(1, spec.index_topk // 2)), precision),
        ("TopK 翻倍", spec.with_updates(index_topk=spec.index_topk * 2), precision),
        ("全部矩阵/专家权重 FP8", spec, precision_for_model(spec, "w8kv8")),
        ("全部矩阵/专家权重 BF16", spec, precision_for_model(spec, "bf16")),
    ]
    if spec.indexer_layers and spec.family != "deepseek":
        scenarios.append(("独立索引层减半", spec.with_updates(indexer_layers=max(1, spec.indexer_layers // 2)), precision))
    rows = []
    for name, scenario, scenario_precision in scenarios:
        frame = workload_frame(scenario, scenario_precision, batch_size, context)
        rows.append({"scenario": name, **summarize(frame), "static_weight_gb": total_static_weight_gb(scenario, scenario_precision), "note": "参数化假设，不代表未来官方模型"})
    return pd.DataFrame(rows)


def compare_model_groups(
    model_keys: Iterable[str],
    precision_name: str,
    batch_size: int,
    context: int,
) -> pd.DataFrame:
    """Return Attention/MoE/Dense summaries with model-specific precision."""
    frame, _ = compare_models(model_keys, precision_name, batch_size, context)
    return summarize_groups(frame)


def apply_batch_range(text: str) -> list[int]:
    values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    if not values or min(values) < 1:
        raise ValueError("Batch sizes must be positive integers")
    return values


def context_label(context: int) -> str:
    if context >= 1024:
        return f"{context / 1024:g}K"
    return str(context)
