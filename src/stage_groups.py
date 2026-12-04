"""Operator-group mappings for a compact, fused-operator-oriented stage view."""

from __future__ import annotations

import pandas as pd


# Coarse groups follow hardware/kernel roles, not individual tensor names.
COARSE_STAGE_RULES = (
    ("Q/KV/O 投影", "Attention 投影与输出"),
    ("MLA Q/KV/O", "Attention 投影与输出"),
    ("Gated MLA/DSA Q", "Attention 投影与输出"),
    ("KDA Q/K/V", "Attention 投影与输出"),
    ("KDA alpha", "Attention 投影与输出"),
    ("矩阵吸收", "Attention 投影与输出"),
    ("mHC", "Attention 投影与输出"),
    ("DSA weights", "Attention 投影与输出"),
    ("CSA weights", "Attention 投影与输出"),
    ("Indexer 投影", "稀疏索引与状态"),
    ("索引扫描", "稀疏索引与状态"),
    ("DSA 全长索引扫描", "稀疏索引与状态"),
    ("CSA 压缩索引扫描", "稀疏索引与状态"),
    ("KDA 循环状态", "稀疏索引与状态"),
    ("KDA 卷积", "Attention 投影与输出"),
    ("核心注意力", "Attention 核心计算"),
    ("MLA 稀疏核心", "Attention 核心计算"),
    ("CSA 稀疏核心", "Attention 核心计算"),
    ("HCA 压缩历史核心", "Attention 核心计算"),
    ("DSA 稀疏核心", "Attention 核心计算"),
    ("稠密 MLA 全长核心", "Attention 核心计算"),
    ("GQA 全长核心", "Attention 核心计算"),
    ("GQA Q/K/V/O", "Attention 投影与输出"),
    ("MoE Router", "MoE 路由与共享"),
    ("MoE 共享专家", "MoE 路由与共享"),
    ("MoE 路由专家", "MoE 路由专家"),
    ("LatentMoE", "MoE 路由与共享"),
    ("Dense FFN", "Dense / LM"),
    ("LM Head", "Dense / LM"),
    ("Norm /", "Dense / LM"),
    ("Embedding", "Dense / LM"),
)
COARSE_STAGE_ORDER = (
    "Attention 投影与输出",
    "Attention 核心计算",
    "稀疏索引与状态",
    "MoE 路由与共享",
    "MoE 路由专家",
    "Dense / LM",
    "其他小项",
)


def coarse_stage_name(stage_name: str) -> str:
    for prefix, group in COARSE_STAGE_RULES:
        if stage_name.startswith(prefix):
            return group
    return "其他小项"


def coarse_stage_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detail without changing formulas or source traceability.

    AI must be recomputed from aggregated FLOPs and bytes, never summed or
    averaged from detailed rows. Resident weights are tracked separately from
    KV/state capacity; source cell references are retained in the detail view.
    """
    if frame.empty:
        return frame.copy()
    data = frame.copy()
    data["coarse_stage"] = data["stage"].map(coarse_stage_name)
    data["coarse_order"] = data["coarse_stage"].map(COARSE_STAGE_ORDER.index)
    grouped = data.groupby(
        ["model_key", "model", "group", "coarse_stage", "coarse_order"],
        as_index=False,
    ).agg(
        flops_g=("flops_g", "sum"),
        weight_gb=("weight_gb", "sum"),
        cache_read_gb=("cache_read_gb", "sum"),
        cache_write_gb=("cache_write_gb", "sum"),
        traffic_gb=("traffic_gb", "sum"),
        resident_gb=("resident_gb", "sum"),
        resident_weights_gb=("resident_weights_gb", "sum"),
        gemm_params_b=("gemm_params_b", "sum"),
        context_flops_g=("context_flops_g", "sum"),
        detail_count=("stage", "count"),
        detail_stages=("stage", lambda values: "；".join(values)),
    )
    read_bytes = grouped["weight_gb"] + grouped["cache_read_gb"]
    grouped["ai"] = grouped["flops_g"] / read_bytes.where(read_bytes > 0)
    return grouped.sort_values(["model_key", "coarse_order", "coarse_stage"])
