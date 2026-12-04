"""Stage-level Decode workload accounting for GLM, Kimi and DeepSeek.

Units are decimal GB/GFLOPs unless explicitly suffixed GiB. A MAC is two FLOPs.
This is a logical single-replica workload, not a hardware mapping, physical
network simulation or measurement of HBM counters.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from model_catalog import ModelSpec, Precision, indexer_row_bytes


STAGE_ORDER = (
    "Attention",
    "MoE",
    "Dense / LM",
)
GROUP_ORDER = {
    "Attention": 0,
    "MoE": 1,
    "Dense / LM": 2,
}


def unique_experts(spec: ModelSpec, batch_size: int) -> float:
    """Expected distinct experts with independent uniform routing (lower-bound traffic)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return spec.expert_count * (1.0 - (1.0 - spec.experts_per_token / spec.expert_count) ** batch_size)


def stage(
    spec: ModelSpec,
    name: str,
    group: str,
    layers: float,
    params: float,
    flops: float,
    weight_gb: float,
    cache_read_gb: float = 0.0,
    cache_write_gb: float = 0.0,
    resident_gb: float = 0.0,
    resident_weights_gb: float = 0.0,
    data_exchange: str = "",
    source_cell: str = "",
    confidence: str = "工作簿复算",
    gemm_params: float = 0.0,
    context_flops: float = 0.0,
) -> dict[str, Any]:
    bytes_read = weight_gb + cache_read_gb
    return {
        "model_key": spec.key,
        "model": spec.display_name,
        "stage": name,
        "group": group,
        "group_order": GROUP_ORDER[group],
        "layers": layers,
        "params_b": params / 1e9,
        "gemm_params_b": gemm_params / 1e9,
        "context_flops_g": context_flops / 1e9,
        "flops": flops,
        "flops_g": flops / 1e9,
        "weight_gb": weight_gb,
        "cache_read_gb": cache_read_gb,
        "cache_write_gb": cache_write_gb,
        "traffic_gb": bytes_read + cache_write_gb,
        "ai": flops / (bytes_read * 1e9) if bytes_read else float("nan"),
        "resident_gb": resident_gb,
        "resident_weights_gb": resident_weights_gb,
        "data_exchange": data_exchange,
        "source_cell": source_cell,
        "confidence": confidence,
    }


def matrix_stage(
    spec: ModelSpec,
    name: str,
    group: str,
    layers: int,
    params_per_layer: int,
    batch_size: int,
    bytes_per_param: float,
    compute_params_per_layer: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    params = layers * params_per_layer
    compute_params = layers * (params_per_layer if compute_params_per_layer is None else compute_params_per_layer)
    return stage(
        spec,
        name,
        group,
        layers,
        params,
        2.0 * batch_size * compute_params,
        params * bytes_per_param / 1e9,
        resident_weights_gb=params * bytes_per_param / 1e9,
        gemm_params=compute_params,
        **kwargs,
    )


def attention_workload(spec: ModelSpec, precision: Precision, batch_size: int, context: int) -> list[dict[str, Any]]:
    b = float(batch_size)
    s = float(context)
    h = spec.hidden_size
    n = spec.attention_heads
    bw = precision.matrix_weight
    result: list[dict[str, Any]] = []

    if spec.attention_kind == "gqa":
        projection_params = (
            h * (n * spec.attention_head_dim)
            + 2 * h * (spec.kv_heads * spec.attention_head_dim)
            + h * (n * spec.attention_head_dim)
        )
        result.append(matrix_stage(spec, "GQA Q/K/V/O 投影", "Attention", spec.num_layers, projection_params, batch_size, bw, source_cell="用户配置GQA几何：Q + K + V + O"))
        kv_read = b * s * 2 * spec.kv_heads * spec.attention_head_dim * precision.kv
        attn_flops = b * s * 4 * n * spec.attention_head_dim
        result.append(stage(spec, "GQA 全长核心注意力", "Attention", spec.num_layers, 0, spec.num_layers * attn_flops, 0, spec.num_layers * kv_read / 1e9, b * 2 * spec.kv_heads * spec.attention_head_dim * precision.kv / 1e9, context_flops=spec.num_layers * attn_flops, resident_gb=batch_size * context * spec.num_layers * 2 * spec.kv_heads * spec.attention_head_dim * precision.kv / 1e9, data_exchange="K/V分开存储；每token新增一行K和V", source_cell="用户配置GQA几何与KV精度"))

    elif spec.attention_kind == "mla_dsa":
        projections = (
            h * (spec.q_lora_rank + spec.kv_lora_rank + spec.qk_rope_dim)
            + spec.q_lora_rank * n * (spec.qk_nope_dim + spec.qk_rope_dim)
            + n * spec.value_dim * h
        )
        result.append(matrix_stage(spec, "MLA Q/KV/O 投影", "Attention", spec.num_layers, projections, batch_size, bw, source_cell="S003!模型参数!B30；S004!F24:F27/F31"))
        absorption = n * spec.kv_lora_rank * (spec.qk_nope_dim + spec.value_dim)
        result.append(matrix_stage(spec, "MLA 矩阵吸收 W_UK / W_UV", "Attention", spec.num_layers, absorption, batch_size, bw, source_cell="S004!F29:F30"))
        indexer_params = spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + h * spec.indexer_dim
        result.append(matrix_stage(spec, "DSA Indexer 投影", "Attention", spec.indexer_layers, indexer_params, batch_size, bw, source_cell="S003!模型参数!B31"))
        index_flops = b * s * (2 * spec.indexer_heads * spec.indexer_dim + 64)
        index_read = b * s * indexer_row_bytes(spec, precision)
        result.append(stage(spec, "DSA 全长索引扫描", "Attention", spec.indexer_layers, 0, spec.indexer_layers * index_flops, 0, spec.indexer_layers * index_read / 1e9, context_flops=spec.indexer_layers * index_flops, resident_gb=batch_size * context * spec.indexer_layers * indexer_row_bytes(spec, precision) / 1e9, data_exchange="独立索引层扫描历史；共享层复用选择结果", source_cell="S003!E3/I3；S004!D12:F12"))
        kv_read = b * min(context, spec.index_topk) * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv
        attn_flops = b * n * min(context, spec.index_topk) * 2 * (spec.kv_lora_rank + spec.qk_rope_dim + spec.kv_lora_rank)
        result.append(stage(spec, "MLA 稀疏核心注意力", "Attention", spec.num_layers, 0, spec.num_layers * attn_flops, 0, spec.num_layers * kv_read / 1e9, b * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv / 1e9, context_flops=spec.num_layers * attn_flops, resident_gb=batch_size * context * spec.num_layers * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv / 1e9, data_exchange="TopK Gather；每token新增一行KV", source_cell="S003!E3/G3/I3；S004!D9:F9"))
        result.append(matrix_stage(spec, "DSA weights_proj（FP32例外）", "Attention", spec.indexer_layers, h * spec.indexer_heads, batch_size, precision.indexer_scalar_weight, source_cell="S003!模型参数!B32/B43"))

    elif spec.attention_kind == "csa_hca":
        output_dim = spec.attention_heads * spec.attention_head_dim
        out_latent = spec.output_groups * spec.output_lora_rank
        projections = (
            h * spec.q_lora_rank
            + spec.q_lora_rank * output_dim
            + h * spec.attention_head_dim
            + out_latent * (output_dim // spec.output_groups)
            + out_latent * h
        )
        result.append(matrix_stage(spec, "Q/KV/分组O投影", "Attention", spec.num_layers, projections, batch_size, bw, source_cell="S001!Model_Params!B30；S002!F23:F27"))
        result.append(stage(spec, "mHC 小项", "Attention", spec.num_layers, spec.num_layers * spec.hc_params, 2.0 * batch_size * spec.num_layers * spec.hc_params, spec.num_layers * spec.hc_params * 2.0 / 1e9, resident_weights_gb=spec.num_layers * spec.hc_params * 2.0 / 1e9, gemm_params=spec.num_layers * spec.hc_params, confidence="S002 mHC近似；S001 Attention汇总未含此小项", source_cell="S001!B30与E3对账；S002!D13:F13"))
        indexer_params = spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + h * spec.indexer_dim
        result.append(matrix_stage(spec, "CSA Indexer 投影", "Attention", spec.csa_layers, indexer_params, batch_size, bw, source_cell="S001!Model_Params!B31"))
        index_read = b * s / spec.csa_ratio * indexer_row_bytes(spec, precision)
        index_flops = b * s / spec.csa_ratio * (2 * spec.indexer_heads * spec.indexer_dim + spec.indexer_heads)
        result.append(stage(spec, "CSA 压缩索引扫描", "Attention", spec.csa_layers, 0, spec.csa_layers * index_flops, 0, spec.csa_layers * index_read / 1e9, context_flops=spec.csa_layers * index_flops, resident_gb=batch_size * context / spec.csa_ratio * spec.csa_layers * indexer_row_bytes(spec, precision) / 1e9, data_exchange="c4a历史索引流式扫描；SWA是否排除待实现确认", source_cell="S001!E3/I3；S002!D10:F10"))
        result.append(matrix_stage(spec, "CSA weights_proj（FP32例外）", "Attention", spec.csa_layers, h * spec.indexer_heads, batch_size, precision.indexer_scalar_weight, source_cell="S001!Model_Params!B32/B43"))
        for name, layers, ratio, topk in (
            ("CSA 稀疏核心注意力", spec.csa_layers, spec.csa_ratio, spec.index_topk),
            ("HCA 压缩历史核心注意力", spec.hca_layers, spec.hca_ratio, None),
        ):
            local = min(context, spec.sliding_window)
            history = max(0, context - spec.sliding_window) / ratio
            read_positions = local + (min(history, topk) if topk is not None else history)
            read_bytes = b * read_positions * spec.attention_head_dim * precision.kv
            flops = 2 * b * n * read_positions * 2 * spec.attention_head_dim
            resident_per_layer = b * context * (local + max(0, context - spec.sliding_window) / ratio) / max(context, 1) * spec.attention_head_dim * precision.kv / 1e9
            result.append(stage(spec, name, "Attention", layers, 0, layers * flops, 0, layers * read_bytes / 1e9, b * spec.attention_head_dim * precision.kv / 1e9, context_flops=layers * flops, resident_gb=layers * resident_per_layer, data_exchange="SWA + 压缩历史；K=V共享；新token写入", source_cell="S001!E3/G3/I3；S002!D11:F12"))

    elif spec.attention_kind in {"kda_dsa", "kda_dense"}:
        qkv_go = 5 * h * n * spec.kda_head_dim
        result.append(matrix_stage(spec, "KDA Q/K/V/G/O 投影", "Attention", spec.kda_layers, qkv_go, batch_size, bw, source_cell="S005!模型参数!B45；S006!F24:F26"))
        if spec.kda_small_projection:
            small = h * spec.kda_head_dim + spec.kda_head_dim * n * spec.kda_head_dim + h * n
            result.append(matrix_stage(spec, "KDA alpha / beta 等小投影", "Attention", spec.kda_layers, small, batch_size, bw, source_cell="S005!模型参数!B46；S006!F27"))
        recurrent_flops = spec.kda_layers * b * (spec.kda_recurrent_flops_factor * n * spec.kda_head_dim**2 + 6 * n * spec.kda_head_dim * spec.kda_short_conv_kernel)
        state_read = 2 * b * spec.kda_total_state_elements * precision.recurrent_state
        result.append(stage(spec, "KDA 循环状态 + 短卷积更新", "Attention", spec.kda_layers, 0, recurrent_flops, 0, state_read / 1e9, context_flops=recurrent_flops, resident_gb=batch_size * (spec.kda_recurrent_elements * precision.recurrent_state + spec.kda_conv_elements * spec.kda_state_bytes) / 1e9, data_exchange="固定状态一读一写；O(1)于上下文，需评估片上驻留", source_cell="S005!模型参数!B65:B67/B73；S006!D7:F7"))
        small_kda_params = 3 * spec.attention_heads * spec.kda_head_dim * spec.kda_short_conv_kernel + 128 + spec.attention_heads * spec.kda_head_dim + spec.kda_head_dim
        result.append(matrix_stage(spec, "KDA 卷积与小向量（FP32）", "Attention", spec.kda_layers, small_kda_params, batch_size, precision.kda_small_weight, source_cell="S005!模型参数!B47:B48/B62", confidence="小项估算"))
        projections = (
            h * (spec.q_lora_rank + spec.kv_lora_rank + spec.qk_rope_dim)
            + spec.q_lora_rank * n * (spec.qk_nope_dim + spec.qk_rope_dim)
            + 2 * h * n * spec.value_dim
        )
        global_layers = spec.num_layers - spec.kda_layers
        result.append(matrix_stage(spec, "Gated MLA/DSA Q/KV/G/O 投影", "Attention", global_layers, projections, batch_size, bw, source_cell="S005!模型参数!B53；S006!F29:F34"))
        absorption = n * spec.kv_lora_rank * (spec.qk_nope_dim + spec.value_dim)
        result.append(matrix_stage(spec, "Gated MLA/DSA 矩阵吸收", "Attention", global_layers, absorption, batch_size, bw, source_cell="S006!F31:F32"))
        sparse = spec.attention_kind == "kda_dsa"
        if sparse:
            indexer_params = spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + h * spec.indexer_dim
            result.append(matrix_stage(spec, "DSA Indexer 投影", "Attention", spec.indexer_layers, indexer_params, batch_size, bw, source_cell="S005!模型参数!B54"))
            index_read = b * s * indexer_row_bytes(spec, precision)
            index_flops = b * s * (2 * spec.indexer_heads * spec.indexer_dim + 2 * spec.indexer_heads)
            result.append(stage(spec, "DSA 全长索引扫描", "Attention", spec.indexer_layers, 0, spec.indexer_layers * index_flops, 0, spec.indexer_layers * index_read / 1e9, context_flops=spec.indexer_layers * index_flops, resident_gb=batch_size * context * spec.indexer_layers * indexer_row_bytes(spec, precision) / 1e9, data_exchange="24层均扫描索引历史，再TopK读取主KV", source_cell="S005!I3/L3；S006!D12:F12"))
            result.append(matrix_stage(spec, "DSA weights_proj（FP32例外）", "Attention", spec.indexer_layers, h * spec.indexer_heads, batch_size, precision.indexer_scalar_weight, source_cell="S005!模型参数!B55"))
        read_positions = min(context, spec.index_topk) if sparse else context
        kv_read = b * read_positions * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv
        attn_flops = b * n * read_positions * 2 * (spec.kv_lora_rank + spec.qk_rope_dim + spec.kv_lora_rank)
        result.append(stage(spec, "DSA 稀疏核心注意力" if sparse else "稠密 MLA 全长核心注意力", "Attention", global_layers, 0, global_layers * attn_flops, 0, global_layers * kv_read / 1e9, b * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv / 1e9, context_flops=global_layers * attn_flops, resident_gb=batch_size * context * global_layers * (spec.kv_lora_rank + spec.qk_rope_dim) * precision.kv / 1e9, data_exchange="TopK Gather" if sparse else "全长顺序扫描；K3仅结构反事实对照", source_cell="S005!I3/K3/L3；S006/S007核心注意力"))
    else:
        raise ValueError(f"Unsupported attention kind: {spec.attention_kind}")
    return result


def moe_workload(spec: ModelSpec, precision: Precision, batch_size: int, context: int) -> list[dict[str, Any]]:
    rows = [
        matrix_stage(spec, "MoE Router / 门控", "MoE", spec.router_layers, spec.router_params_per_layer, batch_size, precision.router, data_exchange=f"每token选择Top-{spec.experts_per_token}专家", source_cell="S001/S003/S005模型参数Router账本"),
        matrix_stage(spec, "MoE 共享专家", "MoE", spec.num_moe_layers, spec.shared_expert_params_per_layer, batch_size, precision.matrix_weight, data_exchange="常驻共享专家；权重共享，不随BS复制读取", source_cell="模型参数shared_expert账本"),
        matrix_stage(spec, "MoE 路由专家", "MoE", spec.num_moe_layers, unique_experts(spec, batch_size) * spec.expert_params, batch_size, precision.expert_weight, compute_params_per_layer=spec.experts_per_token * spec.expert_params, data_exchange=f"{unique_experts(spec, batch_size):.1f}独立专家/层；{batch_size * spec.experts_per_token} token-expert对/层", source_cell="独立均匀路由优惠券估算；真实热点另计"),
    ]
    if spec.latent_moe:
        rows.append(matrix_stage(spec, "LatentMoE 潜空间上下投影", "MoE", spec.num_moe_layers, spec.latent_projection_params_per_layer, batch_size, precision.latent_bytes(), data_exchange="隐藏维度与专家潜空间之间的接口", source_cell="S005!模型参数!B57；S006!F40"))
    return rows


def other_workload(spec: ModelSpec, precision: Precision, batch_size: int, context: int) -> list[dict[str, Any]]:
    rows = []
    if spec.num_dense_layers:
        rows.append(matrix_stage(spec, "Dense FFN", "Dense / LM", spec.num_dense_layers, 3 * spec.hidden_size * spec.dense_intermediate, batch_size, precision.matrix_weight, source_cell="官方config dense FFN；S003/S005参数账本"))
    rows.append(matrix_stage(spec, "LM Head", "Dense / LM", 1, spec.hidden_size * spec.vocab_size, batch_size, precision.lm_head, source_cell="模型参数LM Head账本"))
    norm_params = 0
    if spec.family == "glm":
        norm_params = spec.num_layers * (2 * spec.hidden_size + spec.q_lora_rank + spec.kv_lora_rank) + spec.indexer_layers * 2 * spec.indexer_dim + spec.hidden_size
    elif spec.family == "deepseek":
        norm_params = spec.num_layers * (2 * spec.hidden_size + spec.q_lora_rank + spec.attention_head_dim) + spec.hidden_size
    elif spec.family == "kimi":
        norm_params = spec.kda_layers * 4 * spec.hidden_size + (spec.num_layers - spec.kda_layers) * 3 * spec.hidden_size + spec.hidden_size + spec.num_moe_layers * spec.expert_hidden + (spec.num_layers - spec.kda_layers) * (spec.q_lora_rank + spec.kv_lora_rank) + spec.indexer_layers * 2 * spec.indexer_dim
    rows.append(stage(spec, "Norm / AttnRes 小权重", "Dense / LM", spec.num_layers, norm_params, 0, norm_params * precision.norm_embedding / 1e9, resident_weights_gb=norm_params * precision.norm_embedding / 1e9, data_exchange="小算子；FLOPs与激活流量未单独建账", source_cell="S001/S003/S005 Norm近似账本", confidence="近似估算"))
    rows.append(stage(spec, "Embedding 单行查表", "Dense / LM", 1, spec.hidden_size, 0, batch_size * spec.hidden_size * precision.norm_embedding / 1e9, data_exchange="每token仅读当前行，不读整张Embedding", source_cell="模型参数Embedding账本"))
    return rows


def calculate_workload(spec: ModelSpec, precision: Precision, batch_size: int = 1, context: int = 131072) -> list[dict[str, Any]]:
    """Calculate all stages for one synchronized Decode forward pass."""
    if context < 1:
        raise ValueError("context must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rows = attention_workload(spec, precision, batch_size, context)
    rows.extend(moe_workload(spec, precision, batch_size, context))
    rows.extend(other_workload(spec, precision, batch_size, context))
    return rows


def workload_frame(spec: ModelSpec, precision: Precision, batch_size: int = 1, context: int = 131072) -> pd.DataFrame:
    return pd.DataFrame(calculate_workload(spec, precision, batch_size, context))


def total_static_weight_gb(spec: ModelSpec, precision: Precision) -> float:
    """Complete weight pool, including every routed expert and the full Embedding."""
    attention_params = 0
    if spec.attention_kind == "gqa":
        attention_params = spec.num_layers * 2 * spec.hidden_size * (
            spec.attention_heads + spec.kv_heads
        ) * spec.attention_head_dim
    elif spec.attention_kind == "mla_dsa":
        attention_params = spec.num_layers * (
            spec.hidden_size * (spec.q_lora_rank + spec.kv_lora_rank + spec.qk_rope_dim)
            + spec.q_lora_rank * spec.attention_heads * (spec.qk_nope_dim + spec.qk_rope_dim)
            + spec.attention_heads * spec.kv_lora_rank * (spec.qk_nope_dim + spec.value_dim)
            + spec.attention_heads * spec.value_dim * spec.hidden_size
        ) + spec.indexer_layers * (spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + spec.hidden_size * spec.indexer_dim)
    elif spec.attention_kind == "csa_hca":
        attention_params = spec.num_layers * (
            spec.hidden_size * (spec.q_lora_rank + spec.attention_head_dim)
            + spec.q_lora_rank * spec.attention_heads * spec.attention_head_dim
            + spec.output_groups * spec.output_lora_rank * (spec.attention_heads * spec.attention_head_dim // spec.output_groups + spec.hidden_size)
            + spec.hc_params
        ) + spec.csa_layers * (spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + spec.hidden_size * spec.indexer_dim)
    else:
        attention_params = spec.kda_layers * (
            5 * spec.hidden_size * spec.attention_heads * spec.kda_head_dim
            + (spec.hidden_size * spec.kda_head_dim + spec.kda_head_dim * spec.attention_heads * spec.kda_head_dim + spec.hidden_size * spec.attention_heads if spec.kda_small_projection else 0)
        ) + (spec.num_layers - spec.kda_layers) * (
            spec.hidden_size * (spec.q_lora_rank + spec.kv_lora_rank + spec.qk_rope_dim)
            + spec.q_lora_rank * spec.attention_heads * (spec.qk_nope_dim + spec.qk_rope_dim)
            + spec.attention_heads * spec.kv_lora_rank * (spec.qk_nope_dim + spec.value_dim)
            + 2 * spec.hidden_size * spec.attention_heads * spec.value_dim
        ) + spec.indexer_layers * (spec.q_lora_rank * spec.indexer_heads * spec.indexer_dim + spec.hidden_size * spec.indexer_dim)
    expert_pool = spec.num_moe_layers * spec.expert_count * spec.expert_params
    shared = spec.num_moe_layers * spec.shared_expert_params_per_layer
    dense = spec.num_dense_layers * 3 * spec.hidden_size * spec.dense_intermediate
    latent = spec.num_moe_layers * spec.latent_projection_params_per_layer
    router = spec.router_layers * spec.router_params_per_layer
    scalar = spec.indexer_layers * spec.hidden_size * spec.indexer_heads
    norms = next(row["resident_weights_gb"] for row in other_workload(spec, precision, 1, 1) if row["stage"] == "Norm / AttnRes 小权重")
    return (
        (attention_params + shared + dense) * precision.matrix_weight
        + expert_pool * precision.expert_weight
        + latent * precision.latent_bytes()
        + router * precision.router
        + scalar * precision.indexer_scalar_weight
        + spec.hidden_size * spec.vocab_size * precision.lm_head
        + spec.hidden_size * spec.vocab_size * precision.norm_embedding
        + norms * 1e9
    ) / 1e9


def optional_index_temporary_gb(spec: ModelSpec, batch_size: int, context: int) -> float:
    """Reduced-score/TopK spill envelope, not raw per-head score matrices.

    The 8B/4B coefficients in S001/S003 already include scalar precision.
    GLM/Kimi use all S positions; DeepSeek scans compressed S/4 history and
    gathers SWA+TopK. Actual fusion and raw-head spills need separate scenarios.
    """
    if not spec.indexer_layers:
        return 0.0
    if spec.family == "deepseek":
        local = min(context, spec.sliding_window)
        history_topk = min(max(0, context - spec.sliding_window) / spec.csa_ratio, spec.index_topk)
        return batch_size * (8 * spec.csa_layers * context / spec.csa_ratio + 4 * spec.csa_layers * (local + history_topk)) / 1e9
    # S003: independent layers have 8S+4K; shared index layers only merge 4K.
    return batch_size * (spec.indexer_layers * 8 * context + spec.num_layers * 4 * min(context, spec.index_topk)) / 1e9


def frame_for_models(specs: Iterable[ModelSpec], precision: Precision, batch_size: int, context: int) -> pd.DataFrame:
    return pd.concat([workload_frame(spec, precision, batch_size, context) for spec in specs], ignore_index=True)
