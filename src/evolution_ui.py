"""UI for explicit Attention/MoE what-if analysis, separate from architecture tabs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analysis import compare_model_groups
from app import METRICS, PRECISION_LABELS, context_label
from charts import line_by_model, scenario_chart
from evolution import attention_drivers, compare_scenario, moe_drivers, parameter_scan
from model_catalog import MODELS, precision_for_model


def show_driver_notes(spec) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("**Attention 未来可调因素**")
        st.caption("；".join(attention_drivers(spec)))
    with right:
        st.markdown("**MoE 未来可调因素**")
        st.caption("；".join(moe_drivers(spec)))


def scenario_metric_selector(prefix: str) -> str:
    return st.radio(
        "趋势图指标",
        ["flops_g", "traffic_gb", "resident_gb", "ai", "static_weight_gb"],
        format_func=lambda key: METRICS.get(key, (key, "GB"))[0],
        horizontal=True,
        key=f"{prefix}_metric",
    )


def show_comparison(frame: pd.DataFrame, title: str) -> None:
    columns = st.columns(len(frame))
    for column, (_, row) in zip(columns, frame.iterrows(), strict=True):
        with column:
            st.markdown(f"**{row['scenario']}**")
            st.caption(f"BS={row['batch_size']} · S={row['context']:,}")
            st.metric("计算 GF/step", f"{row['flops_g']:.2f}")
            st.metric("总访存 GB/step", f"{row['traffic_gb']:.3f}")
            st.metric("AI (FLOPs/B)", f"{row['ai']:.2f}")
            st.metric("驻留 GB", f"{row['resident_gb']:.3f}")
            st.caption(f"完整权重池 {row['static_weight_gb']:.2f} GB")
    with st.expander(title, expanded=True):
        display = frame[["scenario", "batch_size", "context", "flops_g", "traffic_gb", "weight_gb", "cache_read_gb", "resident_gb", "ai", "static_weight_gb"]].copy()
        for metric in ("flops_g", "traffic_gb", "weight_gb", "cache_read_gb", "resident_gb", "ai", "static_weight_gb"):
            display[f"{metric}_change_pct"] = frame[f"{metric}_delta_pct"].map(lambda value: f"{value:+.1f}%")
        st.dataframe(display, width="stretch", hide_index=True)


def render_evolution_lab(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("参数化演进：Attention 与 MoE 分开做 What-if")
    st.info("以下是当前基准上的自定义情景，不是对任何厂商未来模型的预测。结构级变化（CED、Loop Transformer）另见“架构演进”页签。")
    if not selected:
        st.info("请先在左侧选择模型")
        return
    model_key = st.selectbox("分析模型", selected, format_func=lambda key: MODELS[key].display_name, key="evolution_lab_model")
    spec = MODELS[model_key]
    precision = precision_for_model(spec, precision_name)
    show_driver_notes(spec)

    st.markdown("### Attention：稀疏、压缩与缓存演进")
    att_controls = st.columns(4)
    topk = att_controls[0].number_input("稀疏 TopK", min_value=0, max_value=16384, value=spec.index_topk, step=128, key="evo_topk") if spec.index_topk else 0
    index_layers = att_controls[1].number_input("独立索引层数", min_value=0, max_value=spec.num_layers, value=spec.indexer_layers, step=1, key="evo_idx_layers") if spec.indexer_layers else 0
    kv_bytes = att_controls[2].selectbox("KV 字节", [0.5, 1.0, 2.0], index=[0.5, 1.0, 2.0].index(precision.kv), key="evo_kv_bytes")
    scenario_context = att_controls[3].selectbox("情景上下文", [32768, 131072, 262144, 1048576, 2097152], index=1 if context == 131072 else 2, format_func=context_label, key="evo_context")
    att_updates = {"kv": kv_bytes}
    if spec.index_topk:
        att_updates["index_topk"] = int(topk)
    if spec.indexer_layers:
        att_updates["indexer_layers"] = int(index_layers)
    if spec.family == "deepseek":
        compression = st.columns(3)
        att_updates["csa_ratio"] = compression[0].number_input("CSA 压缩比", min_value=1, max_value=256, value=spec.csa_ratio, key="evo_csa_ratio")
        att_updates["hca_ratio"] = compression[1].number_input("HCA 压缩比", min_value=1, max_value=512, value=spec.hca_ratio, key="evo_hca_ratio")
        att_updates["sliding_window"] = compression[2].number_input("SWA 窗口", min_value=0, max_value=65536, value=spec.sliding_window, step=128, key="evo_swa")
    att_frame = compare_scenario(spec, precision, batch_size, context, att_updates, scenario_context, "Attention")
    show_comparison(att_frame, "Attention 基准 vs 自定义情景")

    st.markdown("### MoE：专家组织与精度演进")
    moe_controls = st.columns(5)
    moe_updates = {
        "expert_count": moe_controls[0].number_input("专家总数", min_value=spec.experts_per_token, max_value=4096, value=spec.expert_count, step=16, key="evo_expert_count"),
        "experts_per_token": moe_controls[1].number_input("每 token TopK", min_value=1, max_value=128, value=spec.experts_per_token, step=1, key="evo_expert_topk"),
        "shared_experts": moe_controls[2].number_input("共享专家数", min_value=0, max_value=32, value=spec.shared_experts, step=1, key="evo_shared_experts"),
        "expert_intermediate": moe_controls[3].number_input("专家中间维", min_value=1, max_value=32768, value=spec.expert_intermediate, step=128, key="evo_expert_intermediate"),
        "expert_hidden": moe_controls[4].number_input("专家输入/潜空间维", min_value=1, max_value=32768, value=spec.expert_hidden, step=128, key="evo_expert_hidden"),
    }
    moe_frame = compare_scenario(spec, precision, batch_size, context, moe_updates, context, "MoE")
    show_comparison(moe_frame, "MoE 基准 vs 自定义情景")

    st.markdown("### 连续参数敏感性：看未来变化的方向")
    scan_controls = st.columns([1.4, 1.4, 1.0])
    knob_options = {"index_topk": "Attention TopK", "indexer_layers": "独立索引层数", "expert_count": "专家池规模", "experts_per_token": "每 token TopK", "expert_intermediate": "专家中间维"}
    knob = scan_controls[0].selectbox("扫描参数", list(knob_options), format_func=lambda key: knob_options[key], key="evo_scan_knob")
    group = scan_controls[1].radio("观察范围", ["Attention", "MoE"], horizontal=True, key="evo_scan_group")
    metric = scan_controls[2].radio("指标", ["flops_g", "traffic_gb", "resident_gb", "ai"], format_func=lambda key: METRICS[key][0], horizontal=True, key="evo_scan_metric")
    base_value = spec.index_topk if knob == "index_topk" else getattr(spec, knob)
    values = sorted({max(1, round(base_value * factor)) for factor in (0.25, 0.5, 1.0, 2.0, 4.0)})
    scan = parameter_scan(spec, precision, batch_size, context, knob, values, group)
    scan["model"] = spec.display_name
    st.plotly_chart(line_by_model(scan, "value", metric, f"{knob_options[knob]}变化对{group}的影响", METRICS[metric][1]), width="stretch")
    st.caption("连续扫描是参数化 what-if，用于观察方向和拐点；不表示这些参数在未来必然按该路径变化。")


def render_architecture_evolution(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("架构演进：CED 与 Loop Transformer")
    st.info("此页保留架构级结构变化，后续单独讨论。当前不与普通TopK/精度敏感性混用。")
    st.markdown("""
| 方向 | 需要单独建模的内容 | 与普通参数敏感性的区别 |
|---|---|---|
| **DeepSeek CED** | Causal Encoder/Decoder分段、全局KV由Encoder末层投影、Prefill/Decode激活参数与KV组织 | 改变KV产生位置与推理阶段，不能只调CSA/HCA比例 |
| **GLM Loop Transformer** | 权重共享层循环次数、KV复用/重算、MoE在循环段的流量、层执行拓扑 | 改变执行次数与权重池/计算量的关系 |
| **Kimi AttentionRes** | 跨层残差块、层间表示聚合与附加小算子 | 属于深度方向信息流，可与KDA/DSA叠加 |
""")
    st.caption("后续接入这些结构时，先补齐官方配置、公式和验证基准，再纳入同一网页。")
