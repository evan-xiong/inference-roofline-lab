"""Technology-route-oriented what-if UI for Attention and MoE evolution."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analysis import context_label
from app import METRICS
from charts import line_by_model
from evolution import attention_drivers, compare_scenario, moe_drivers, parameter_scan
from model_catalog import MODELS, precision_for_model


ATTENTION_ROUTES = (
    {
        "id": "sparse",
        "title": "稀疏 Attention",
        "purpose": "通过索引/TopK减少有效历史访问，重点观察索引扫描、核心Attention读取与AI迁移。",
        "models": "GLM DSA、Kimi DSA",
        "supports": lambda spec: bool(spec.index_topk),
        "knobs": "TopK、独立索引层数、KV精度、上下文长度",
        "fields": ("index_topk", "indexer_layers", "kv", "context"),
    },
    {
        "id": "linear",
        "title": "线性 / 递归 Attention",
        "purpose": "以固定大小状态替代全长KV，重点观察KDA状态读写、固定容量与上下文解耦。",
        "models": "Kimi KDA",
        "supports": lambda spec: bool(spec.kda_layers),
        "knobs": "KDA层数、状态头维、状态精度",
        "fields": ("kda_layers", "recurrent_state", "kda_head_dim"),
    },
    {
        "id": "compressed",
        "title": "压缩历史 Attention",
        "purpose": "通过压缩块降低历史驻留与读取，重点观察压缩比、SWA窗口与信息损失的权衡。",
        "models": "DeepSeek CSA/HCA",
        "supports": lambda spec: spec.family == "deepseek",
        "knobs": "CSA/HCA压缩比、SWA窗口、KV精度",
        "fields": ("csa_ratio", "hca_ratio", "sliding_window", "kv"),
    },
    {
        "id": "cross_layer",
        "title": "跨层 / 深度信息流",
        "purpose": "通过跨层表示聚合、索引共享与残差旁路改善深度信息流，不能简单等价为KV稀疏。",
        "models": "Kimi AttentionRes、GLM IndexShare",
        "supports": lambda spec: spec.family in {"kimi", "glm"},
        "knobs": "跨层块大小、共享索引层数、表示复用（需独立公式）",
        "fields": ("attn_res_block_size", "indexer_layers"),
        "boundary": True,
    },
)

MOE_ROUTES = (
    {
        "id": "routing",
        "title": "路由稀疏化",
        "purpose": "观察专家池规模、TopK与去重对计算量、专家读取和AI的影响。",
        "models": "三家 MoE",
        "supports": lambda spec: True,
        "fields": ("expert_count", "experts_per_token"),
        "knobs": "专家总数、每token TopK、路由方式（后续）",
    },
    {
        "id": "shared",
        "title": "共享专家组织",
        "purpose": "观察共享专家数量与共享/路由比例对计算、权重池和读取的影响。",
        "models": "GLM、Kimi、DeepSeek",
        "supports": lambda spec: spec.shared_experts > 0,
        "fields": ("shared_experts", "expert_intermediate"),
        "knobs": "共享专家数、专家中间维",
    },
    {
        "id": "latent",
        "title": "LatentMoE / 潜空间专家",
        "purpose": "观察潜空间上下投影与专家输入维度变化对MoE负载的影响。",
        "models": "Kimi LatentMoE",
        "supports": lambda spec: spec.latent_moe,
        "fields": ("expert_hidden", "expert_intermediate"),
        "knobs": "潜空间维度、专家中间维、LatentMoE上下投影",
    },
    {
        "id": "granularity",
        "title": "专家粒度与中间维",
        "purpose": "观察单专家大小、专家输入维与完整专家池之间的关系。",
        "models": "三家 MoE",
        "supports": lambda spec: True,
        "fields": ("expert_intermediate", "expert_hidden"),
        "knobs": "专家中间维、专家输入维",
    },
    {
        "id": "precision",
        "title": "精度与存储组织",
        "purpose": "观察专家权重、KV与状态存储格式对读取、AI和容量的影响。",
        "models": "W4 / W8 / BF16 情景",
        "supports": lambda spec: True,
        "fields": ("expert_weight", "kv"),
        "knobs": "路由专家权重字节、KV字节、量化scale（后续）",
    },
    {
        "id": "distribution",
        "title": "路由分布与复用观察",
        "purpose": "观察独立专家数、Token-Expert对数与去重潜力；这是部署/路由假设，不是结构必然变化。",
        "models": "后续系统映射输入",
        "supports": lambda spec: True,
        "fields": ("expert_count", "experts_per_token"),
        "knobs": "路由去重、热点系数、负载倾斜（需直方图校准）",
        "boundary": True,
    },
)


def show_route_cards(routes: list[dict], spec) -> None:
    """Show technologies actually used by the selected model, not every possible route."""
    supported = [route for route in routes if route["supports"](spec)]
    alternatives = [route for route in routes if not route["supports"](spec)]
    st.success(f"**{spec.display_name} 当前实际采用**：{'、'.join(route['title'] for route in supported)}。")
    for route in supported:
        with st.container(border=True):
            st.markdown(f"**{route['title']}**")
            st.caption(route["purpose"])
            st.caption(f"对应结构：{route['models']}；可调因素：{route['knobs']}")
            if route.get("boundary"):
                st.caption("边界：当前仅列建模输入，完整结构公式/直方图或实现参数待补充，不将概念直接折算为实测流量。")
    if alternatives:
        with st.expander("其他模型的未来对照路线（当前模型未采用）", expanded=False):
            for route in alternatives:
                st.markdown(f"- **{route['title']}**：对应 {route['models']}。当前模型未采用，不在下方自动套用该路线参数。")


def attention_scan_options(spec) -> dict[str, str]:
    options = {"context": "上下文长度", "kv": "KV存储字节"}
    if spec.index_topk:
        options.update({"index_topk": "稀疏TopK", "indexer": "Indexer存储字节"})
        if spec.family == "glm":
            options["indexer_layers"] = "GLM独立索引计算层数（IndexShare）"
        elif spec.family == "kimi":
            options["indexer_layers"] = "Kimi DSA索引计算层数"
        elif spec.family == "deepseek":
            options["csa_layers"] = "DeepSeek CSA压缩索引层数"
    if spec.family == "deepseek":
        options.update({"csa_ratio": "CSA压缩比", "hca_ratio": "HCA压缩比", "sliding_window": "SWA窗口"})
    if spec.kda_layers:
        options.update({"kda_layers": "KDA层数", "kda_head_dim": "KDA状态头维", "recurrent_state": "KDA状态存储字节"})
    return options


def moe_scan_options(spec) -> dict[str, str]:
    options = {
        "expert_count": "专家池规模",
        "experts_per_token": "每token TopK",
        "shared_experts": "共享专家数",
        "expert_intermediate": "专家中间维",
        "expert_hidden": "专家输入维度（Kimi为LatentMoE潜空间维）",
        "expert_weight": "路由专家权重字节",
    }
    return options


def scan_values(spec, precision, knob: str) -> list[float | int]:
    if knob == "context":
        return [32768, 131072, 262144, 1048576, 2097152]
    if knob in {"kv", "indexer", "recurrent_state", "expert_weight"}:
        return [0.5, 1.0, 2.0]
    base_value = int(getattr(spec, knob))
    values = sorted({max(1, round(base_value * factor)) for factor in (0.25, 0.5, 1.0, 2.0, 4.0)})
    if knob in {"indexer_layers", "kda_layers", "csa_layers"}:
        values = [value for value in values if value <= spec.num_layers]
    if knob == "expert_count":
        values = [value for value in values if value >= spec.experts_per_token]
    if knob == "experts_per_token":
        values = [value for value in values if value <= spec.expert_count]
    return values


def show_driver_notes(spec) -> None:
    st.caption(f"当前模型：{spec.display_name}；现有Attention因素：{'；'.join(attention_drivers(spec))}。MoE因素：{'；'.join(moe_drivers(spec))}。")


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
    st.subheader("参数化演进：按技术路线分析 Attention 与 MoE")
    st.info("以下是当前基准上的自定义情景，不是厂商未来预测。结构级变化（CED、Loop Transformer）另见“架构演进”页签。")
    if not selected:
        st.info("请先在左侧选择模型")
        return
    model_key = st.selectbox("分析模型", selected, format_func=lambda key: MODELS[key].display_name, key="evolution_lab_model")
    spec = MODELS[model_key]
    precision = precision_for_model(spec, precision_name)
    show_driver_notes(spec)

    st.markdown("### 一、Attention：稀疏、线性、压缩与跨层信息流")
    show_route_cards(ATTENTION_ROUTES, spec)
    st.markdown("#### Attention 参数化情景")
    att_controls = st.columns(4)
    topk = att_controls[0].number_input("稀疏 TopK", min_value=0, max_value=16384, value=spec.index_topk, step=128, key="evo_topk") if spec.index_topk else 0
    index_label = "GLM独立索引计算层数（IndexShare）" if spec.family == "glm" else "Kimi DSA索引计算层数"
    index_layers = att_controls[1].number_input(index_label, min_value=0, max_value=spec.num_layers, value=spec.indexer_layers, step=1, key="evo_idx_layers") if spec.indexer_layers and spec.family in {"glm", "kimi"} else 0
    kv_bytes = att_controls[2].selectbox("KV 字节", [0.5, 1.0, 2.0], index=[0.5, 1.0, 2.0].index(precision.kv), key="evo_kv_bytes")
    scenario_context = att_controls[3].selectbox("情景上下文", [32768, 131072, 262144, 1048576, 2097152], index=1 if context == 131072 else 2, format_func=context_label, key="evo_context")
    att_updates = {"kv": kv_bytes}
    if spec.index_topk:
        att_updates["index_topk"] = int(topk)
    if spec.indexer_layers and spec.family in {"glm", "kimi"}:
        att_updates["indexer_layers"] = int(index_layers)
    if spec.family == "deepseek":
        compression = st.columns(4)
        att_updates["csa_layers"] = compression[0].number_input("CSA压缩索引层数", min_value=0, max_value=spec.num_layers, value=spec.csa_layers, step=1, key="evo_csa_layers")
        att_updates["csa_ratio"] = compression[1].number_input("CSA 压缩比", min_value=1, max_value=256, value=spec.csa_ratio, key="evo_csa_ratio")
        att_updates["hca_ratio"] = compression[2].number_input("HCA 压缩比", min_value=1, max_value=512, value=spec.hca_ratio, key="evo_hca_ratio")
        att_updates["sliding_window"] = compression[3].number_input("SWA 窗口", min_value=0, max_value=65536, value=spec.sliding_window, step=128, key="evo_swa")
    if spec.kda_layers:
        st.markdown("#### KDA 专属敏感性：固定状态，不随上下文 S 增长")
        kda_controls = st.columns(3)
        att_updates["kda_layers"] = kda_controls[0].number_input("KDA层数（结构情景）", min_value=0, max_value=spec.num_layers, value=spec.kda_layers, step=1, key="evo_kda_layers")
        att_updates["kda_head_dim"] = kda_controls[1].number_input("KDA状态头维", min_value=16, max_value=512, value=spec.kda_head_dim, step=16, key="evo_kda_head_dim")
        att_updates["recurrent_state"] = kda_controls[2].selectbox("KDA状态字节", [0.5, 1.0, 2.0], index=[0.5, 1.0, 2.0].index(precision.recurrent_state), key="evo_kda_state")
        from workload import workload_frame
        kda_frame = workload_frame(spec, precision, batch_size, context)
        kda_frame = kda_frame[kda_frame["stage"].str.startswith("KDA")]
        kda_summary = {
            "stage": "KDA合计（当前基准）",
            "flops_g": kda_frame["flops_g"].sum(),
            "weight_gb": kda_frame["weight_gb"].sum(),
            "cache_read_gb": kda_frame["cache_read_gb"].sum(),
            "cache_write_gb": kda_frame["cache_write_gb"].sum(),
            "resident_gb": kda_frame["resident_gb"].sum(),
            "ai": kda_frame["flops_g"].sum() / (kda_frame["weight_gb"].sum() + kda_frame["cache_read_gb"].sum()),
        }
        st.dataframe(pd.DataFrame([kda_summary]), width="stretch", hide_index=True)
        st.caption("KDA 已纳入主计算：Q/K/V/G/O投影、α/β小投影、循环状态+短卷积、状态读写和固定驻留。其状态容量与S无关；是否可长期驻留片上SRAM属于后续部署/优化情景。")
    att_frame = compare_scenario(spec, precision, batch_size, context, att_updates, scenario_context, "Attention")
    show_comparison(att_frame, "Attention 基准 vs 自定义情景")

    st.markdown("### 二、MoE：路由、共享、潜空间、粒度与精度")
    show_route_cards(MOE_ROUTES, spec)
    st.markdown("#### MoE 参数化情景")
    st.caption("输入框是“自定义情景值”；下方显示基准→情景。基准几何保持不变，重算结果紧跟在参数区后。")
    moe_controls = st.columns(5)
    moe_updates = {
        "expert_count": moe_controls[0].number_input("情景专家总数", min_value=spec.experts_per_token, max_value=4096, value=spec.expert_count, step=16, key=f"evo_expert_count_{model_key}"),
        "experts_per_token": moe_controls[1].number_input("情景每 token TopK", min_value=1, max_value=128, value=spec.experts_per_token, step=1, key=f"evo_expert_topk_{model_key}"),
        "shared_experts": moe_controls[2].number_input("情景共享专家数", min_value=0, max_value=32, value=spec.shared_experts, step=1, key=f"evo_shared_experts_{model_key}"),
        "expert_intermediate": moe_controls[3].number_input("情景专家中间维", min_value=1, max_value=32768, value=spec.expert_intermediate, step=128, key=f"evo_expert_intermediate_{model_key}"),
        "expert_hidden": moe_controls[4].number_input("情景专家输入维度" if not spec.latent_moe else "情景LatentMoE潜空间维", min_value=1, max_value=32768, value=spec.expert_hidden, step=128, key=f"evo_expert_hidden_{model_key}"),
    }
    baseline_moe = compare_scenario(spec, precision, batch_size, context, {}, context, "MoE").iloc[0]
    scenario_moe = compare_scenario(spec, precision, batch_size, context, moe_updates, context, "MoE").iloc[1]
    st.markdown("**当前 MoE 情景变化**")
    for column, label, metric in zip(st.columns(4), ["计算量", "总访存量", "AI", "完整权重池"], ["flops_g", "traffic_gb", "ai", "static_weight_gb"], strict=True):
        column.metric(label, f"{scenario_moe[metric]:.2f}", f"{scenario_moe[f'{metric}_delta_pct']:+.1f}%")
    st.caption(f"基准→情景：专家中间维 {spec.expert_intermediate}→{moe_updates['expert_intermediate']}；专家输入/潜空间维 {spec.expert_hidden}→{moe_updates['expert_hidden']}。完整指标见下方对比表。")
    if spec.latent_moe:
        st.markdown("#### Kimi LatentMoE：潜空间投影与专家内部矩阵")
        st.markdown("""
- **专家潜空间维度 D**：路由专家内部的输入/输出维度，当前为 `expert_hidden`。
- **专家中间维 I**：专家 SwiGLU 的隐藏宽度，当前为 `expert_intermediate`。
- 单个路由专家的三个矩阵为 `gate_proj (I×D)`、`up_proj (I×D)`、`down_proj (D×I)`，参数量约为 `3×D×I`。
- 另有共享的 LatentMoE 上下投影：`hidden_size H → D → H`，参数量为 `2×H×D`，不属于单个专家内部矩阵。
""")
        from workload import workload_frame
        latent_frame = workload_frame(spec, precision, batch_size, context)
        latent_frame = latent_frame[latent_frame["stage"].str.contains("LatentMoE")]
        if not latent_frame.empty:
            st.dataframe(latent_frame[["stage", "layers", "flops_g", "weight_gb", "ai", "data_exchange"]], width="stretch", hide_index=True)
        st.caption("调潜空间维会同时影响专家内部矩阵与LatentMoE上下投影；GLM/DeepSeek没有该潜空间投影，只有专家输入维度。")
    moe_frame = compare_scenario(spec, precision, batch_size, context, moe_updates, context, "MoE")
    show_comparison(moe_frame, "MoE 基准 vs 自定义情景")

    st.markdown("### 三、连续参数敏感性：观察未来变化方向")
    scan_controls = st.columns([1.4, 1.4, 1.0])
    group = scan_controls[0].radio("观察范围", ["Attention", "MoE"], horizontal=True, key="evo_scan_group")
    knob_options = attention_scan_options(spec) if group == "Attention" else moe_scan_options(spec)
    knob_key = f"evo_scan_knob_{model_key}_{group}"
    if st.session_state.get(knob_key) not in knob_options:
        st.session_state[knob_key] = next(iter(knob_options))
    knob = scan_controls[1].selectbox("扫描参数", list(knob_options), format_func=lambda key: knob_options[key], key=knob_key)
    metric = scan_controls[2].radio("指标", ["flops_g", "traffic_gb", "resident_gb", "ai"], format_func=lambda key: METRICS[key][0], horizontal=True, key="evo_scan_metric")
    values = scan_values(spec, precision, knob)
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
""")
    st.caption("后续接入这些结构时，先补齐官方配置、公式和验证基准，再纳入同一网页。")
