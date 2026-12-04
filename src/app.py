"""Step 1: stage-level Decode workload visualization across model families."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from analysis import (
    compare_models,
    context_label,
    exchange_metrics,
    growth_scenarios,
    precision_comparison,
    scan_moe,
    scan_workload,
    summarize,
    summarize_groups,
)
from charts import (
    multi_model_heatmaps,
    line_by_model,
    attention_stage_curves,
    moe_activation_plot,
    moe_weight_plot,
    precision_chart,
    scenario_chart,
    scaling_small_multiples,
    stage_breakdown,
    storage_breakdown_by_type,
)
from model_catalog import NATIVE_PRECISION_OVERRIDES, MODELS, PRIMARY_MODELS, precision_for_model
from model_config import discover_custom_models
from stage_groups import coarse_stage_frame


PROJECT_DIR = Path(__file__).resolve().parents[1]
CUSTOM_MODELS, CUSTOM_PRECISIONS, CUSTOM_MODEL_ERRORS = discover_custom_models()
MODELS.update(CUSTOM_MODELS)
PRIMARY_MODELS = (*PRIMARY_MODELS, *CUSTOM_MODELS)
NATIVE_PRECISION_OVERRIDES.update(CUSTOM_PRECISIONS)
from charts import COLORS

CUSTOM_COLOR_PALETTE = ("#317A8A", "#A65D85", "#4F7B5B", "#8E6C3F", "#556B9A", "#966B53")
for index, key in enumerate(CUSTOM_MODELS):
    COLORS.setdefault(key, CUSTOM_COLOR_PALETTE[index % len(CUSTOM_COLOR_PALETTE)])
MODEL_LABELS = {
    "glm": "GLM-5.2/5.3",
    "kimi": "Kimi K3.1 Pro",
    "deepseek": "DeepSeek V4 Pro",
    "kimi_dense": "Kimi-K3",
}
MODEL_LABELS.update({key: spec.display_name for key, spec in CUSTOM_MODELS.items()})
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
CONTEXTS = (32768, 65536, 131072, 262144, 524288, 1048576)
PRECISION_LABELS = {
    "native_w4": "各模型原生 W4 / KV8 研究场景",
    "w8kv8": "统一结构对照：W8 / KV8",
    "bf16": "高精度对照：BF16",
}
METRICS = {
    "flops_g": ("计算量", "GFLOPs/step"),
    "traffic_gb": ("总访存量", "GB/step"),
    "weight_gb": ("权重读取", "GB/step"),
    "cache_read_gb": ("KV Cache / 线性Attention状态读取", "GB/step"),
    "ai": ("算术强度", "FLOPs/Byte"),
    "resident_gb": ("历史缓存/状态驻留", "GB"),
}
APP_CSS = """
<style>
.block-container {padding-top: .65rem; padding-bottom: 1rem; max-width: 1680px;}
[data-testid="stMetric"] {background: #F6F9FB; border: 1px solid #E1E8ED; padding: .30rem .45rem; border-radius: .25rem; min-height: 4.35rem;}
[data-testid="stMetricLabel"] {font-size: .72rem; line-height: 1.15; min-height: 1.65em; display: flex; align-items: flex-end;}
[data-testid="stMetricValue"] {font-size: 1.16rem; line-height: 1.35; font-variant-numeric: tabular-nums;}
[data-testid="stMetric"] > div {width: 100%;}
[data-testid="stCaption"] {overflow-wrap: anywhere; word-break: normal;}
[data-testid="stPlotlyChart"] {position: relative; z-index: 1; margin-top: .20rem; margin-bottom: .75rem;}
[data-testid="stPlotlyChart"] > div {overflow: visible !important;}
[data-testid="stCaption"] {line-height: 1.25;}
h1 {font-size: 1.60rem !important; margin: 0 0 .05rem 0 !important; padding: 0 !important;}
h2 {font-size: 1.18rem !important; margin: .35rem 0 .20rem 0 !important; padding: 0 !important;}
h3 {font-size: 1.00rem !important; margin: .20rem 0 .12rem 0 !important;}
h4 {font-size: .96rem !important; margin: .22rem 0 .10rem 0 !important;}
p {margin-bottom: .35rem;}
.small-note {font-size: .79rem; color: #566571; line-height: 1.35;}
[data-testid="stVerticalBlockBorderWrapper"] {padding: .30rem .50rem !important;}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {gap: .25rem !important;}
[data-testid="stHorizontalBlock"] {gap: .50rem !important;}
[data-testid="stDataFrame"] {margin-bottom: .25rem;}
[data-testid="stExpander"] {margin-top: .15rem;}
[data-testid="stExpander"] summary {padding-top: .30rem; padding-bottom: .30rem;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: .65rem;}
[data-testid="stTabs"] [data-baseweb="tab"] {padding: .35rem .55rem;}
[data-testid="stWidgetLabel"] {margin-bottom: .1rem;}
[data-testid="stSlider"] {margin-bottom: .15rem;}
[data-testid="stAlert"] {padding: .45rem .65rem;}
</style>
"""


def default_model_keys(selected: list[str]) -> list[str]:
    """Default to current sparse-attention baselines, keeping K3 opt-in."""
    current = [key for key in selected if key != "kimi_dense"]
    return current or selected


def model_color_chips() -> None:
    st.markdown(
        '<div class="small-note"><b>范围</b>　GLM-5.2/5.3 · Kimi K3.1 Pro / K3 · DeepSeek V4 Pro　|　'
        'GB=10⁹B，S=历史上下文；基础 Decode 不含 MTP/DSpark、视觉和草稿层。</div>',
        unsafe_allow_html=True,
    )


def sidebar() -> tuple[list[str], str, int, int]:
    st.sidebar.subheader("分析场景")
    if CUSTOM_MODEL_ERRORS:
        with st.sidebar.expander("模型配置需修正", expanded=True):
            for error in CUSTOM_MODEL_ERRORS:
                st.error(error)
    if CUSTOM_MODELS:
        st.sidebar.success(f"已加载 {len(CUSTOM_MODELS)} 个自定义模型")
    default_labels = [MODELS[key].display_name for key in default_model_keys(list(PRIMARY_MODELS))]
    if "model_selection" not in st.session_state:
        st.session_state["model_selection"] = default_labels
    selected_labels = st.sidebar.multiselect(
        "模型",
        [MODELS[key].display_name for key in PRIMARY_MODELS],
        key="model_selection",
    )
    selected = [key for key in PRIMARY_MODELS if MODELS[key].display_name in selected_labels]
    if not selected:
        st.warning("请至少选择一个模型")
        st.stop()
    precision = st.sidebar.radio("权重/缓存精度场景", list(PRECISION_LABELS), format_func=lambda key: PRECISION_LABELS[key], index=0)
    batch_size = st.sidebar.select_slider("Batch size（整批一次同步 Decode）", BATCH_SIZES, value=1)
    context = st.sidebar.select_slider("历史上下文 tokens", CONTEXTS, value=131072, format_func=context_label)
    st.sidebar.markdown("---")
    st.sidebar.caption("BS=1 是统一基准；修改 BS/S 会重算全部 stage。上下文范围可扩展，但当前表格验证锚点为 32K～1M。")
    st.sidebar.caption("主口径：理想融合、片上驻留下界；索引临时量另列敏感性，不等同于实测 HBM 流量。")
    return selected, precision, batch_size, context


def stage_table(frame: pd.DataFrame, key_prefix: str, initial_group: str | None = None) -> None:
    """Filter by model, then show fused operator groups or detailed stages."""
    columns = st.columns([1.35, 1.15, 2.5])
    model_options = list(frame["model_key"].drop_duplicates())
    selected_model = columns[0].selectbox(
        "表格模型",
        model_options,
        format_func=lambda key: MODELS[key].display_name,
        key=f"{key_prefix}_model",
    )
    detail = columns[1].radio(
        "粒度",
        ["合并大算子", "细分 stage"],
        horizontal=True,
        key=f"{key_prefix}_granularity",
    )
    subset = frame[frame["model_key"] == selected_model]
    columns[2].caption("大算子组汇总；AI 按汇总 FLOPs/Bytes 重算。")
    if detail == "合并大算子":
        grouped = coarse_stage_frame(subset)
        if initial_group:
            grouped = grouped[grouped["group"] == initial_group]
        display = grouped[["coarse_stage", "flops_g", "weight_gb", "cache_read_gb", "cache_write_gb", "resident_gb", "ai", "detail_count", "detail_stages"]].copy()
        display = display.rename(columns={"coarse_stage": "大算子组", "detail_count": "含细项", "detail_stages": "包含的细分 stage"})
    else:
        if initial_group:
            subset = subset[subset["group"] == initial_group]
        display = subset[["stage", "flops_g", "weight_gb", "cache_read_gb", "cache_write_gb", "resident_gb", "ai", "confidence", "source_cell"]].copy()
        display = display.rename(columns={"stage": "细分 stage", "confidence": "证据类型", "source_cell": "来源"})
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        height=min(470, 42 + len(display) * 35),
        column_config={
            "flops_g": st.column_config.NumberColumn("GFLOPs/step", format="%.3f"),
            "weight_gb": st.column_config.NumberColumn("权重 GB/step", format="%.4f"),
            "cache_read_gb": st.column_config.NumberColumn("读取 GB/step", format="%.4f"),
            "cache_write_gb": st.column_config.NumberColumn("写入 GB/step", format="%.6f"),
            "resident_gb": st.column_config.NumberColumn("驻留 GB", format="%.4f"),
            "ai": st.column_config.NumberColumn("AI (FLOPs/B)", format="%.2f"),
        },
    )


def render_overview(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("模型总览：阶段画像优先于单一综合 AI")
    st.caption(f"当前场景：BS={batch_size}，S={context:,}，{PRECISION_LABELS[precision_name]}。柱图随全局场景联动。")
    frame, totals = compare_models(selected, precision_name, batch_size, context)
    for start in range(0, len(totals), 4):
        cards = st.columns(min(4, len(totals) - start))
        for column, (_, row) in zip(cards, totals.iloc[start:start + len(cards)].iterrows(), strict=True):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{row['model']}**")
                    st.caption(row["architecture"])
                    metrics = st.columns(2)
                    metrics[0].metric("计算 (GF)", f"{row['flops_g']:.1f}")
                    metrics[1].metric("总访存 (GB)", f"{row['traffic_gb']:.2f}")
                    metrics[0].metric("权重 (GB)", f"{row['weight_gb']:.2f}")
                    metrics[1].metric("驻留 (GB)", f"{row['resident_gb']:.2f}")
                    st.caption(f"AI {row['ai']:.2f} · GEMM {row['gemm_active_params_b']:.2f}B")
                    st.caption(f"核计算 {row['context_flops_g']:.1f} GF · 权重池 {row['static_weight_gb']:.1f} GB")
    if batch_size != 1:
        st.info("当前为非 BS=1 场景。请把左侧 BS 调回 1 查看统一基准；此处保留联动，便于观察批量效应。")
    st.markdown("#### 各阶段主存储流量与计算量")
    metric = st.radio("总览分解指标", ["traffic_gb", "flops_g", "weight_gb", "cache_read_gb"], format_func=lambda key: f"{METRICS[key][0]}（{METRICS[key][1]}）", horizontal=True, key="overview_metric")
    if metric == "cache_read_gb":
        st.plotly_chart(storage_breakdown_by_type(frame, "按数据类型分解：Attention 权重 vs KV/状态读取", selected), width="stretch")
    else:
        st.plotly_chart(stage_breakdown(frame, metric, f"{METRICS[metric][0]}按阶段分解", METRICS[metric][1], selected), width="stretch")
    st.caption("口径：主存储流量中 Attention = Attention权重 + KV/Indexer/KDA读取；权重读取仅含权重。KV/状态读取不含新增KV写入。配色固定：Attention蓝、MoE紫、Dense/LM灰、KV/状态橙。")
    st.markdown("#### 关键含义")
    cols = st.columns(len(selected))
    briefs = {
        "glm": "索引扫描随 S 增长；主 KV 读取受 TopK 截断；IndexShare 影响缓存。",
        "kimi": "KDA 固定状态每步读写；24 层 DSA 扫描构成长上下文主要增量。",
        "deepseek": "CSA/HCA 压缩改变容量与历史读取；Hash 路由去重为近似。",
        "kimi_dense": "上一代稠密 MLA 对照：24 层全长注意力随 S 增长。",
    }
    briefs.update({key: spec.role for key, spec in CUSTOM_MODELS.items()})
    for col, key in zip(cols, selected, strict=True):
        with col:
            st.markdown(f"**{MODELS[key].display_name}**")
            st.caption(briefs[key])
    with st.expander("Stage 数值表：按模型筛选 / 合并大算子或展开细项", expanded=True):
        stage_table(frame, "overview")


def render_attention(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("Attention：随上下文与 BS 的变化")
    frame, _ = compare_models(selected, precision_name, batch_size, context)
    metric = st.radio("Attention 指标", ["flops_g", "traffic_gb", "cache_read_gb", "ai"], format_func=lambda key: METRICS[key][0], horizontal=True, key="attention_metric")
    scans = scan_workload_many(selected, precision_name, batch_size, context)
    batch_scans = scan_batch_many(selected, precision_name, context)
    st.markdown(f"#### 随 BS 变化：当前 S={context_label(context)}")
    bs_models = st.multiselect(
        "BS曲线包含模型",
        selected,
        default=default_model_keys(selected),
        format_func=lambda key: MODELS[key].display_name,
        key="attention_bs_models",
    )
    bs_log_y = st.radio("BS曲线Y轴", ["线性", "对数"], horizontal=True, key="attention_bs_log_y") == "对数"
    bs_data = batch_scans[
        batch_scans["model_key"].isin(bs_models)
        & (batch_scans["group"] == "Attention")
    ]
    st.caption("本图仅显示Attention大类，按模型比较；MoE的BS分析请使用MoE页。Attention权重与KV/Indexer/KDA读取可通过上方指标切换区分。")
    if not bs_models:
        st.info("请至少选择一个模型，才能绘制BS曲线。")
    else:
        st.plotly_chart(
            line_by_model(
                bs_data,
                "batch_size",
                metric,
                f"Attention {METRICS[metric][0]}随 BS 变化（S={context_label(context)}）",
                METRICS[metric][1],
                color="model_key",
                log_y=bs_log_y,
            ),
            width="stretch",
        )
    st.markdown("#### 随上下文变化：跨模型合并曲线")
    controls = st.columns([2.4, 1.0])
    overlay_models = controls[0].multiselect(
        "本图包含模型（仅影响合并图）",
        selected,
        default=default_model_keys(selected),
        format_func=lambda key: MODELS[key].display_name,
        key="attention_overlay_models",
    )
    log_y = controls[1].radio("Y轴", ["线性", "对数"], horizontal=True, key="attention_log_y") == "对数"
    if not overlay_models:
        st.info("请至少选择一个模型，才能绘制合并曲线。")
    else:
        st.caption(f"曲线按左侧 BS={batch_size} 重算；X轴为固定上下文档位（非等距时间轴），悬停显示精确 token 数。K3长上下文数值较大时，可关闭K3或切换对数Y轴。")
        st.plotly_chart(
            attention_stage_curves(
                scans,
                metric,
                f"Attention {METRICS[metric][0]}随上下文变化（BS={batch_size}）",
                METRICS[metric][1],
                "Attention",
                overlay_models,
                log_y=log_y,
            ),
            width="stretch",
        )
    with st.expander("查看分模型、分阶段曲线", expanded=False):
        st.plotly_chart(scaling_small_multiples(scans, metric, f"分模型 {METRICS[metric][0]}（BS={batch_size}）", METRICS[metric][1], selected), width="stretch")
    st.markdown("#### BS × 上下文二维热力图：多模型并列")
    heat_controls = st.columns([2.2, 1.1, 1.3])
    if "attention_heatmap_models" not in st.session_state:
        st.session_state["attention_heatmap_models"] = heatmap_model_default(selected)
    heat_models = heat_controls[0].multiselect("热力图模型", selected, format_func=lambda key: MODELS[key].display_name, key="attention_heatmap_models")
    heat_metric = heat_controls[1].selectbox("热力图指标", ["flops_g", "traffic_gb", "cache_read_gb", "resident_gb", "ai"], format_func=lambda key: METRICS[key][0], key="attention_heatmap_metric")
    shared_scale = heat_controls[2].radio("色标", ["统一色标", "各模型独立"], horizontal=False, key="attention_heatmap_scale") == "统一色标"
    if heat_models:
        heat_scans = [scan_workload(MODELS[key], precision_for_model(MODELS[key], precision_name), BATCH_SIZES, CONTEXTS) for key in heat_models]
        heat = pd.concat(heat_scans, ignore_index=True)
        heat = heat[heat["group"] == "Attention"]
        st.plotly_chart(multi_model_heatmaps(heat, heat_metric, f"Attention {METRICS[heat_metric][0]}（{METRICS[heat_metric][1]}）", heat_models, shared_color_scale=shared_scale), width="stretch")
        st.caption("AI曲线与热力图共用同一份扫描数据，颜色越深表示AI越大。默认不含Kimi-K3（稠密MLA对照）。驻留是本step开始前保留的历史KV/Indexer/KDA容量，不是读取量；AI=FLOPs/(权重读取+状态读取)，不含新增KV写入。")
    else:
        st.info("请至少选择一个模型，才能绘制二维热力图。")
    st.markdown("#### Attention 大算子组：按模型筛选")
    table_model = st.selectbox("数值表模型", selected, format_func=lambda key: MODELS[key].display_name, key="attention_table_model")
    stage_table(frame[frame["model_key"] == table_model], "attention_detail", "Attention")
    st.info("普通 Attention 中间激活默认按融合/片上驻留处理；索引扫描的缓存读取与可选临时量是不同项目，不能重复计数。")


def scan_workload_many(selected: list[str], precision_name: str, batch_size: int, context: int) -> pd.DataFrame:
    frames = [scan_workload(MODELS[key], precision_for_model(MODELS[key], precision_name), [batch_size], CONTEXTS) for key in selected]
    return pd.concat(frames, ignore_index=True)


def heatmap_model_default(selected: list[str]) -> list[str]:
    """Exclude the dense-MLA legacy comparison by default, with a safe fallback."""
    candidates = [key for key in selected if key != "kimi_dense"]
    return candidates or selected


def scan_batch_many(selected: list[str], precision_name: str, context: int) -> pd.DataFrame:
    frames = [scan_workload(MODELS[key], precision_for_model(MODELS[key], precision_name), BATCH_SIZES, [context]) for key in selected]
    return pd.concat(frames, ignore_index=True)


def render_moe(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("MoE：专家权重去重与路由扇出")
    scans = [scan_moe(MODELS[key], precision_for_model(MODELS[key], precision_name), BATCH_SIZES, context) for key in selected]
    scan = pd.concat(scans, ignore_index=True)
    st.markdown("#### 独立专家数与权重读取")
    st.plotly_chart(moe_activation_plot(scan, "每层独立路由专家数：随 BS 增加并逐渐饱和"), width="stretch")
    st.plotly_chart(moe_weight_plot(scan, "独立路由专家权重读取：随 BS 次线性增长"), width="stretch")
    st.markdown("#### 路由专家计算量与算术强度")
    moe_metric = st.radio(
        "计算指标",
        ["expert_flops_g", "expert_ai"],
        format_func=lambda key: "路由专家计算量（GFLOPs/step）" if key == "expert_flops_g" else "路由专家 AI（FLOPs/Byte）",
        horizontal=True,
        key="moe_compute_metric",
    )
    st.plotly_chart(
        line_by_model(
            scan,
            "batch_size",
            moe_metric,
            "路由专家计算量随 BS 增长" if moe_metric == "expert_flops_g" else "路由专家 AI：计算量 ÷ 独立专家权重读取",
            "GFLOPs/step" if moe_metric == "expert_flops_g" else "FLOPs/Byte",
            numeric_x=moe_metric == "expert_flops_g",
        ),
        width="stretch",
    )
    st.caption("路由专家 FLOPs 随 BS×TopK 严格线性增长；权重读取按独立专家去重，因此 AI 非线性。计算量图使用真实BS数值轴，其他曲线使用档位轴。")
    st.caption("独立均匀路由的期望 E_unique = E × [1 − (1 − TopK/E)^BS]；真实路由可能更集中或更倾斜。X轴为实际BS档位，非等距时间轴。")
    selected_model = st.selectbox("查看模型路由明细", selected, format_func=lambda key: MODELS[key].display_name, key="moe_model")
    spec = MODELS[selected_model]
    current = scan[(scan["model_key"] == selected_model) & (scan["batch_size"] == batch_size)].iloc[0]
    cols = st.columns(4)
    cols[0].metric("每 token 路由专家", spec.experts_per_token)
    cols[1].metric("每层独立专家", f"{current['active_experts']:.1f}")
    cols[2].metric("Token-Expert 对/层", f"{current['token_expert_pairs']:.0f}")
    cols[3].metric("平均 token/专家", f"{current['replication_factor']:.2f}")
    frame, _ = compare_models([selected_model], precision_name, batch_size, context)
    moe = frame[frame["group"] == "MoE"]
    st.dataframe(moe[["stage", "layers", "flops_g", "weight_gb", "ai", "data_exchange"]], width="stretch", hide_index=True)
    if selected_model == "deepseek":
        st.warning("DeepSeek 前3层 Hash-MoE 与后58层 Learned Router 不同；统一去重公式是近似，尤其大 BS 时需真实路由直方图校准。")


def render_capacity_exchange(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("容量与系统内数据交换")
    st.info("当前把整个 Decode 实例视为一个紧耦合系统。这里展示模型隐含的共享、路由扇出、状态读写及映射所需输入；物理 TP/EP/PP、链路流量和时延留待后续系统分解，network_bytes = N/A，而不是 0。")
    rows = []
    for key in selected:
        exchange = exchange_metrics(MODELS[key], precision_for_model(MODELS[key], precision_name), batch_size, context)
        exchange.insert(0, "model", MODELS[key].display_name)
        rows.append(exchange)
    data = pd.concat(rows, ignore_index=True)
    st.dataframe(data, width="stretch", hide_index=True, column_config={"model": "模型", "metric": "指标", "value": st.column_config.NumberColumn("数值", format="%.4f"), "unit": "单位", "scope": "解释与边界", "stage": "Stage"})
    st.markdown("#### 缓存/状态驻留：容量不是每步读取")
    scan = pd.concat([scan_workload(MODELS[key], precision_for_model(MODELS[key], precision_name), BATCH_SIZES, [context]) for key in selected], ignore_index=True)
    scan = scan.groupby(["model_key", "model", "batch_size", "context"], as_index=False)["resident_gb"].sum()
    st.plotly_chart(line_by_model(scan, "batch_size", "resident_gb", "缓存/状态驻留随 BS 变化", "GB"), width="stretch")
    st.markdown("#### 从逻辑负载到后续系统映射需要补充")
    st.markdown("""
| 当前模型层已知 | 后续才能确定的网络/系统指标 |
|---|---|
| 每阶段计算、权重与缓存访问、固定状态 | 权重/缓存驻留位置、单副本芯片数 |
| Token-Expert 对、专家去重和共享机会 | EP dispatch/combine 的实际链路载荷 |
| Indexer 扫描、TopK Gather 和压缩历史 | TopK 归并、CP/DCP、TP 集合通信 |
| 单步新增 KV 与 KDA 状态更新 | 片上 SRAM / HBM / 远端显存分配 |
| 完整权重池与每步实际读取 | 复制因子、并行效率、网络时延与重叠 |
""")
    st.caption("不能用每层通信 μs 反推唯一字节数；也不能把 HBM 权重/KV读取改名为网络通信量。")


def render_evolution(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("演进情景：结构变化与精度敏感性")
    st.markdown("**结构对照**：Kimi K3 的稠密 Gated MLA → K3.1 Pro 的 Gated DSA；GLM-5.2/5.3 模型结构相同。GLM/Kimi 以 MLA/DSA 索引稀疏为主，DeepSeek 采用 SWA + 压缩块历史，属于不同的长上下文成本优化路径。以下是情景分析，不是未发布模型的事实预测。")
    dense_frame, dense_totals = compare_models(["kimi_dense", "kimi"], precision_name, batch_size, context)
    cols = st.columns(2)
    for col, key in zip(cols, ("kimi_dense", "kimi"), strict=True):
        row = dense_totals[dense_totals["model_key"] == key].iloc[0]
        col.metric(MODELS[key].display_name, f"{row['traffic_gb']:.2f} GB/step", f"计算 {row['flops_g']:.1f} GF · 驻留 {row['resident_gb']:.2f} GB", delta_color="off")
    st.plotly_chart(stage_breakdown(dense_frame, "traffic_gb", "Kimi：稠密 MLA → DSA 的主存储流量对照", "GB/step", ["kimi_dense", "kimi"]), width="stretch")
    st.markdown("#### 参数化敏感性")
    selected_model = st.selectbox("选择模型", selected, format_func=lambda key: MODELS[key].display_name, key="scenario_model")
    scenario = growth_scenarios(MODELS[selected_model], precision_for_model(MODELS[selected_model], precision_name), context, batch_size)
    metric = st.radio("敏感性指标", ["traffic_gb", "flops_g", "resident_gb", "static_weight_gb"], format_func=lambda key: METRICS.get(key, (key, "GB"))[0], horizontal=True, key="scenario_metric")
    st.plotly_chart(scenario_chart(scenario, metric, f"{MODELS[selected_model].display_name}：{METRICS.get(metric, (metric, 'GB'))[0]}情景", "GFLOPs/step" if metric == "flops_g" else ("GB/step" if metric == "traffic_gb" else "GB")), width="stretch")
    st.markdown("#### 精度与片上融合边界")
    precision = precision_comparison(MODELS[selected_model], batch_size, context)
    st.plotly_chart(precision_chart(precision, f"{MODELS[selected_model].display_name}：权重/缓存精度影响"), width="stretch")
    st.dataframe(precision, width="stretch", hide_index=True)
    current = precision[precision["precision"] == precision_name].iloc[0]
    if current["optional_index_temp_gb"]:
        ratio = current["optional_index_temp_gb"] / current["traffic_gb"]
        st.warning(f"当前场景可选归约后索引临时量约 **{current['optional_index_temp_gb']:.4f} GB/step**，约为主流量的 **{ratio:.1%}**。这是未融合敏感性，不是默认 HBM 流量；逐头原始分数可能更大。")
    st.caption("未来演进旋钮建议：稀疏注意力/线性注意力、TopK与索引共享、权重和KV精度、MoE路由集中性、SRAM驻留与融合。不要只按总参数量外推。")


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def render_validation(selected: list[str], precision_name: str, batch_size: int, context: int) -> None:
    st.subheader("口径、来源与验证")
    st.markdown("#### 模型版本与证据边界")
    for key in selected:
        spec = MODELS[key]
        with st.container(border=True):
            st.markdown(f"**{spec.display_name}** — {spec.architecture}")
            st.markdown(f"- 角色：{spec.role}\n- 精度说明：{spec.official_precision_note}\n- 来源编号：`{spec.source_ids}`\n- [官方配置](%s)" % spec.official_config)
    st.markdown("#### 主计算口径")
    st.markdown("""
- 一次同步 Decode forward：每个请求产生一个 token；MAC=2 FLOPs；GB=10⁹B，GiB=2³⁰B。
- 主存储流量 = 权重读取 + KV/Indexer/KDA读取 + 新增KV写入。驻留是期初历史，不含当前新增1 token。
- 普通中间激活按理想融合、片上驻留下界处理；**不是实测HBM计数器**。
- 权重读取在逻辑单副本下按共享矩阵去重；MoE路由专家按独立均匀路由期望去重，真实直方图未计。
- KDA 固定状态含 recurrent + 短卷积，按每步一读一写；若可证明SRAM驻留，应作为优化情景而非默认既成事实。
- 量化 scale/metadata 按各工作簿格式；GLM/Kimi FP8 Indexer=132B，DeepSeek FP4 Indexer=64B。原生 W4/KV8 研究场景中，GLM/Kimi矩阵为FP4，DeepSeek Attention/共享为FP8、路由专家为FP4；不是所有模型官方发布格式。
- GEMM激活参数只统计矩阵参数（含KDA小权重），不包括Attention核心或KDA递推FLOPs；完整权重池另含全量专家池与整张Embedding。
""")
    st.markdown("#### 已识别的工作簿差异")
    issues = pd.DataFrame([
        {"主题": "GLM MoE", "发现": "S003 BS=1 H3按O3=8读取路由专家，漏算1个共享专家；与注释及B89不一致。", "处理": "按B89/结构复算，补齐共享专家，不照抄H3。"},
        {"主题": "Kimi 版本", "发现": "S005默认K3稠密MLA；S006才是K3.1 DSA。", "处理": "K3.1主基准，K3仅结构对照，不拼接总数。"},
        {"主题": "Kimi Dense FFN", "发现": "S006为27648，S005与官方配置为33792。", "处理": "采用S005+官方33792，披露与旧Roofline差异。"},
        {"主题": "Kimi KDA系数", "发现": "S006递推近似为6×96×128²，S005用7×并含短卷积。", "处理": "采用较新S005的7×+短卷积近似，标注估算。"},
        {"主题": "DeepSeek 精度", "发现": "官方expert_dtype=fp8；研究表格有FP4专家场景。", "处理": "W8/W4分开展示，不把研究假设当发布事实。"},
        {"主题": "激活临时量", "发现": "L=0代表理想融合而非临时量不存在；原始逐头矩阵未建账。", "处理": "主口径不计普通激活，另列归约后临时量敏感性。"},
        {"主题": "通信", "发现": "每层通信μs或特定并行场景的通信量不等于模型固有网络字节。", "处理": "紧耦合单系统页标N/A；保留路由扇出和状态共享输入。"},
    ])
    st.dataframe(issues, width="stretch", hide_index=True)
    st.markdown("#### 来源台账")
    sources = read_csv_if_exists(PROJECT_DIR / "sources.csv")
    if not sources.empty:
        st.dataframe(sources, width="stretch", hide_index=True)
    st.markdown("#### 本轮未建模")
    st.markdown("Prefill/TTFT、MTP/DSpark、视觉编码器、真实路由直方图、完整kernel融合/激活驻留、量化全部metadata、物理TP/EP/PP、网络拓扑与时延、Rack成本及SLA。后续按阶段加入，不从Decode负载直接外推。")


def main() -> None:
    st.set_page_config(page_title="模型负载画像 | Inference Roofline Lab", layout="wide", initial_sidebar_state="expanded")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.title("模型负载画像：存、算与系统内数据交换")
    st.caption("Step 1 · GLM / Kimi / DeepSeek · Decode stage 级动态研究原型")
    model_color_chips()
    selected, precision_name, batch_size, context = sidebar()
    tabs = st.tabs(["总览", "Attention", "MoE", "容量与数据交换", "参数化演进", "架构演进", "口径与验证"])
    with tabs[0]:
        render_overview(selected, precision_name, batch_size, context)
    with tabs[1]:
        render_attention(selected, precision_name, batch_size, context)
    with tabs[2]:
        render_moe(selected, precision_name, batch_size, context)
    with tabs[3]:
        render_capacity_exchange(selected, precision_name, batch_size, context)
    with tabs[4]:
        from evolution_ui import render_evolution_lab
        render_evolution_lab(selected, precision_name, batch_size, context)
    with tabs[5]:
        from evolution_ui import render_architecture_evolution
        render_architecture_evolution(selected, precision_name, batch_size, context)
    with tabs[6]:
        render_validation(selected, precision_name, batch_size, context)


if __name__ == "__main__":
    main()
