"""Plotly views for Decode workload analysis; all charts use computed inputs."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import plotly.graph_objects as go
from math import ceil
from plotly.subplots import make_subplots


COLORS = {
    "glm": "#176B87",
    "kimi": "#775DA6",
    "deepseek": "#C36A2D",
    "kimi_dense": "#9298A0",
    "Attention": "#227C9D",
    "Attention 权重": "#227C9D",
    "Attention（权重 + KV/状态）": "#227C9D",
    "MoE": "#775DA6",
    "MoE 权重": "#775DA6",
    "Dense / LM": "#708090",
    "Dense / LM 权重": "#708090",
    "weight": "#227C9D",
    "cache": "#D38B34",
    "KV / Indexer / 状态读取": "#D38B34",
    "temporary": "#B04A5A",
}
GROUPS = ("Attention", "MoE", "Dense / LM")
MODEL_LABELS = {
    "glm": "GLM-5.2 / 5.3",
    "kimi": "Kimi-K3.1-Pro",
    "deepseek": "DeepSeek-V4-Pro",
    "kimi_dense": "Kimi-K3",
}


def base_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 17}},
        height=height,
        margin=dict(l=54, r=24, t=76, b=52),
        font=dict(family="Microsoft YaHei, Arial, sans-serif", size=12, color="#253746"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, xanchor="left"),
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E9EEF2", zeroline=False)
    return fig


def stage_breakdown(
    frame: pd.DataFrame,
    metric: str,
    title: str,
    y_title: str,
    model_order: Iterable[str],
    attention_label: str | None = None,
) -> go.Figure:
    fig = go.Figure()
    models = list(model_order)
    model_labels = [MODEL_LABELS.get(key, key) for key in models]
    for group in GROUPS:
        values = []
        for model in models:
            match = frame[(frame["model_key"] == model) & (frame["group"] == group)]
            values.append(float(match[metric].sum()))
        label = attention_label if group == "Attention" and attention_label else group
        if metric == "traffic_gb" and attention_label is None and group == "Attention":
            label = "Attention（权重 + KV/状态）"
        fig.add_bar(name=label, x=model_labels, y=values, marker_color=COLORS[group], customdata=[label] * len(models), hovertemplate="%{x}<br>%{customdata}: %{y:.3f}<extra></extra>")
    fig.update_layout(barmode="stack")
    return base_layout(fig, title)


def storage_breakdown_by_type(frame: pd.DataFrame, title: str, model_keys: Iterable[str]) -> go.Figure:
    """Separate attention weights from KV/index/recurrent-state reads."""
    categories = (
        ("Attention 权重", COLORS["Attention 权重"], lambda data: data[(data["group"] == "Attention")]["weight_gb"].sum()),
        ("KV / Indexer / 状态读取", COLORS["KV / Indexer / 状态读取"], lambda data: data[(data["group"] == "Attention")]["cache_read_gb"].sum()),
        ("MoE 权重", COLORS["MoE 权重"], lambda data: data[(data["group"] == "MoE")]["weight_gb"].sum()),
        ("Dense / LM 权重", COLORS["Dense / LM 权重"], lambda data: data[(data["group"] == "Dense / LM")]["weight_gb"].sum()),
    )
    fig = go.Figure()
    model_labels = [MODEL_LABELS.get(key, key) for key in model_keys]
    for name, color, aggregate in categories:
        values = [float(aggregate(frame[frame["model_key"] == key])) for key in model_keys]
        fig.add_bar(
            name=name,
            x=model_labels,
            y=values,
            marker_color=color,
            text=[f"{value:.3f}" for value in values],
            textposition="auto",
            hovertemplate=f"{name}<br>%{{x}}: %{{y:.4f}} GB/step<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="GB/step")
    return base_layout(fig, title, height=390)


def group_metric_comparison(grouped: pd.DataFrame, metric: str, title: str, y_title: str, model_order: Iterable[str]) -> go.Figure:
    fig = go.Figure()
    for model in model_order:
        data = grouped[grouped["model_key"] == model]
        label = data["model"].iloc[0]
        fig.add_bar(
            name=label,
            x=data["group"],
            y=data[metric],
            marker_color=COLORS.get(model, "#555555"),
            text=data[metric].map(lambda x: f"{x:.2f}"),
            textposition="auto",
            hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=y_title)
    return base_layout(fig, title)


def apply_batch_category_axis(fig: go.Figure, frame: pd.DataFrame) -> None:
    """Use explicit BS values instead of logarithmic 2..9 minor ticks."""
    batch_sizes = sorted(frame["batch_size"].unique())
    fig.update_xaxes(
        type="category",
        title="Batch size",
        categoryorder="array",
        categoryarray=batch_sizes,
        tickmode="array",
        tickvals=batch_sizes,
        ticktext=[str(value) for value in batch_sizes],
    )


def line_by_model(frame: pd.DataFrame, x: str, y: str, title: str, y_title: str, color: str = "model_key", log_y: bool = False, numeric_x: bool = False) -> go.Figure:
    fig = go.Figure()
    for key, data in frame.groupby(color, sort=False):
        data = data.sort_values(x)
        label = data["model"].iloc[0] if "model" in data and color == "model_key" else str(key)
        fig.add_trace(go.Scatter(
            x=data[x],
            y=data[y],
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS.get(key, "#555555"), width=2),
            marker=dict(size=7),
            customdata=data[["batch_size", "context"]].to_numpy() if {"batch_size", "context"}.issubset(data.columns) else None,
            hovertemplate=f"{label}<br>{x}=%{{x}}<br>{y}=%{{y:.3f}}<extra></extra>",
        ))
    if x == "batch_size" and numeric_x:
        batch_sizes = sorted(frame["batch_size"].unique())
        fig.update_xaxes(title="Batch size", type="linear", tickmode="array", tickvals=batch_sizes, ticktext=[str(value) for value in batch_sizes])
    elif x == "batch_size":
        apply_batch_category_axis(fig, frame)
    else:
        fig.update_xaxes(title=x, type="linear")
    fig.update_yaxes(title=y_title, type="log" if log_y else "linear", rangemode="tozero")
    return base_layout(fig, title)


def multi_model_heatmaps(
    frame: pd.DataFrame,
    metric: str,
    title: str,
    model_keys: Iterable[str],
    shared_color_scale: bool = True,
) -> go.Figure:
    """Compare models side by side on identical BS/context grids."""
    model_keys = list(model_keys)
    columns = 1 if len(model_keys) == 1 else 2
    rows = ceil(len(model_keys) / columns)
    height = max(520, rows * 470 + 110)
    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[MODEL_LABELS.get(key, key) for key in model_keys],
        vertical_spacing=0.13 if rows > 1 else 0.06,
        horizontal_spacing=0.10 if columns > 1 else 0.04,
        shared_xaxes=True,
    )
    z_min = float(frame[metric].min()) if shared_color_scale else None
    z_max = float(frame[metric].max()) if shared_color_scale else None
    for index, model_key in enumerate(model_keys):
        data = frame[frame["model_key"] == model_key]
        row = index // columns + 1
        column = index % columns + 1
        pivot = data.pivot_table(index="batch_size", columns="context", values=metric, aggfunc="sum").sort_index(ascending=True)
        fig.add_trace(
            go.Heatmap(
                x=[context_axis_label(value) for value in pivot.columns],
                y=[str(int(value)) for value in pivot.index],
                z=pivot.to_numpy(),
                zmin=z_min,
                zmax=z_max,
                colorscale="YlGnBu",
                colorbar={"title": "AI (FLOPs/B)" if metric == "ai" else metric, "len": 0.85, "y": 0.5},
                hovertemplate=f"{MODEL_LABELS.get(model_key, model_key)}<br>上下文=%{{x}}<br>BS=%{{y}}<br>{'AI' if metric == 'ai' else '值'}=%{{z:.4f}}{' FLOPs/B' if metric == 'ai' else ''}<extra></extra>",
                showscale=index == len(model_keys) - 1,
            ),
            row=row,
            col=column,
        )
        fig.update_yaxes(title="BS", row=row, col=column)
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            fig.update_xaxes(title="历史上下文", row=row, col=column)
    return base_layout(fig, title, height=height)


def batch_context_heatmap(frame: pd.DataFrame, metric: str, title: str, model_label: str) -> go.Figure:
    pivot = frame.pivot_table(index="batch_size", columns="context", values=metric, aggfunc="sum").sort_index(ascending=True)
    fig = go.Figure(go.Heatmap(
        x=[str(int(value)) for value in pivot.columns],
        y=[str(int(value)) for value in pivot.index],
        z=pivot.to_numpy(),
        colorscale="YlGnBu",
        colorbar={"title": metric},
        hovertemplate="上下文=%{x}<br>BS=%{y}<br>值=%{z:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="上下文 tokens")
    fig.update_yaxes(title="Batch size")
    return base_layout(fig, f"{model_label}：{title}", height=360)


def scaling_small_multiples(scan: pd.DataFrame, metric: str, title: str, y_title: str, model_keys: Iterable[str]) -> go.Figure:
    keys = list(model_keys)
    contexts = sorted(scan["context"].unique())
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[scan[scan["model_key"] == key]["model"].iloc[0] for key in keys], shared_yaxes=True)
    for index, key in enumerate(keys, start=1):
        data = scan[scan["model_key"] == key]
        for group in GROUPS:
            group_data = data[data["group"] == group]
            fig.add_trace(go.Scatter(x=group_data["context"], y=group_data[metric], mode="lines+markers", name=group, legendgroup=group, showlegend=index == 1, line=dict(color=COLORS[group], width=2), hovertemplate=f"{group}<br>S=%{{x}}<br>{metric}=%{{y:.3f}}<extra></extra>"), row=1, col=index)
        fig.update_xaxes(
            type="category",
            title="历史上下文",
            categoryorder="array",
            categoryarray=contexts,
            tickmode="array",
            tickvals=contexts,
            ticktext=[context_axis_label(value) for value in contexts],
            row=1,
            col=index,
        )
    fig.update_yaxes(title=y_title, row=1, col=1)
    return base_layout(fig, title, height=390)


def context_axis_label(value: int | float) -> str:
    """Readable fixed context ticks, avoiding 2..9 log-axis minor labels."""
    if value >= 1024 * 1024:
        return f"{value / (1024 * 1024):g}M"
    if value >= 1024:
        return f"{value / 1024:g}K"
    return f"{value:g}"


def attention_stage_curves(
    scan: pd.DataFrame,
    metric: str,
    title: str,
    y_title: str,
    stage_group: str,
    model_keys: Iterable[str],
    log_y: bool = False,
) -> go.Figure:
    """Overlay one metric for one stage across all selected models."""
    fig = go.Figure()
    for model_key in model_keys:
        data = scan[
            (scan["model_key"] == model_key)
            & (scan["group"] == stage_group)
        ].sort_values("context")
        if data.empty:
            continue
        label = data["model"].iloc[0]
        batch_sizes = sorted(data["batch_size"].unique())
        fig.add_trace(go.Scatter(
            x=data["context"],
            y=data[metric],
            mode="lines+markers",
            name=label,
            line=dict(color=COLORS.get(model_key, "#555555"), width=2),
            marker=dict(size=7),
            customdata=data[["batch_size", "context"]].to_numpy(),
            hovertemplate=(
                f"{label}<br>上下文=%{{x:,}} tokens"
                f"<br>{y_title}=%{{y:.4f}}"
                "<br>BS=%{customdata[0]}<extra></extra>"
            ),
        ))
        if batch_sizes:
            assert len(batch_sizes) == 1, "Combined curves require a single BS per scenario"
    contexts = sorted(scan["context"].unique()) if "context" in scan else []
    fig.update_xaxes(
        type="category",
        title="历史上下文",
        categoryorder="array",
        categoryarray=contexts,
        tickmode="array",
        tickvals=contexts,
        ticktext=[context_axis_label(value) for value in contexts],
    )
    fig.update_yaxes(title=y_title, type="log" if log_y else "linear", rangemode="tozero" if not log_y else None)
    return base_layout(fig, title, height=400)


def moe_activation_plot(scan: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    for key, data in scan.groupby("model_key", sort=False):
        data = data.sort_values("batch_size")
        fig.add_trace(go.Scatter(x=data["batch_size"], y=data["active_experts"], mode="lines+markers", name=data["model"].iloc[0], line=dict(color=COLORS.get(key, "#317A8A"), width=2), hovertemplate="BS=%{x}<br>独立专家=%{y:.1f}/层<extra></extra>"))
    apply_batch_category_axis(fig, scan)
    fig.update_yaxes(title="每层独立路由专家数", rangemode="tozero")
    return base_layout(fig, title)


def moe_weight_plot(scan: pd.DataFrame, title: str) -> go.Figure:
    return line_by_model(scan, "batch_size", "expert_weight_gb", title, "路由专家权重读取（GB/step）")


def precision_chart(frame: pd.DataFrame, title: str) -> go.Figure:
    labels = {"native_w4": "原生 W4 / KV8", "w8kv8": "统一 W8 / KV8", "bf16": "BF16"}
    fig = go.Figure()
    for metric, name, color in (("weight_gb", "权重读取", COLORS["weight"]), ("cache_read_gb", "缓存/状态读取", COLORS["cache"])):
        data = frame.copy()
        fig.add_bar(name=name, x=data["precision"].map(labels), y=data[metric], marker_color=color, hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}} GB/step<extra></extra>")
    fig.update_layout(barmode="group")
    return base_layout(fig, title)


def scenario_chart(frame: pd.DataFrame, metric: str, title: str, y_title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=frame["scenario"], y=frame[metric], marker_color="#357A8A", text=frame[metric].map(lambda value: f"{value:.2f}"), textposition="outside", hovertemplate="%{x}<br>%{y:.3f}<extra></extra>"))
    fig.update_yaxes(title=y_title, rangemode="tozero")
    return base_layout(fig, title, height=370)
