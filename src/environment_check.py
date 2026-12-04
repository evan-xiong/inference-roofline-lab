"""Reproducible environment checks, without user models or chip assumptions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st
import xlsxwriter
import yaml


def make_smoke_figure() -> go.Figure:
    """Build a synthetic figure to test plotting, not a model prediction."""
    arithmetic_intensity = np.array([1.0, 4.0, 16.0], dtype=np.float64)
    attainable_tflops = np.minimum(arithmetic_intensity * 1000.0, 2000.0)
    if not np.allclose(attainable_tflops, [1000.0, 2000.0, 2000.0]):
        raise AssertionError("Numerical smoke test failed")

    figure = go.Figure(
        go.Scatter(
            x=arithmetic_intensity,
            y=attainable_tflops,
            mode="lines+markers",
        )
    )
    figure.update_layout(
        xaxis_title="Arithmetic intensity (FLOP/byte)",
        yaxis_title="Attainable performance (TFLOP/s)",
    )
    return figure


def check_environment() -> dict[str, Any]:
    """Check imports and plotting without reading or writing user inputs."""
    figure = make_smoke_figure()
    traces = figure.to_plotly_json()["data"]
    if len(traces) != 1:
        raise AssertionError("Plotly serialization smoke test failed")

    # Plotly 7 serializes NumPy arrays as typed base64 values by default.
    x_values = traces[0]["x"]
    if not (
        np.array_equal(x_values, np.array([1.0, 4.0, 16.0]))
        or (
            isinstance(x_values, dict)
            and x_values.get("dtype") == "f8"
            and bool(x_values.get("bdata"))
        )
    ):
        raise AssertionError("Plotly array encoding smoke test failed")

    return {
        "python": sys.version.split()[0],
        "packages": {
            "streamlit": st.__version__,
            "plotly": plotly.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "openpyxl": openpyxl.__version__,
            "xlsxwriter": xlsxwriter.__version__,
            "PyYAML": yaml.__version__,
        },
        "checks": {
            "imports": "passed",
            "numpy_arithmetic": "passed",
            "plotly_serialization": "passed",
        },
        "scope": "Environment only; no model results or user inputs.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional local JSON report path. Do not commit machine-specific reports.",
    )
    args = parser.parse_args()
    result = check_environment()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        result["checked_at"] = datetime.now(timezone.utc).isoformat()
        args.report.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
