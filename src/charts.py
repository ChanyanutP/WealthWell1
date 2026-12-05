"""Plotly figure builders (reusable by Streamlit or another web frontend)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .wording import SECTOR_TAG

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated pair)
INK, INK2, GRID = "#0f172a", "#64748b", "#eef2f6"
FONT = "IBM Plex Sans Thai, Sarabun, sans-serif"
STATUS = {"within": "#0aac23", "near": "#fbb315", "over": "#dc3c3d"}
DIVERGING = [[0.0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1.0, "#b8292a"]]
SEQ_BLUE = [[0.0, "#cce3fd"], [0.5, "#519ced"], [1.0, "#0e3d7e"]]


def _layout(fig, title, height=380, **kw):
    fig.update_layout(title=dict(text=title, font=dict(color=INK, size=14)), height=height,
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK2, family=FONT),
                      margin=dict(l=10, r=10, t=60, b=10), hovermode="closest",
                      legend=dict(orientation="h", y=-0.12, yanchor="top", x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def weight_bar(w: pd.Series, title: str, color=BLUE) -> go.Figure:
    w = w.sort_values()
    fig = go.Figure(go.Bar(x=w.values, y=w.index, orientation="h", marker_color=color,
                           text=[f"{v:.0%}" for v in w.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(tickformat=".0%", range=[0, float(w.max()) * 1.18 if len(w) else 1])
    return _layout(fig, title, height=max(220, 32 * len(w) + 80))


def risk_vs_weight(rc: pd.DataFrame) -> go.Figure:
    d = rc.sort_values("pct_ccr")
    fig = go.Figure()
    fig.add_bar(y=d.index, x=d["weight"], orientation="h", name="สัดส่วนเงิน", marker_color=BLUE,
                hovertemplate="%{y} สัดส่วนเงิน %{x:.1%}<extra></extra>")
    fig.add_bar(y=d.index, x=d["pct_ccr"], orientation="h", name="สัดส่วนความเสี่ยง (%CCR)",
                marker_color=ORANGE, hovertemplate="%{y} สัดส่วนความเสี่ยง %{x:.1%}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(tickformat=".0%")
    return _layout(fig, "สัดส่วนเงิน เทียบ สัดส่วนความเสี่ยง", height=max(260, 46 * len(d) + 90))


def corr_heatmap(corr: pd.DataFrame, order: list[str], labels: dict | None = None,
                 title: str = "") -> go.Figure:
    c = corr.loc[order, order]
    yt = [f"{s} · {labels[s]}" if labels else s for s in order]
    fig = go.Figure(go.Heatmap(z=c.values, x=list(order), y=yt, zmin=-1, zmax=1, colorscale=DIVERGING,
                               xgap=2, ygap=2, colorbar=dict(title="ρ"),
                               hovertemplate="%{y} / %{x}<br>ρ = %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    n = len(order)
    if n <= 15:
        fig.update_traces(text=np.round(c.values, 2), texttemplate="%{text}", textfont=dict(size=10))
    fig.update_xaxes(tickangle=-45)
    return _layout(fig, title, height=max(380, 34 * n + 170))


def rolling_line(s: pd.Series, title: str, window_avg: float | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=BLUE, width=2),
                               name="Rolling", hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}<extra></extra>"))
    if window_avg is not None:
        fig.add_hline(y=window_avg, line=dict(color=INK2, dash="dash", width=1),
                      annotation_text=f"ค่าเฉลี่ยทั้ง window {window_avg:.2f}", annotation_font_color=INK2)
    fig.update_layout(hovermode="x unified")
    return _layout(fig, title, height=300)


def index_line(market: pd.Series, title: str, shade: list[tuple] = ()) -> go.Figure:
    lvl = 100 * np.exp(market.fillna(0).cumsum())
    fig = go.Figure(go.Scatter(x=lvl.index, y=lvl.values, mode="lines", line=dict(color=BLUE, width=2),
                               name="ดัชนี", hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}<extra></extra>"))
    for (a, b, lab) in shade:
        fig.add_vrect(x0=a, x1=b, fillcolor="#efefef", line_width=0, annotation_text=lab,
                      annotation_position="top left", annotation_font_color=INK2, layer="below")
    fig.update_layout(hovermode="x unified")
    return _layout(fig, title, height=300)


def budget_gauge(sigma: float, lo: float | None, hi: float | None, budget: float, status: str) -> go.Figure:
    top = max(budget * 1.6, (hi or sigma) * 1.15)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=sigma * 100, number=dict(suffix="%", valueformat=".1f"),
        gauge=dict(axis=dict(range=[0, top * 100], ticksuffix="%"),
                   bar=dict(color=STATUS[status], thickness=0.35),
                   steps=[{"range": [lo * 100, hi * 100], "color": "#d9d9d9"}] if lo is not None else [],
                   threshold=dict(line=dict(color=INK, width=3), thickness=0.9, value=budget * 100))))
    return _layout(fig, f"σ หลังแผน เทียบงบ {budget:.0%} (เส้นดำ = งบ, แถบเทา = ช่วง 90%)", height=260)


def before_after(sb: dict, sa: dict) -> go.Figure:
    fig = go.Figure()
    for name, d, col in [("ก่อน", sb, BLUE), ("หลัง", sa, ORANGE)]:
        fig.add_bar(x=[f"{name}<br>{d['est']:.1%} (ช่วง {d['lo']:.1%}–{d['hi']:.1%})"], y=[d["est"]],
                    marker_color=col, name=name, width=0.45,
                    error_y=dict(type="data", symmetric=False, array=[d["hi"] - d["est"]],
                                 arrayminus=[d["est"] - d["lo"]], color=INK, thickness=1.5),
                    hovertemplate=f"{name}: %{{y:.1%}} (ช่วง {d['lo']:.1%}–{d['hi']:.1%})<extra></extra>")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return _layout(fig, "ความผันผวนต่อปี ก่อน/หลังแผน (เส้น = ช่วง 90%)", height=320)


def sector_heat_title() -> str:
    return f"Correlation ระหว่างกลุ่มอุตสาหกรรม ({SECTOR_TAG})"
