"""
통계 분석 탭
- 서버 API 기반 통계 (총 심사, 평균 처리 시간, 위험 등급 분포, 최근 24시간 시간대별 건수)
- 현재 세션 통계 (위험 등급 분포, 심사 순서별 점수)
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import fetch_fds_stats, RISK_COLOR, LEVEL_KO, ENGINE_MS_HELP, card_title, empty_state
from utils.ui import icon

_CHART = {"displayModeBar": False}
_FONT = dict(family="Pretendard, 'Noto Sans KR', system-ui, sans-serif", size=13, color="#53627B")


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), font=_FONT, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(font_family=_FONT["family"]))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#DFE6F1", ticks="")
    fig.update_yaxes(gridcolor="#EEF2F8", zeroline=False, linecolor="rgba(0,0,0,0)", ticks="")
    return fig


def render():
    stats = fetch_fds_stats()
    st.html('<div class="page-section">서버 심사 통계</div>')
    if stats is None:
        with st.container(key="card_stats_error"):
            st.html(empty_state("통계를 불러오지 못했습니다", "백엔드 연결을 확인하세요.", tone="error"))
    else:
        _render_server_stats(stats)

    st.html('<div class="page-section">현재 세션</div>')
    if st.session_state.sim_logs:
        _render_session_stats()
    else:
        with st.container(key="card_session_empty"):
            st.html(empty_state("아직 심사한 거래가 없습니다", "거래 심사를 실행하면 이 세션의 분포와 점수가 표시됩니다."))


def _kpi(icon_name: str, label: str, value: str, help_text: str = "") -> str:
    return (f'<div class="kpi" title="{help_text}"><span class="kpi-icon">{icon(icon_name)}</span>'
            f'<div><small>{label}</small><b>{value}</b></div></div>')


def _render_server_stats(stats: dict):
    total = stats.get("total_evaluations", 0)
    dist = stats.get("risk_distribution", {})
    high = dist.get("HIGH", 0) + dist.get("CRITICAL", 0)
    approve = dist.get("SAFE", 0) + dist.get("LOW", 0)
    st.html('<div class="kpis">'
            + _kpi("layers", "총 심사", f"{total:,}건")
            + _kpi("clock", "평균 모델 심사 시간", f"{stats.get('avg_processing_ms', 0):.1f} ms", ENGINE_MS_HELP)
            + _kpi("shield_alert", "고위험 탐지 (HIGH 이상)", f"{high:,}건")
            + _kpi("check", "승인 권고 (SAFE·LOW)", f"{approve:,}건")
            + "</div>")

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_dist"):
        st.html(card_title("위험 등급별 분포") + '<div class="hint">서버에 기록된 전체 심사 기준</div>')
        levels = [lv for lv in RISK_COLOR if dist.get(lv)]
        if not levels:
            st.html(empty_state("기록된 심사가 없습니다"))
        else:
            chart, legend = st.columns([1, 1.05], vertical_alignment="center")
            fig = go.Figure(go.Pie(labels=levels, values=[dist[lv] for lv in levels], hole=0.64, sort=False,
                                   marker=dict(colors=[RISK_COLOR[lv] for lv in levels], line=dict(color="#fff", width=2)),
                                   textinfo="none", hovertemplate="%{label} %{value}건 (%{percent})<extra></extra>"))
            fig.add_annotation(text=f"<span style='font-size:13px'>총 심사</span><br><b>{total:,}건</b>",
                               showarrow=False, font=dict(size=22, color="#14213D"))
            chart.plotly_chart(_layout(fig, 250), config=_CHART, key="pie_server")
            legend.html('<div class="legend">' + "".join(
                f'<div><i style="background:{RISK_COLOR[lv]}"></i>{lv}<small>{LEVEL_KO[lv]}</small>'
                f'<b>{dist[lv]:,}건</b><em>{dist[lv] / total:.0%}</em></div>' for lv in levels) + "</div>")

    with right, st.container(key="card_hourly"):
        st.html(card_title("최근 24시간 심사 건수") + '<div class="hint">서버 시각 기준 · 기록이 없는 시간대는 0건</div>')
        hourly = pd.DataFrame(stats.get("hourly_trend", []), columns=["hour", "count"])
        hours = [f"{h:02d}" for h in range(24)]
        counts = hourly.set_index("hour")["count"].reindex(hours, fill_value=0)  # 기록 없는 시간대는 0건
        fig = go.Figure(go.Bar(x=[f"{h}시" for h in hours], y=counts.values, marker_color="#315FE8",
                               marker_cornerradius=4, hovertemplate="%{x} %{y}건<extra></extra>"))
        _layout(fig, 250).update_xaxes(type="category", tickvals=[f"{h}시" for h in hours[::3]])
        fig.update_yaxes(rangemode="tozero", tickformat="d", dtick=1 if counts.max() <= 5 else None)
        st.plotly_chart(fig, config=_CHART, key="bar_hourly")


def _render_session_stats():
    df = pd.DataFrame(st.session_state.sim_logs[::-1])
    df.index += 1
    left, right = st.columns(2, gap="medium")

    with left, st.container(key="card_session_dist"):
        st.html(card_title("세션 위험 등급 분포", len(df)) + '<div class="hint">이 브라우저 세션의 최근 50건 이내</div>')
        order = [lv for lv in [*RISK_COLOR, "ERROR"] if lv in set(df["위험등급"])]
        counts = df["위험등급"].value_counts().reindex(order)
        fig = go.Figure(go.Bar(y=order, x=counts.values, orientation="h", text=[f"{c}건" for c in counts.values],
                               textposition="outside", cliponaxis=False, marker_cornerradius=4,
                               marker_color=[RISK_COLOR.get(lv, "#94A3B8") for lv in order],
                               hovertemplate="%{y} %{x}건<extra></extra>"))
        _layout(fig, 240).update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_layout(bargap=0.45 if len(order) > 2 else 0.6)
        fig.update_xaxes(showgrid=True, gridcolor="#EEF2F8", tickformat="d", dtick=1 if counts.max() <= 6 else None,
                         range=[0, counts.max() * 1.25])
        st.plotly_chart(fig, config=_CHART, key="bar_session")

    with right, st.container(key="card_session_scores"):
        st.html(card_title("심사 순서별 점수") + f'<div class="hint">세로축은 0~1 실제 점수 · 평균 API 왕복 {df["응답(ms)"].mean():.1f} ms</div>')
        scored = df.dropna(subset=["점수"])
        fig = go.Figure(go.Scatter(x=scored.index, y=scored["점수"], mode="markers",
                                   marker=dict(size=12, color=[RISK_COLOR.get(lv, "#94A3B8") for lv in scored["위험등급"]],
                                               line=dict(color="#fff", width=1.5)),
                                   customdata=scored["위험등급"],
                                   hovertemplate="%{x}번째 · %{customdata} · %{y:.4f}<extra></extra>"))
        _layout(fig, 240).update_yaxes(range=[-0.04, 1.04], dtick=0.25, tickformat=".2f")
        fig.update_xaxes(dtick=1, ticksuffix="번째" if len(scored) <= 10 else "")
        st.plotly_chart(fig, config=_CHART, key="scatter_session")
