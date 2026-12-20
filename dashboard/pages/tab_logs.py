"""Display the last 50 session results separately from the server audit log."""
import pandas as pd
import streamlit as st
from utils import fetch_fds_logs, RISK_COLOR


def render():
    st.markdown("#### 현재 세션")
    left, right = st.columns(2)
    levels = left.multiselect("위험 등급", [*RISK_COLOR, "ERROR"], placeholder="모든 등급")
    actions = right.multiselect("권고 조치", ["APPROVE", "HOLD", "ADDITIONAL_AUTH", "BLOCK", "FREEZE", "오류"],
                                placeholder="모든 조치")
    session = st.session_state.sim_logs
    if session:
        df = _filter(pd.DataFrame(session), levels, actions, "위험등급", "조치")
        st.dataframe(
            df.style.map(_color_risk, subset=["위험등급"]), hide_index=True,
            column_config={"금액": st.column_config.NumberColumn("금액(원)", format="localized"),
                           "점수": st.column_config.NumberColumn("위험 점수", format="%.4f")},
            width="stretch", height=min(400, 40 + 35 * len(df)),
        )
        st.caption(f"최근 {len(session)}건 중 {len(df)}건 표시 · 세션당 최대 50건")
    else:
        st.info("거래 심사를 실행하면 여기에 결과가 표시됩니다.")

    logs = fetch_fds_logs(limit=100)
    if logs:
        st.divider()
        st.markdown("#### 서버 심사 기록")
        labels = {"created_at": "심사 시각", "telegram_no": "전문 번호", "risk_level": "위험 등급",
                  "risk_score": "위험 점수", "action_taken": "권고 조치", "processing_ms": "처리(ms)",
                  "reason": "심사 사유"}
        server = _filter(pd.DataFrame(logs), levels, actions, "risk_level", "action_taken")
        st.dataframe(server.filter(items=labels.keys()).rename(columns=labels),
                     width="stretch", hide_index=True, height=300)
        st.caption(f"서버 최근 {len(logs)}건 중 {len(server)}건 표시")


def _filter(frame, levels, actions, level_key, action_key):
    if levels:
        frame = frame[frame[level_key].isin(levels)]
    if actions:
        frame = frame[frame[action_key].isin(actions)]
    return frame


def _color_risk(level):
    color = RISK_COLOR.get(level, "#65748c")
    return f"background-color:{color}20;color:#172541"
