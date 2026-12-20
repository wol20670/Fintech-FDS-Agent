"""Display the last 50 session results separately from the server audit log."""
import pandas as pd
import streamlit as st
from utils import (fetch_fds_logs, RISK_COLOR, ACTION_COLOR, ACTION_KO, TX_TYPE_KO, ENGINE_MS_HELP, ROUND_TRIP_HELP,
                   card_title, empty_state, reason_items)
from utils.ui import reason_ko

_LEVELS = [*RISK_COLOR, "ERROR"]
_ACTIONS = ["APPROVE", "HOLD", "ADDITIONAL_AUTH", "BLOCK", "FREEZE", "오류"]
_NUM = st.column_config.NumberColumn


def render():
    session = st.session_state.sim_logs
    with st.container(key="card_session"):
        head, f_level, f_action = st.columns([2.2, 1, 1], vertical_alignment="center")
        head.html(card_title("현재 세션", len(session)))
        levels = f_level.multiselect("위험 등급", _LEVELS, placeholder="모든 등급", label_visibility="collapsed")
        actions = f_action.multiselect("권고 조치", _ACTIONS, format_func=lambda a: ACTION_KO.get(a, a),
                                       placeholder="모든 조치", label_visibility="collapsed")
        if not session:
            st.html(empty_state("아직 심사한 거래가 없습니다", "거래 심사 탭에서 심사를 실행하면 이 세션의 결과가 쌓입니다."))
        else:
            df = _filter(pd.DataFrame(session), levels, actions, "위험등급", "조치")
            view = pd.DataFrame({
                "시각": df["시각"], "송금인": df["송금인"], "수취인": df["수취인"],
                "거래 유형": df["거래유형"].map(lambda t: TX_TYPE_KO.get(t, t)),
                "금액": df["금액"], "위험 등급": df["위험등급"],
                "권고 조치": df["조치"].map(lambda a: ACTION_KO.get(a, a)),
                "점수": df["점수"], "API 왕복": df["응답(ms)"],
            })
            st.dataframe(_style(view), hide_index=True, width="stretch", height=_height(len(view)),
                         column_config={"금액": _NUM("금액(원)", format="localized"),
                                        "점수": _NUM("점수", format="%.4f"),
                                        "API 왕복": _NUM("API 왕복", format="%.1f ms", help=ROUND_TRIP_HELP)})
            st.caption(f"최근 {len(session)}건 중 {len(view)}건 표시 · 세션당 최대 50건 · 열 제목을 누르면 정렬됩니다")

    logs = fetch_fds_logs(limit=100)
    with st.container(key="card_server"):
        if logs is None:
            st.html(card_title("서버 심사 기록"))
            st.html(empty_state("서버 기록을 불러오지 못했습니다", "백엔드 연결을 확인하세요.", tone="error"))
            return
        server = _filter(pd.DataFrame(logs), levels, actions, "risk_level", "action_taken") if logs else []
        st.html(card_title("서버 심사 기록", len(server)))
        if not len(server):
            st.html(empty_state("표시할 서버 기록이 없습니다",
                                "서버에 저장된 심사가 없거나 필터 조건에 맞는 기록이 없습니다."))
            return
        view = pd.DataFrame({
            "심사 시각": server["created_at"].str[5:],
            "전문 번호": server["telegram_no"],
            "위험 등급": server["risk_level"],
            "점수": server["risk_score"],
            "권고 조치": server["action_taken"].map(lambda a: ACTION_KO.get(a, a)),
            "모델 심사": server["processing_ms"],
            "심사 사유": server.apply(_reasons, axis=1),
        })
        st.dataframe(_style(view), hide_index=True, width="stretch", height=_height(len(view), 330),
                     column_config={"점수": _NUM("점수", format="%.4f"),
                                    "모델 심사": _NUM("모델 심사", format="%.1f ms", help=ENGINE_MS_HELP),
                                    "심사 사유": st.column_config.TextColumn("심사 사유", width="large")})
        st.caption(f"서버 최근 {len(logs)}건 중 {len(view)}건 표시 · 위 필터가 함께 적용됩니다")


def _reasons(row) -> str:
    """서버 사유 원문을 화면 문구로. 거래 유형·금액·잔액은 원장에서 덧붙인 값(없으면 None)."""
    ctx = (row.get("tx_type"), row.get("amount"), row.get("sender_bal_before"))
    return " · ".join(reason_ko(item, *ctx) for item in reason_items(row["reason"]))


def _filter(frame, levels, actions, level_key, action_key):
    if levels:
        frame = frame[frame[level_key].isin(levels)]
    if actions:
        frame = frame[frame[action_key].isin(actions)]
    return frame


def _height(rows: int, cap: int = 400) -> int:
    return min(cap, 38 + 35 * max(rows, 1))


_ACTION_TONE = {ACTION_KO[a]: c for a, c in ACTION_COLOR.items()}


def _badge(color: str | None) -> str:
    return f"color:{color};font-weight:700" if color else ""


def _style(view: pd.DataFrame):
    return (view.style
            .map(lambda v: _badge(RISK_COLOR.get(v)), subset=["위험 등급"])
            .map(lambda v: _badge(_ACTION_TONE.get(v)), subset=["권고 조치"]))
