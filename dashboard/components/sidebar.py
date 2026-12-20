"""Connection, scenario presets and current session."""
import streamlit as st
from utils import check_server, apply_scenario, SCENARIOS


def render_sidebar() -> bool:
    with st.sidebar:
        st.html('<div class="brand"><i></i>FDS Agent</div>')
        ok, health = check_server()
        if ok:
            st.html('<div class="online">API 연결됨</div>')
            st.caption(health.get("model_mode", "모드 미확인"))
        else:
            st.error("API 연결 끊김")
            st.button("다시 연결")
        st.divider()
        st.html('<div class="section">거래 시나리오</div>')
        for index, sc in enumerate(SCENARIOS):
            st.button(sc["label"], key=f"preset_{index}", width="stretch",
                      help=sc["desc"], on_click=apply_scenario, args=(sc["params"],))
        st.divider()
        logs = st.session_state.sim_logs
        st.html('<div class="section">현재 세션</div>')
        for label, actions in [("승인", ("APPROVE",)), ("추가 인증", ("HOLD", "ADDITIONAL_AUTH")),
                               ("차단 · 동결", ("BLOCK", "FREEZE")), ("오류", ("오류",))]:
            count = sum(row["조치"] in actions for row in logs)
            if count or label != "오류":
                st.html(f'<div class="summary">{label}<b>{count}건</b></div>')
        if logs and st.button("세션 기록 초기화", width="stretch"):
            st.session_state.sim_logs = []
            st.session_state.last_result = None
            st.rerun()
    return ok
