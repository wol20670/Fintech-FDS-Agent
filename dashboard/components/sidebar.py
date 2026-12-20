"""Connection, scenario presets and current session."""
import streamlit as st
from utils import check_server, apply_scenario, active_scenario, SCENARIOS

_SUMMARY = [("승인", ("APPROVE",)), ("추가 인증", ("HOLD", "ADDITIONAL_AUTH")),
            ("차단 · 동결", ("BLOCK", "FREEZE")), ("오류", ("오류",))]


def render_sidebar() -> bool:
    with st.sidebar:
        st.html('<div class="brand"><i></i>FDS Agent</div>')
        ok, health = check_server()
        if ok:
            st.html(f'<div class="online">API 연결됨</div>'
                    f'<div class="engine">{health.get("model_mode", "모드 미확인")}</div>')
        else:
            st.html('<div class="offline">API 연결 끊김</div>'
                    '<div class="engine">백엔드를 실행한 뒤 확인하세요.</div>')
            st.button("다시 확인", key="retry", width="stretch")  # 누르면 rerun 되며 연결을 다시 확인한다

        st.html('<hr class="sep"><div class="side-title">거래 시나리오</div>')
        current = active_scenario()
        for i, sc in enumerate(SCENARIOS):
            st.button(sc["label"], key=f"preset_{i}", icon=sc["icon"], type="tertiary", width="stretch",
                      help=sc["desc"], on_click=apply_scenario, args=(sc["params"],))
        if current is not None:  # 현재 입력과 모든 조건이 같은 시나리오만 강조
            st.html(f"<style>.st-key-preset_{current} button{{background:var(--accent-soft);color:var(--accent)}}"
                    f".st-key-preset_{current} button p{{font-weight:650}}</style>")

        logs = st.session_state.sim_logs
        rows = "".join(
            f'<div class="summary">{label}<b>{sum(row["조치"] in actions for row in logs)}건</b></div>'
            for label, actions in _SUMMARY
            if label != "오류" or any(row["조치"] == "오류" for row in logs))
        st.html(f'<hr class="sep"><div class="side-title">현재 세션</div>{rows}')
        if st.button("세션 기록 초기화", key="reset_logs", width="stretch", disabled=not logs):
            st.session_state.sim_logs = []
            st.session_state.last_result = None
            st.rerun()
    return ok
