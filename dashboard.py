"""Run from the repository root with streamlit run dashboard.py."""
import sys
from pathlib import Path

import streamlit as st

root = Path(__file__).parent / "dashboard"
sys.path.insert(0, str(root))
from utils.session import init_session
from components.sidebar import render_sidebar
from pages import tab_evaluate, tab_logs, tab_stats
from utils.ui import ICON_CSS

st.set_page_config(page_title="FDS Agent · 거래 심사", layout="wide",
                   initial_sidebar_state="auto")
st.html(root / "style.css")
st.html(f"<style>{ICON_CSS}</style>")
init_session()
server_ok = render_sidebar()
st.html('<div class="heading">이상 거래 탐지<span>시뮬레이션</span></div>')
for tab, page in zip(st.tabs(["거래 심사", "심사 이력", "통계 분석"]),
                     (tab_evaluate, tab_logs, tab_stats)):
    with tab:
        if page is tab_evaluate:
            page.render(server_ok)
        else:
            page.render()
