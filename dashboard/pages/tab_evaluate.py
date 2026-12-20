"""
거래 심사 탭
- 송금인/수취인/거래 파라미터 폼
- FDS 심사 실행 버튼
- 결과 카드 렌더링
"""

import streamlit as st
from utils import ACCOUNTS, GRADE_KO, build_payload, call_evaluate, add_log
from utils.session import clear_result
from components.result_card import render_result_card


def render(server_ok: bool):
    col_form, col_result = st.columns([0.92, 1.15], gap="medium")

    with col_form, st.container(key="entry"):
        st.markdown("#### 거래 정보")
        _render_form(server_ok)

    with col_result, st.container(key="outcome"):
        st.markdown("#### 심사 결과")
        _render_result()


# ── 폼 ──

def _render_form(server_ok: bool):
    # 송금인
    sender_options = {
        k: f"{GRADE_KO[v['grade']]} {v['name']} ({k[-4:]}) | ₩{v['balance']:,}"
        for k, v in ACCOUNTS.items() if v["type"] == "C"
    }
    sender_id = st.selectbox(
        "송금 계좌",
        options=list(sender_options.keys()),
        format_func=lambda x: sender_options[x],
        key="sel_sender", on_change=clear_result,
    )

    # 수취인 (자기 자신 제외)
    recv_options = {
        k: f"{'가맹점' if v['type']=='M' else '개인'} {v['name']} ({k[-4:]})"
        for k, v in ACCOUNTS.items() if k != sender_id
    }
    # 현재 sel_receiver 값이 선택지에 없으면 첫 번째로 초기화
    if st.session_state.get("sel_receiver") not in recv_options:
        st.session_state["sel_receiver"] = list(recv_options.keys())[0]

    receiver_id = st.selectbox(
        "수취 계좌",
        options=list(recv_options.keys()),
        format_func=lambda x: recv_options[x],
        key="sel_receiver", on_change=clear_result,
    )

    c1, c2 = st.columns(2)
    with c1:
        tx_type = st.selectbox(
            "거래 유형",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
            key="sel_tx_type", on_change=clear_result,
        )
    with c2:
        channel = st.selectbox("채널", ["MB", "IB", "AT", "TL"], key="sel_channel", on_change=clear_result)

    amount = st.number_input(
        "거래 금액 (원)",
        min_value=1_000, max_value=100_000_000,
        step=10_000, format="%d",
        key="inp_amount", on_change=clear_result,
    )

    # 잔액 대비 프로그레스 바
    bal = ACCOUNTS[sender_id]["balance"]
    ratio = amount / bal if bal else None
    share = f"잔액의 {ratio:.1%}" if ratio is not None else "잔액 없음"
    st.progress(min(ratio or 0, 1.0), text=f"{amount:,}원  ·  {share}")

    c3, c4 = st.columns(2)
    with c3:
        st.toggle("신규 기기",   key="new_device", on_change=clear_result)
        st.toggle("신규 수취인", key="new_receiver", on_change=clear_result)
    with c4:
        cnt_1h = st.number_input("1시간 내 거래 건수", 0, 50, key="inp_cnt", on_change=clear_result)



    # 심사 실행 버튼
    if st.button("거래 심사하기", type="primary",
                 width="stretch", disabled=not server_ok):
        payload = build_payload(
            sender_id, receiver_id, tx_type, amount, channel,
            st.session_state["new_device"],
            st.session_state["new_receiver"],
            st.session_state["inp_cnt"],
        )
        with st.spinner("거래 심사 중…"):
            result, ms, error = call_evaluate(payload)

        add_log(payload, result, ms)
        st.session_state.last_result = (result, ms, error, payload)
        st.rerun()

    if not server_ok:
        st.warning("서버를 먼저 실행하세요: `uvicorn main:app --reload --port 8000`")


# ── 결과 패널 ──

def _render_result():
    if st.session_state.last_result is None:
        st.html('<div class="waiting"><b>심사할 거래를 입력하세요</b>'
                '시나리오를 선택하거나 거래 정보를 직접 입력한 뒤<br>'
                '거래 심사하기를 누르면 위험 등급과 판단 근거를 확인할 수 있어요.</div>')
        return

    result, ms, error, payload = st.session_state.last_result

    if error:
        st.error(f"오류 발생: {error}")
    elif result:
        render_result_card(result, ms, payload)