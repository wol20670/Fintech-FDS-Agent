"""
거래 심사 탭
- 송금인/수취인/거래 파라미터 폼
- FDS 심사 실행 버튼
- 결과 카드 렌더링
"""

from html import escape

import streamlit as st
from utils import (ACCOUNTS, GRADE_KO, ACCOUNT_TYPE_KO, TX_TYPE_KO, CHANNEL_KO, AMOUNT_STEP,
                   build_payload, call_evaluate, add_log, clear_result, on_amount_text, step_amount,
                   card_title, empty_state)
from utils.ui import icon
from components.result_card import render_result_card


def render(server_ok: bool):
    col_form, col_result = st.columns([43, 57], gap="medium")

    with col_form, st.container(key="card_entry"):
        st.html(card_title("거래 정보"))
        _render_form(server_ok)

    with col_result, st.container(key="card_outcome"):
        st.html(card_title("심사 결과"))
        _render_result()


# ── 폼 ──

def _account_label(account_id: str) -> str:
    return f"{ACCOUNTS[account_id]['name']} ({account_id[-4:]})"


def _render_form(server_ok: bool):
    sender_ids = [k for k, v in ACCOUNTS.items() if v["type"] == "C"]
    sender_id = st.selectbox("송금 계좌", sender_ids, format_func=_account_label,
                             key="sel_sender", on_change=clear_result)
    sender = ACCOUNTS[sender_id]
    st.html(f'<div class="acct-meta">잔액 <b>{sender["balance"]:,}원</b> · '
            f'{ACCOUNT_TYPE_KO[sender["type"]]} · 계좌 등급 {GRADE_KO[sender["grade"]]}</div>')

    receiver_ids = [k for k in ACCOUNTS if k != sender_id]
    if st.session_state.get("sel_receiver") not in receiver_ids:  # 송금 계좌와 같아지면 첫 계좌로
        st.session_state["sel_receiver"] = receiver_ids[0]
    receiver_id = st.selectbox("수취 계좌", receiver_ids, format_func=_account_label,
                               key="sel_receiver", on_change=clear_result)
    receiver = ACCOUNTS[receiver_id]
    st.html(f'<div class="acct-meta">{ACCOUNT_TYPE_KO[receiver["type"]]} · '
            f'잔액 {receiver["balance"]:,}원</div>')

    c1, c2 = st.columns(2)
    tx_type = c1.selectbox("거래 유형", list(TX_TYPE_KO), format_func=TX_TYPE_KO.get,
                           key="sel_tx_type", on_change=clear_result)
    channel = c2.selectbox("채널", list(CHANNEL_KO), format_func=CHANNEL_KO.get,
                           key="sel_channel", on_change=clear_result)

    # 금액: 천 단위 구분 문자열로 입력받고(blur·Enter 때 숫자만 읽어 범위 안으로), 옆 버튼으로 1만 원씩 증감
    with st.container(key="amount_row", horizontal=True, vertical_alignment="bottom", gap="small"):
        st.text_input("거래 금액 (원)", key="amount_text", on_change=on_amount_text)
        st.button("", key="amount_down", icon=":material/remove:", help="1만 원 줄이기",
                  on_click=step_amount, args=(-AMOUNT_STEP,))
        st.button("", key="amount_up", icon=":material/add:", help="1만 원 늘리기",
                  on_click=step_amount, args=(AMOUNT_STEP,))
    amount = st.session_state["inp_amount"]
    amount_error = st.session_state.get("amount_error")
    if amount_error:  # 입력란의 값과 심사 금액이 다르므로 비율 대신 오류를 보여 주고 심사를 막는다
        st.html(f'<div class="over">{icon("alert", 18)}{escape(amount_error)}</div>')
    else:
        _render_balance(tx_type, amount, sender["balance"])

    with st.container(key="flags", horizontal=True, vertical_alignment="center", gap="medium"):
        with st.container(key="flag_toggles"):
            st.toggle("신규 기기", key="new_device", on_change=clear_result)
            st.toggle("신규 수취인", key="new_receiver", on_change=clear_result)
        with st.container(key="flag_count"):
            cnt_1h = st.number_input("1시간 내 거래 건수", 0, 50, key="inp_cnt", on_change=clear_result)

    blocked = not server_ok or bool(amount_error)
    if st.button("거래 심사하기", type="primary", key="submit", width="stretch", disabled=blocked) and not blocked:
        payload = build_payload(
            sender_id, receiver_id, tx_type, amount, channel,
            st.session_state["new_device"], st.session_state["new_receiver"], cnt_1h,
        )
        with st.spinner("거래 심사 중…"):
            result, ms, error = call_evaluate(payload)
        add_log(payload, result, ms)
        st.session_state.last_result = (result, ms, error, payload)
        st.rerun()

    if not server_ok:
        st.html('<div class="note">백엔드를 먼저 실행하세요 · '
                '<code>uvicorn main:app --reload --port 8000</code></div>')


def _render_balance(tx_type: str, amount: int, balance: int):
    """잔액 대비 비율. 입금(CASH_IN)은 잔액을 줄이지 않으므로 비율·초과 경고를 쓰지 않는다."""
    if tx_type == "CASH_IN":
        st.html(f'<div class="balance-line">입금 후 잔액 <b>{balance + amount:,}원</b></div>')
    elif amount > balance:
        st.html(f'<div class="over">{icon("alert", 18)}잔액을 {amount - balance:,}원 초과했습니다.</div>')
    else:
        ratio = amount / balance
        st.html(f'<div class="balance-line">잔액의 {ratio:.1%}'
                f'<div class="ratio"><i style="width:{ratio:.2%}"></i></div></div>')


# ── 결과 패널 ──

def _render_result():
    if st.session_state.last_result is None:
        st.html(empty_state("심사할 거래를 입력하세요",
                            "시나리오를 고르거나 거래 정보를 직접 입력한 뒤 거래 심사하기를 누르면 "
                            "권고 조치와 판단 근거가 여기에 표시됩니다."))
        return

    result, ms, error, payload = st.session_state.last_result
    if error:
        st.html(empty_state("심사 요청에 실패했습니다", error, tone="error"))
    elif result:
        render_result_card(result, ms, payload)
