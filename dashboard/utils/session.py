"""
세션 상태 관리 및 거래 전문(Payload) 생성 헬퍼
"""

import re

import streamlit as st
from datetime import datetime
from uuid import uuid4
from .constants import ACCOUNTS, SCENARIOS, AMOUNT_MIN, AMOUNT_MAX

# 시나리오 파라미터 ↔ 세션 키
_PARAM_KEYS = {
    "sender": "sel_sender", "receiver": "sel_receiver", "tx_type": "sel_tx_type",
    "channel": "sel_channel", "amount": "inp_amount", "cnt_1h": "inp_cnt",
    "new_device": "new_device", "new_receiver": "new_receiver",
}


def init_session():
    defaults = {
        "sim_logs":    [],
        "last_result": None,
        "sel_sender":   "C1000000001",
        "sel_receiver": "M2000000001",
        "sel_tx_type":  "TRANSFER",
        "sel_channel":  "MB",
        "inp_amount":   50_000,
        "inp_cnt":      1,
        "new_device":   False,
        "new_receiver": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # 금액 입력칸은 천 단위 구분 문자열을 보여 주고, 실제 값은 inp_amount(int)에 둔다.
    if "amount_text" not in st.session_state:
        st.session_state["amount_text"] = f"{st.session_state.inp_amount:,}"


def clear_result():
    st.session_state.last_result = None


def _set_amount(value: int):
    value = min(max(int(value), AMOUNT_MIN), AMOUNT_MAX)
    st.session_state["inp_amount"] = value
    st.session_state["amount_text"] = f"{value:,}"
    st.session_state["amount_error"] = None


# 쉼표 없는 숫자 또는 세 자리마다 쉼표를 찍은 숫자, 끝에 '원'(앞에 공백 하나까지) 허용
_AMOUNT_RE = re.compile(r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?: ?원)?")
_AMOUNT_DIGITS_MAX = len(str(AMOUNT_MAX))


def parse_amount(text: str) -> tuple[int | None, str | None]:
    """입력 문자열 → (금액, 오류). 형식을 먼저 확인한 뒤 쉼표를 지우고 정수로 바꾼다. 잘못된 값은 고치지 않고 오류로 돌려준다."""
    text = text.strip()
    if not text:
        return None, "거래 금액을 입력해 주세요."
    m = _AMOUNT_RE.fullmatch(text)
    if not m:
        if "," in text and re.fullmatch(r"[0-9,]+(?: ?원)?", text):
            return None, "쉼표는 천 단위로 구분해 주세요."
        return None, "금액은 양의 정수로 입력해 주세요."
    digits = m[1].replace(",", "")
    if len(digits) > _AMOUNT_DIGITS_MAX or not AMOUNT_MIN <= int(digits) <= AMOUNT_MAX:  # 긴 숫자는 int 변환 전에 거른다
        return None, f"금액은 {AMOUNT_MIN:,}원부터 {AMOUNT_MAX:,}원까지 입력할 수 있습니다."
    return int(digits), None


def on_amount_text():
    """입력이 끝났을 때(blur·Enter) 읽는다. 잘못된 값은 입력란에 그대로 두고 오류를 보여 주며 심사를 막는다."""
    value, error = parse_amount(st.session_state["amount_text"])
    if error:
        st.session_state["amount_error"] = error
    else:
        _set_amount(value)
    clear_result()


def step_amount(delta: int):
    """입력란의 값을 기준으로 1만 원 증감. 입력란 값이 잘못됐으면 이전 금액으로 되돌리지 않고 오류를 유지한다."""
    value, error = parse_amount(st.session_state["amount_text"])
    if error:
        st.session_state["amount_error"] = error
    else:
        _set_amount(value + delta)
    clear_result()


def apply_scenario(params: dict):
    clear_result()
    for param, key in _PARAM_KEYS.items():
        if key != "inp_amount":
            st.session_state[key] = params[param]
    _set_amount(params["amount"])


def active_scenario() -> int | None:
    """현재 입력과 모든 조건이 같은 시나리오의 번호. 직접 수정해 하나라도 다르면 None."""
    if st.session_state.get("amount_error"):  # 입력란 값이 금액과 다르다
        return None
    for i, sc in enumerate(SCENARIOS):
        if all(st.session_state.get(key) == sc["params"][param] for param, key in _PARAM_KEYS.items()):
            return i
    return None


def build_payload(sender_id, receiver_id, tx_type,
                  amount, channel, new_device, new_receiver, cnt_1h) -> dict:
    tno = f"{datetime.now():%Y%m%d}{channel}{uuid4().hex[:18]}"
    sender   = ACCOUNTS[sender_id]
    receiver = ACCOUNTS[receiver_id]
    return {
        "header": {
            "telegram_no":      tno,
            "channel_code":     channel,
            "terminal_id":      f"TERM-{channel}-SIM",
            "institution_code": "088",
        },
        "body": {
            "transaction_type": tx_type,
            "amount":           amount,
            "sender": {
                "account_id":      sender_id,
                "account_type":    sender["type"],
                "current_balance": sender["balance"],
            },
            "receiver": {
                "account_id":      receiver_id,
                "account_type":    receiver["type"],
                "current_balance": receiver["balance"],
            },
        },
        "fds_metadata": {
            "tx_count_1h":     cnt_1h,
            "tx_count_24h":    cnt_1h * 3,
            "is_new_device":   new_device,
            "is_new_receiver": new_receiver,
        },
    }


def add_log(payload: dict, result: dict | None, ms: int):
    """세션 이력 한 줄. 등급·조치·거래 유형은 원본 코드로 저장하고 표시할 때만 한글로 바꾼다."""
    body = payload["body"]
    sid, rid = body["sender"]["account_id"], body["receiver"]["account_id"]
    r = result["fds_result"] if result else {}
    entry = {
        "시각":     datetime.now().strftime("%H:%M:%S"),
        "송금인":   f"{ACCOUNTS.get(sid, {}).get('name', '?')} ({sid[-4:]})",
        "수취인":   f"{ACCOUNTS.get(rid, {}).get('name', '?')} ({rid[-4:]})",
        "거래유형": body["transaction_type"],
        "금액":     body["amount"],
        "위험등급": r.get("risk_level", "ERROR") if result else "ERROR",
        "조치":     r.get("action_taken", r.get("action", "오류")) if result else "오류",
        "점수":     r.get("risk_score") if result else None,
        "응답(ms)": ms,
    }
    st.session_state.sim_logs.insert(0, entry)
    if len(st.session_state.sim_logs) > 50:
        st.session_state.sim_logs = st.session_state.sim_logs[:50]
