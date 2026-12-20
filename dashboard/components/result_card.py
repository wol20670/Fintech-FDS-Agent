"""Display the policy decision separately from model output."""
from html import escape

import streamlit as st
from utils.constants import ACCOUNTS, ACTION_KO, RISK_COLOR


def render_result_card(result: dict, ms: int, payload: dict):
    r = result["fds_result"]
    level = r["risk_level"]
    action = r.get("action_taken") or r["action"]
    label = escape(ACTION_KO.get(action, action))
    score = r["risk_score"]
    color = RISK_COLOR.get(level, "#64748b")
    st.html(f"""
    <div class="decision" style="--tone:{color}">
      <div><strong>{label} 권고</strong><b>{escape(level)}</b>
        <div class="sub">거래 금액　{payload['body']['amount']:,}원</div></div>
      <div class="score"><small>위험 점수</small>{score:.4f}</div>
    </div>
    <div class="meter" style="--tone:{color}"><div style="width:{score:.3%}"></div></div>
    """)
    reasons = r.get("reason", "").split(" | ")
    if reasons[0].startswith("[") and "리스크 점수" in reasons[0]:
        reasons = reasons[1:]
    if reasons:
        tags = []
        for reason in reasons:
            style = "policy" if "규칙 차단" in reason else ""
            tags.append(f'<span class="{style}">{escape(reason)}</span>')
        st.html('<div class="section">심사 사유</div><div class="reasons">'
                + "".join(tags) + "</div>")
    shap = r.get("shap_values")
    if shap:
        _render_shap_chart(shap)
    st.caption(f"{r.get('model_version', '버전 미상')}　·　응답 {ms} ms　·　실제 계좌에는 반영되지 않습니다.")
    _render_detail_expander(payload, ms, r)


def _render_shap_chart(values: dict):
    scale = max(map(abs, values.values())) or 1
    rows = []
    for name, value in values.items():
        side = "up" if value > 0 else "down"
        rows.append(f"""
        <div class="factor {side}"><span>{escape(name.replace('거래전', '거래 전'))}</span>
        <div class="track"><i style="width:{abs(value)/scale*50:.3f}%"></i></div>
        <b>{value:+.3f}</b></div>""")
    st.html('<div class="section">XGBoost 기여도 · SHAP'
            '<small><span class="down">● 하락</span>　<span class="up">● 상승</span></small></div>'
            + "".join(rows))


def _render_detail_expander(payload: dict, ms: int, r: dict):
    with st.expander("거래 전문 보기"):
        body  = payload["body"]
        sinfo = ACCOUNTS.get(body["sender"]["account_id"], {})
        rinfo = ACCOUNTS.get(body["receiver"]["account_id"], {})
        c1, c2 = st.columns(2)
        c1.markdown(f"**송금인:** {sinfo.get('name','?')}")
        c1.markdown(f"**계좌 등급:** {sinfo.get('grade','?')}")
        c1.markdown(f"**거래 전 잔액:** ₩{body['sender']['current_balance']:,}")
        c2.markdown(f"**수취인:** {rinfo.get('name','?')}")
        c2.markdown(f"**거래 유형:** {body['transaction_type']}")
        c2.markdown(f"**금액:** ₩{body['amount']:,}")
        st.markdown(f"**전문번호:** `{payload['header']['telegram_no']}`")
        st.markdown(f"**처리시간:** {ms}ms | **모델:** {r.get('model_version','v1')}")
