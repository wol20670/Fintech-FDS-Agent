"""Display the policy decision separately from model output."""
from html import escape

import streamlit as st
from utils.constants import (ACCOUNTS, ACTION_COLOR, ACTION_TITLE, CHANNEL_KO, ENGINE_MS_HELP, LEVEL_KO,
                             RISK_COLOR, ROUND_TRIP_HELP, TX_TYPE_KO)
from utils.ui import icon, is_rule_based, reason_ko, reason_items, score_label


def render_result_card(result: dict, ms: int, payload: dict):
    r = result["fds_result"]
    level, score = r["risk_level"], r["risk_score"]
    action = r.get("action_taken") or r["action"]
    reason = r.get("reason", "")
    body = payload["body"]
    tone = ACTION_COLOR.get(action, "#64748b")

    # 1) 권고 조치 · 등급 · 금액 · 점수 — 점수 막대 길이는 실제 점수
    st.html(f"""
    <div class="verdict" style="--tone:{tone}">
      <div class="v-icon">{icon("shield_check" if action == "APPROVE" else "shield_alert", 30)}</div>
      <div class="v-main">
        <div class="v-title">{escape(ACTION_TITLE.get(action, action))}
          <span class="level" style="--tone:{RISK_COLOR.get(level, tone)}"
                title="위험 등급 {escape(LEVEL_KO.get(level, level))}">{escape(level)}</span></div>
        <div class="v-sub">거래 금액<b>{body['amount']:,}원</b></div>
      </div>
      <div class="v-score"><small>{score_label(reason)}</small>{score:.4f}</div>
      <div class="meter"><i style="width:{score:.2%}"></i></div>
    </div>""")

    # 2) 규칙 차단 — 모델 점수는 그대로 두고, 규칙이 권고를 바꿨다는 사실만 강조한다
    items = reason_items(reason)
    rule = [item for item in items if "규칙 차단" in item]
    if rule:
        balance = body["sender"]["current_balance"]
        st.html(f"""
        <div class="rule-box">{icon("alert", 26)}<div><b>잔액 초과 규칙 적용</b>
          잔액 {balance:,}원보다 거래 금액이 커서 {score_label(reason)}와 별개로 차단을 권고합니다.
        </div></div>""")

    # 3) 심사 사유 — 서버 문구를 화면 문구로만 바꾼다(원문은 '거래 전문 보기'). 규칙 항목은 위 박스가 대신 보여 준다
    others = [item for item in items if item not in rule]
    if others:
        ctx = (body["transaction_type"], body["amount"], body["sender"]["current_balance"])
        st.html('<div class="section">심사 사유</div><div class="reasons">'
                + "".join(f"<span>{escape(reason_ko(item, *ctx))}</span>" for item in others) + "</div>")

    # 4) SHAP — XGBoost 기본 모델 기준
    shap = r.get("shap_values")
    if shap:
        _render_shap_chart(shap)
    else:
        why = ("규칙 기반 엔진으로 심사해 SHAP 값이 없습니다." if is_rule_based(reason)
               else "이 응답에는 SHAP 값이 없습니다(계산 실패 또는 미제공).")
        st.html(f'<div class="section">XGBoost 기여도 · SHAP</div><div class="muted-note">{why}</div>')

    # 5) 모델 버전 · 심사 시간(서버 응답값, 없으면 생략) · API 왕복 시간 · 모의 거래 안내
    engine_ms = r.get("processing_time_ms")
    engine = (f'<i>·</i><span title="{ENGINE_MS_HELP}">{"규칙" if is_rule_based(reason) else "모델"} 심사 {engine_ms:.1f} ms</span>'
              if engine_ms is not None else "")
    st.html(f'<div class="foot">{escape(r.get("model_version", "버전 미상"))}{engine}'
            f'<i>·</i><span title="{ROUND_TRIP_HELP}">API 왕복 {ms:.1f} ms</span></div>'
            '<div class="foot">모의 거래이며 실제 계좌에는 반영되지 않습니다.</div>')
    _render_detail_expander(payload, ms, r)


def _render_shap_chart(values: dict):
    scale = max(map(abs, values.values())) or 1
    rows = []
    for name, value in values.items():
        side = "up" if value > 0 else "down" if value < 0 else "zero"
        rows.append(f"""
        <div class="factor {side}"><span title="{escape(name)}">{escape(name.replace('거래전', '거래 전'))}</span>
        <div class="track"><i style="width:{abs(value) / scale * 50:.3f}%"></i></div>
        <b>{value:+.3f}</b></div>""")
    st.html('<div class="section">XGBoost 기여도 · SHAP'
            '<small><span class="down">● 위험 낮춤</span><span class="up">● 위험 높임</span></small></div>'
            '<div class="hint">최종 점수(스태킹)가 아니라 XGBoost 기본 모델의 피처 기여도입니다.</div>'
            + "".join(rows))


def _render_detail_expander(payload: dict, ms: int, r: dict):
    with st.expander("거래 전문 보기"):
        body, header = payload["body"], payload["header"]
        sinfo = ACCOUNTS.get(body["sender"]["account_id"], {})
        rinfo = ACCOUNTS.get(body["receiver"]["account_id"], {})
        tx, ch = body["transaction_type"], header["channel_code"]
        rows = [
            ("전문 번호", header["telegram_no"]),
            ("거래 유형", f"{TX_TYPE_KO.get(tx, tx)} ({tx})"),
            ("채널", f"{CHANNEL_KO.get(ch, ch)} ({ch})"),
            ("송금 계좌", f"{sinfo.get('name', '?')} · {body['sender']['account_id']} · 잔액 {body['sender']['current_balance']:,}원"),
            ("수취 계좌", f"{rinfo.get('name', '?')} · {body['receiver']['account_id']} · 잔액 {body['receiver']['current_balance']:,}원"),
            ("거래 금액", f"{body['amount']:,}원"),
            ("권고 조치", r.get("action_taken") or r.get("action", "?")),
            ("모델 심사", f"{r['processing_time_ms']:.1f} ms" if r.get("processing_time_ms") is not None else "응답에 없음"),
            ("API 왕복", f"{ms:.1f} ms"),
            ("사유 원문", r.get("reason", "")),
        ]
        st.html('<dl class="detail">' + "".join(f"<dt>{k}</dt><dd>{escape(str(v))}</dd>" for k, v in rows) + "</dl>")
