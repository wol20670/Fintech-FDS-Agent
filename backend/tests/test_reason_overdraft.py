"""잔액 초과 이체에는 소진율 사유를 붙이지 않는다 — 규칙 차단 사유가 설명한다."""
from datetime import datetime

from app.schemas.telegram import RiskLevel, TransactionTelegram
from app.services.model_service_v2 import fds_service


def _reason(amount: int, balance: int) -> str:
    telegram = TransactionTelegram.model_validate({
        "header": {"telegram_no": "20260101MB0000000001", "channel_code": "MB",
                   "transaction_dt": datetime(2026, 1, 1, 12, 0)},
        "body": {"transaction_type": "TRANSFER", "amount": amount,
                 "sender": {"account_id": "C0000000001", "current_balance": balance},
                 "receiver": {"account_id": "C0000000002", "current_balance": 0}},
    })
    return fds_service._generate_reason(telegram, 0.0001, RiskLevel.HIGH)


def test_overdraft_has_rule_reason_only():
    reason = _reason(2_000_000, 870_000)
    assert "규칙 차단" in reason
    assert "소진율" not in reason


def test_full_drain_keeps_drain_reason():
    assert "잔액 거의 전액 이체 (소진율 100.0%)" in _reason(870_000, 870_000)
