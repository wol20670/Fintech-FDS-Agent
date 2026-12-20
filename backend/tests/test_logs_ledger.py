"""심사 이력 조회가 감사 로그 원본은 그대로 두고 원장의 거래 유형·금액·거래 전 잔액만 덧붙이는지 (대시보드 사유 표시용)."""
import asyncio

from app.models import database
from app.routers import fds


def test_logs_keep_audit_fields_and_add_ledger_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "logs.db")
    database.init_db()
    database.seed_dummy_data()
    database.insert_transaction({
        "telegram_no": "20261220IB000000000001", "step": 1, "tx_type": "CASH_OUT", "amount": 15_000_000,
        "sender_id": "C1000000010", "sender_bal_before": 15_000_000, "sender_bal_after": 0,
        "receiver_id": "C1000000011", "receiver_bal_before": 0, "receiver_bal_after": 15_000_000,
        "is_fraud": 0, "channel_code": "IB",
    })
    reason = "[ML Stacking Ensemble FDS_v3_time_split] 리스크 점수: 0.8353 | 잔액 거의 전액 이체 (소진율 100.0%)"
    database.insert_fds_log({
        "telegram_no": "20261220IB000000000001", "risk_score": 0.8353, "risk_level": "HIGH",
        "action_taken": "BLOCK", "reason": reason, "model_version": "FDS_v3_time_split", "processing_ms": 9.8,
    })

    (row,) = asyncio.run(fds.get_fds_logs(risk_level=None, limit=10))
    assert row["reason"] == reason and row["action_taken"] == "BLOCK" and row["processing_ms"] == 9.8
    assert (row["tx_type"], row["amount"], row["sender_bal_before"]) == ("CASH_OUT", 15_000_000, 15_000_000)
    assert asyncio.run(fds.get_fds_logs(risk_level="SAFE", limit=10)) == []
