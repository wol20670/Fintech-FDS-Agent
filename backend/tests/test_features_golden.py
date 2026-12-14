"""
골든 테스트: 학습 경로(build_features on PaySim 행)와 API 경로(telegram_to_features)의 피처 벡터가 같은지.
샘플은 Fraud.csv(SHA-256 16910f90…eea6b)의 실제 행. 실행: backend/에서 python -m pytest tests/test_features_golden.py
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from app.schemas.telegram import TransactionTelegram
from app.services.features import FEATURE_COLS, RAW_COLS, build_features, telegram_to_features

# (이름, PaySim 원본 행, 기대 피처: type_enc, amount, oldbalanceOrg, oldbalanceDest, hour, drain, after, large)
GOLDEN = [
    ("fraud_transfer_full_drain",  # row 6362612
     dict(step=743, type="TRANSFER", amount=1258818.82, oldbalanceOrg=1258818.82, oldbalanceDest=0.0),
     [4, 1258818.82, 1258818.82, 0.0, 23, 1.0, 0.0, 1]),
    ("fraud_cashout_full_drain",  # row 970
     dict(step=1, type="CASH_OUT", amount=1277212.77, oldbalanceOrg=1277212.77, oldbalanceDest=0.0),
     [1, 1277212.77, 1277212.77, 0.0, 1, 1.0, 0.0, 1]),
    ("normal_payment",  # row 0
     dict(step=1, type="PAYMENT", amount=9839.64, oldbalanceOrg=170136.0, oldbalanceDest=0.0),
     [3, 9839.64, 170136.0, 0.0, 1, 9839.64 / 170136.0, 160296.36, 0]),
    ("normal_cashout_overdraft",  # row 571051
     dict(step=24, type="CASH_OUT", amount=421662.72, oldbalanceOrg=0.0, oldbalanceDest=12044148.87),
     [1, 421662.72, 0.0, 12044148.87, 0, 1.0, -421662.72, 0]),
    ("normal_transfer_large",  # row 1818
     dict(step=1, type="TRANSFER", amount=2317408.88, oldbalanceOrg=4165916.16, oldbalanceDest=14437052.95),
     [4, 2317408.88, 4165916.16, 14437052.95, 1, 2317408.88 / 4165916.16, 1848507.28, 1]),
    ("normal_cash_in",  # row 389
     dict(step=1, type="CASH_IN", amount=143236.26, oldbalanceOrg=0.0, oldbalanceDest=608932.17),
     [0, 143236.26, 0.0, 608932.17, 1, 1.0, -143236.26, 0]),
    ("normal_debit",  # row 9
     dict(step=1, type="DEBIT", amount=5337.77, oldbalanceOrg=41720.0, oldbalanceDest=41898.0),
     [2, 5337.77, 41720.0, 41898.0, 1, 5337.77 / 41720.0, 36382.23, 0]),
]
IDS = [g[0] for g in GOLDEN]


def _telegram(row: dict) -> TransactionTelegram:
    """API가 받는 전문. step은 거래 시각(시)으로 들어온다."""
    return TransactionTelegram.model_validate({
        "header": {
            "telegram_no": "20260101MB0000000001",
            "channel_code": "MB",
            "transaction_dt": datetime(2026, 1, 1, row["step"] % 24, 30),
        },
        "body": {
            "transaction_type": row["type"],
            "amount": row["amount"],
            "sender": {"account_id": "C0000000001", "current_balance": row["oldbalanceOrg"]},
            "receiver": {"account_id": "C0000000002", "current_balance": row["oldbalanceDest"]},
        },
    })


def _train_path() -> np.ndarray:
    """학습 경로: CSV에서 읽은 것과 같은 DataFrame을 통째로 넣는다."""
    raw = pd.DataFrame([g[1] for g in GOLDEN])[RAW_COLS]
    return build_features(raw).to_numpy()


def test_train_path_matches_expected():
    expected = np.array([g[2] for g in GOLDEN], dtype=np.float32)
    np.testing.assert_array_equal(_train_path(), expected)


@pytest.mark.parametrize("i", range(len(GOLDEN)), ids=IDS)
def test_api_path_equals_train_path(i):
    api = telegram_to_features(_telegram(GOLDEN[i][1]))
    assert api.shape == (1, len(FEATURE_COLS)) and api.dtype == np.float32
    np.testing.assert_array_equal(api[0], _train_path()[i])


def test_unknown_type_rejected():
    raw = pd.DataFrame([dict(step=1, type="REFUND", amount=1.0, oldbalanceOrg=1.0, oldbalanceDest=0.0)])
    with pytest.raises(ValueError):
        build_features(raw)
