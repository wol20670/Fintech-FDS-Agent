"""
학습(ml/train.py)과 서빙(model_service_v2)이 같이 쓰는 피처 계산.

심사 시점에 알 수 있는 값만 쓴다: 거래 유형, 금액, 송금인·수취인의 거래 전 잔액, 시각.
거래 후 잔액(newbalanceOrig/newbalanceDest)과 isFlaggedFraud는 쓰지 않는다.
  - 거래 후 잔액: 거래가 끝나야 알 수 있다.
  - isFlaggedFraud: 데이터에 16건뿐이고 생성 규칙을 서빙에서 재현할 수 없다.

원본 열(RAW_COLS)은 PaySim 열 이름을 쓴다. 서빙은 telegram_to_raw로 전문을 원본 열로 옮긴 뒤
같은 build_features를 부른다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLS = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]

FEATURE_COLS = [
    "type_enc",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "hour",
    "balance_drain_ratio",
    "orig_after_expected",
    "is_large_tx",
]

# 노트북 LabelEncoder(알파벳순)와 같은 값
TX_TYPE_ENCODING = {"CASH_IN": 0, "CASH_OUT": 1, "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4}

LARGE_TX_AMOUNT = 1_000_000
EPS = 1e-9


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """RAW_COLS 원본 → FEATURE_COLS 순서의 float32 DataFrame. 계산은 float64로 하고 마지막에 내린다."""
    type_enc = raw["type"].map(TX_TYPE_ENCODING)
    if type_enc.isna().any():
        raise ValueError(f"unknown transaction type: {sorted(set(raw['type'][type_enc.isna()]))}")

    amount = raw["amount"].astype("float64")
    old_orig = raw["oldbalanceOrg"].astype("float64")

    out = pd.DataFrame(
        {
            "type_enc": type_enc,
            "amount": amount,
            "oldbalanceOrg": old_orig,
            "oldbalanceDest": raw["oldbalanceDest"].astype("float64"),
            # step은 시뮬레이션 시작부터의 시간(1~743). 시간 분할에서 범위 밖 값이 되지 않게 하루 중 시각만 쓴다.
            "hour": raw["step"].astype("int64") % 24,
            "balance_drain_ratio": (amount / (old_orig + EPS)).clip(0, 1),
            # 거래가 그대로 실행되면 남을 잔액. 0이면 전액 이체, 음수면 잔액 초과.
            "orig_after_expected": old_orig - amount,
            "is_large_tx": ((amount >= LARGE_TX_AMOUNT) & type_enc.isin([1, 4])).astype("int64"),
        },
        index=raw.index,
    )
    return out[FEATURE_COLS].astype("float32")


def telegram_to_raw(telegram) -> pd.DataFrame:
    """거래 전문 1건 → RAW_COLS 1행. step 자리에는 거래 시각(시)을 넣는다(build_features에서 % 24)."""
    body = telegram.body
    return pd.DataFrame(
        [
            {
                "step": telegram.header.transaction_dt.hour,
                "type": body.transaction_type.value,
                "amount": body.amount,
                "oldbalanceOrg": body.sender.current_balance,
                "oldbalanceDest": body.receiver.current_balance,
            }
        ],
        columns=RAW_COLS,
    )


def telegram_to_features(telegram) -> np.ndarray:
    """서빙 경로: 전문 1건 → (1, len(FEATURE_COLS)) float32 배열."""
    return build_features(telegram_to_raw(telegram)).to_numpy()
