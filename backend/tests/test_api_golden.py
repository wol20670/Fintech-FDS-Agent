"""
서빙 골든 테스트: 골든 샘플의 API 점수가 학습 경로(ml/train.py와 같은 계산) 점수와 같은지,
manifest 검증이 바뀐 pkl을 막는지. backend/models/*.pkl 이 있어야 한다 (없으면 skip).
실행: backend/에서 python -m pytest tests/test_api_golden.py
"""

import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import model_loader
from app.services.features import RAW_COLS, build_features
from tests.test_features_golden import GOLDEN, IDS, _telegram

pytestmark = pytest.mark.skipif(
    not all((model_loader.MODEL_DIR / n).exists() for n in model_loader.MODEL_FILES),
    reason="backend/models/*.pkl 없음",
)


def _train_path_scores() -> np.ndarray:
    """학습 경로: 골든 행 전체를 DataFrame으로 build_features → base 2개 → 메타."""
    (xgb_m, lgbm_m) = joblib.load(model_loader.MODEL_DIR / "base_models.pkl")
    meta = joblib.load(model_loader.MODEL_DIR / "meta_model.pkl")
    X = build_features(pd.DataFrame([g[1] for g in GOLDEN])[RAW_COLS])
    p = np.column_stack([xgb_m.predict_proba(X)[:, 1], lgbm_m.predict_proba(X)[:, 1]])
    return meta.predict_proba(p)[:, 1]


@pytest.fixture(scope="module")
def client():
    from main import app
    with TestClient(app) as c:
        yield c


def test_health_is_ml(client):
    h = client.get("/api/v1/fds/health").json()
    manifest = model_loader.verify_models()
    assert h["model_mode"] == "ML Stacking Ensemble"
    assert h["model_version"] == manifest["model_version"]


@pytest.mark.parametrize("i", range(len(GOLDEN)), ids=IDS)
def test_api_score_equals_train_path(client, i):
    expected = _train_path_scores()[i]
    threshold = model_loader.verify_models()["block_threshold"]
    tg = _telegram(GOLDEN[i][1]).model_dump(mode="json")
    tg["header"]["telegram_no"] = f"20260101GT{i:010d}"
    r = client.post("/api/v1/fds/evaluate", json=tg)
    assert r.status_code == 200, r.text
    res = r.json()["fds_result"]
    assert res["risk_score"] == round(float(expected), 6)  # 규칙은 점수를 바꾸지 않는다
    row = GOLDEN[i][1]
    overdraft = row["type"] != "CASH_IN" and row["amount"] > row["oldbalanceOrg"]
    assert (res["action"] in ("BLOCK", "FREEZE")) == (expected >= threshold or overdraft)


def test_tampered_model_is_rejected(tmp_path, monkeypatch):
    for n in (*model_loader.MODEL_FILES, "manifest.json"):
        shutil.copy(model_loader.MODEL_DIR / n, tmp_path / n)
    monkeypatch.setattr(model_loader, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(model_loader, "MANIFEST_PATH", tmp_path / "manifest.json")
    assert model_loader.verify_models() is not None

    with open(tmp_path / "meta_model.pkl", "ab") as f:
        f.write(b"\0")
    assert model_loader.verify_models() is None
