"""
═══════════════════════════════════════════════════════════════
FDS 모델 추론 서비스
═══════════════════════════════════════════════════════════════
ml/train.py 로 학습된 모델(v3)에 대응.
피처는 app/services/features.py 에서 학습과 같은 함수로 계산한다
(심사 시점에 알 수 있는 8개 피처). 차단 임계값·모델 버전은
backend/models/manifest.json 에서 받는다 (model_loader가 검증 후 전달).
═══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.services.features import FEATURE_COLS, build_features, telegram_to_raw
from app.schemas.telegram import (
    TransactionTelegram, FDSResult, TransactionResponse,
    RiskLevel, TransactionType, mask_account_id
)
from app.models.database import get_tx_stats, get_account_info

logger = logging.getLogger(__name__)


class FDSModelService:
    """FDS 모델 추론 서비스 (싱글톤)."""

    _instance: Optional[FDSModelService] = None
    _base_models = None
    _meta_model  = None
    _model_loaded: bool = False
    _explainer   = None
    # 이 점수 이상이면 HIGH(BLOCK) 이상. ML 모드에서는 manifest의 block_threshold(val에서 고른 값)
    _block_threshold: float = 0.6
    _model_version: str = "Rule_Based_v2"

    FEATURE_NAMES_KO = {
        "type_enc":            "거래 유형",
        "amount":              "거래 금액",
        "oldbalanceOrg":       "송금인 거래전 잔액",
        "oldbalanceDest":      "수취인 거래전 잔액",
        "hour":                "거래 시각",
        "balance_drain_ratio": "잔액 소진율",
        "orig_after_expected": "거래 후 예상 잔액",
        "is_large_tx":         "고액 거래 여부",
    }

    def _compute_shap(self, features: pd.DataFrame) -> dict:
        """SHAP 피처 기여도 계산. 상위 6개만 반환."""
        if self._explainer is None:
            return {}
        try:
            shap_vals = self._explainer.shap_values(features)[0]  # 1건
            pairs = sorted(
                zip(FEATURE_COLS, shap_vals.tolist()),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:6]
            return {
                self.FEATURE_NAMES_KO.get(k, k): round(v, 4)
                for k, v in pairs
            }
        except Exception as e:
            logger.warning(f"[SHAP] 계산 실패: {e}")
            return {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_models(self, model_dir: str, manifest: dict):
        """model_loader가 manifest와 SHA-256을 확인한 뒤에만 부른다."""
        base_path = Path(model_dir) / "base_models.pkl"
        meta_path = Path(model_dir) / "meta_model.pkl"

        try:
            import joblib
            if base_path.exists() and meta_path.exists():
                self._base_models = joblib.load(base_path)
                self._meta_model  = joblib.load(meta_path)
                self._block_threshold = float(manifest["block_threshold"])
                self._model_version = manifest["model_version"]
                self._model_loaded = True
                logger.info(
                    f"[MODEL] ML 모델 로드 완료 ({self._model_version}, "
                    f"차단 임계값 {self._block_threshold:.6f}): {model_dir}"
                )

                # SHAP explainer 초기화
                try:
                    import shap
                    xgb_m, _ = self._base_models
                    self._explainer = shap.TreeExplainer(xgb_m)
                    logger.info("[MODEL] SHAP TreeExplainer 초기화 완료")
                except Exception as shap_e:
                    self._explainer = None
                    logger.warning(f"[MODEL] SHAP 초기화 실패 (SHAP 없이 동작): {shap_e}")
            else:
                self._model_loaded = False
                logger.warning("[MODEL] 모델 파일 미발견 → Rule-Based 폴백")
        except Exception as e:
            self._model_loaded = False
            logger.error(f"[MODEL] 로드 실패: {e}")

    @property
    def is_ml_mode(self) -> bool:
        return self._model_loaded

    @property
    def model_version(self) -> str:
        return self._model_version

    # ════════════════════════════════════════
    # ML 추론
    # ════════════════════════════════════════

    def _predict_ml(self, features: pd.DataFrame) -> float:
        xgb_m, lgbm_m = self._base_models
        p1 = xgb_m.predict_proba(features)[:, 1]
        p2 = lgbm_m.predict_proba(features)[:, 1]
        meta_in    = np.column_stack([p1, p2])
        final_prob = self._meta_model.predict_proba(meta_in)[:, 1]
        return float(final_prob[0])

    # ════════════════════════════════════════
    # Rule-Based 폴백 (v2 강화)
    # ════════════════════════════════════════

    def _predict_rule_based(self, telegram: TransactionTelegram) -> float:
        body   = telegram.body
        meta   = telegram.fds_metadata
        amount = body.amount
        bal    = body.sender.current_balance
        eps    = 1e-9
        score  = 0.0

        # 잔액 초과
        if amount > bal and bal > 0:
            score += 0.45

        # 잔액 소진율 기반 (v2 신규 규칙)
        drain = amount / (bal + eps)
        if drain >= 0.95:
            score += 0.30
        elif drain >= 0.80:
            score += 0.20
        elif drain >= 0.50:
            score += 0.10

        # 거래 유형 + 금액
        if body.transaction_type in [
            TransactionType.TRANSFER, TransactionType.CASH_OUT
        ]:
            if amount >= 1_000_000:
                score += 0.15
            if amount >= 5_000_000:
                score += 0.10

        # 수취인 유형
        if body.receiver.account_type == "C":
            score += 0.05

        # FDS 메타데이터
        if meta:
            if meta.tx_count_1h and meta.tx_count_1h >= 5:
                score += 0.15
            if meta.is_new_device:
                score += 0.10
            if meta.is_new_receiver:
                score += 0.10

        # DB 패턴
        try:
            stats_1h  = get_tx_stats(body.sender.account_id, hours=1)
            stats_24h = get_tx_stats(body.sender.account_id, hours=24)
            if stats_1h["tx_count"] >= 3:
                score += 0.10
            if stats_24h["avg_amount"] > 0 and amount > stats_24h["avg_amount"] * 3:
                score += 0.15
        except Exception:
            pass

        return min(score, 1.0)

    # ════════════════════════════════════════
    # 등급 / 대응 / XAI
    # ════════════════════════════════════════

    def _score_to_risk_level(self, score: float) -> RiskLevel:
        # 차단(HIGH 이상) 경계 = _block_threshold. 임계값이 0.85를 넘으면 CRITICAL 경계도 같이 올린다.
        block = self._block_threshold
        if score < 0.1:                return RiskLevel.SAFE
        elif score < 0.3:              return RiskLevel.LOW
        elif score < block:            return RiskLevel.MEDIUM
        elif score < max(0.85, block): return RiskLevel.HIGH
        else:                          return RiskLevel.CRITICAL

    @staticmethod
    def _determine_action(risk_level: RiskLevel) -> str:
        return {
            RiskLevel.SAFE:     "APPROVE",
            RiskLevel.LOW:      "APPROVE",
            RiskLevel.MEDIUM:   "HOLD",
            RiskLevel.HIGH:     "BLOCK",
            RiskLevel.CRITICAL: "FREEZE",
        }[risk_level]

    @staticmethod
    def _is_overdraft(telegram: TransactionTelegram) -> bool:
        """출금성 거래(CASH_IN 제외)에서 금액이 송금인 잔액보다 크면 True."""
        body = telegram.body
        return (body.transaction_type != TransactionType.CASH_IN
                and body.amount > body.sender.current_balance)

    def _generate_reason(
        self, telegram: TransactionTelegram,
        score: float, risk_level: RiskLevel
    ) -> str:
        reasons = []
        body    = telegram.body
        meta    = telegram.fds_metadata
        bal     = body.sender.current_balance
        amount  = body.amount
        eps     = 1e-9

        engine = f"ML Stacking Ensemble {self._model_version}" if self._model_loaded else "Rule-Based Engine v2"
        reasons.append(f"[{engine}] 리스크 점수: {score:.4f}")

        # 잔액 소진율 (v2 핵심 설명)
        drain = amount / (bal + eps)
        if drain > 1.0:
            pass  # 잔액 초과는 아래 규칙 차단 사유가 설명한다(소진율 사유를 붙이지 않는다)
        elif drain >= 0.95:
            reasons.append(f"잔액 거의 전액 이체 (소진율 {drain*100:.1f}%)")
        elif drain >= 0.80:
            reasons.append(f"잔액 대비 고액 거래 (소진율 {drain*100:.1f}%)")

        # 잔액 초과 (입금 제외) → 규칙 차단
        if self._is_overdraft(telegram):
            reasons.append(f"잔액 초과 거래 (잔액 ₩{bal:,.0f} < 거래액 ₩{amount:,.0f}) → 규칙 차단")

        # 거래 유형
        if body.transaction_type in [
            TransactionType.TRANSFER, TransactionType.CASH_OUT
        ] and amount >= 1_000_000:
            reasons.append(f"고액 {body.transaction_type.value} 거래 (₩{amount:,.0f})")

        # 수취인 유형
        if body.receiver.account_type == "C":
            reasons.append("수취인이 개인 계좌 (가맹점 아님)")
        else:
            reasons.append("수취인이 가맹점 계좌")

        # 메타데이터
        if meta:
            if meta.is_new_device:
                reasons.append("신규 디바이스에서 접속")
            if meta.is_new_receiver:
                reasons.append("최초 거래하는 수취인")
            if meta.tx_count_1h and meta.tx_count_1h >= 3:
                reasons.append(f"최근 1시간 내 {meta.tx_count_1h}건 거래 (속도 제한 주의)")

        if len(reasons) == 1:
            reasons.append("특이사항 없음 - 정상 패턴")

        return " | ".join(reasons)

    # ════════════════════════════════════════
    # 메인 심사
    # ════════════════════════════════════════

    def evaluate_transaction(self, telegram: TransactionTelegram) -> TransactionResponse:
        start = time.time()

        shap_data = {}
        if self._model_loaded:
            features   = build_features(telegram_to_raw(telegram))  # 학습과 같은 함수
            risk_score = self._predict_ml(features)
            shap_data  = self._compute_shap(features)
        else:
            risk_score = self._predict_rule_based(telegram)

        risk_level = self._score_to_risk_level(risk_score)
        # 규칙: 잔액 초과 출금은 점수와 무관하게 차단 (v3 모델은 PaySim 특성상 이를 정상으로 배움)
        if self._is_overdraft(telegram) and risk_level in (RiskLevel.SAFE, RiskLevel.LOW, RiskLevel.MEDIUM):
            risk_level = RiskLevel.HIGH
        action     = self._determine_action(risk_level)
        reason     = self._generate_reason(telegram, risk_score, risk_level)
        proc_ms    = (time.time() - start) * 1000

        return TransactionResponse(
            header=telegram.header,
            fds_result=FDSResult(
                risk_score=round(risk_score, 6),
                risk_level=risk_level,
                action=action,
                reason=reason,
                model_version=self._model_version,
                processing_time_ms=round(proc_ms, 2),
                shap_values=shap_data,
            ),
        )


# 싱글톤
fds_service = FDSModelService()