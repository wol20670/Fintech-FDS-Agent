"""
═══════════════════════════════════════════════════════════════
model_loader.py  —  FDS 모델 로더
═══════════════════════════════════════════════════════════════

흐름 (서버 Startup):
  1. backend/models/ 에 .pkl이 없으면 GitHub Release에서 받는다 (있으면 재다운로드 안 함)
  2. backend/models/manifest.json (레포에 커밋됨, ml/train.py가 생성)과 대조한다
     - 각 pkl의 SHA-256
     - 피처 순서 (app/services/features.FEATURE_COLS)
  3. 모두 맞을 때만 joblib.load → fds_service 에 바인딩
  4. 하나라도 실패하면 Rule-Based 폴백 (서비스는 계속 동작)

joblib.load는 pickle이라 파일 안의 코드를 실행할 수 있다. 그래서 해시 대조를 로드보다 먼저 한다.
다른 스토리지로 옮길 때: 공개 URL이나 presigned URL이면 RELEASE_BASE_URL만 바꾸면 된다.
인증이 필요한 S3/GCS라면 _download_file(urlretrieve)을 SDK 호출로 바꿔야 한다.
═══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

from app.services.features import FEATURE_COLS

logger = logging.getLogger(__name__)

MODEL_RELEASE_TAG = "model-v3"
RELEASE_BASE_URL = (
    f"https://github.com/wol20670/Fintech-FDS-Agent/releases/download/{MODEL_RELEASE_TAG}"
)
MODEL_FILES = ("base_models.pkl", "meta_model.pkl")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MANIFEST_PATH = MODEL_DIR / "manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> bool:
    """임시 파일로 받은 뒤 이름을 바꾼다 (중간에 끊겨도 반쪽 파일이 남지 않게)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info(f"[MODEL_LOADER] 다운로드 시작: {url}")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        logger.info(f"[MODEL_LOADER] 다운로드 완료: {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
        return True
    except Exception as e:
        tmp.unlink(missing_ok=True)
        logger.error(f"[MODEL_LOADER] 다운로드 실패: {dest.name} → {e}")
        return False


def ensure_models_available() -> bool:
    """없는 파일만 받는다. 이미 있는 파일은 그대로 두고 검증 단계에서 해시로 판단한다."""
    all_ok = True
    for name in MODEL_FILES:
        dest = MODEL_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            logger.info(f"[MODEL_LOADER] 캐시 히트: {name} → 다운로드 스킵")
            continue
        all_ok &= _download_file(f"{RELEASE_BASE_URL}/{name}", dest)
    return all_ok


def verify_models() -> dict | None:
    """manifest와 대조해 통과하면 manifest를, 아니면 None을 돌려준다."""
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error(f"[MODEL_LOADER] manifest 읽기 실패 ({MANIFEST_PATH}): {e}")
        return None

    if manifest.get("feature_cols") != FEATURE_COLS:
        logger.error(
            f"[MODEL_LOADER] 피처 불일치: manifest={manifest.get('feature_cols')} "
            f"서빙={FEATURE_COLS}"
        )
        return None

    for name in MODEL_FILES:
        expected = manifest.get("files", {}).get(name)
        actual = _sha256(MODEL_DIR / name)
        if actual != expected:
            logger.error(
                f"[MODEL_LOADER] SHA-256 불일치: {name} expected={expected} actual={actual} "
                f"→ 로드하지 않음 (옛 모델 파일이면 지우고 재시작하면 새로 받는다)"
            )
            return None
    logger.info(f"[MODEL_LOADER] SHA-256·피처 검증 통과 ({manifest.get('model_version')})")
    return manifest


async def initialize_model_pipeline(model_service) -> str:
    """서버 Startup에서 호출. 반환: "ML" 또는 "Rule-Based"."""
    logger.info("[MODEL_LOADER] ════ 모델 파이프라인 초기화 시작 ════")

    if not ensure_models_available():
        logger.warning("[MODEL_LOADER] 모델 파일 준비 실패 → Rule-Based 폴백")
        return "Rule-Based"

    manifest = verify_models()
    if manifest is None:
        logger.warning("[MODEL_LOADER] 모델 검증 실패 → Rule-Based 폴백")
        return "Rule-Based"

    try:
        model_service.load_models(str(MODEL_DIR), manifest)
    except Exception as e:
        logger.error(f"[MODEL_LOADER] 모델 로드 예외: {e}")

    mode = "ML" if model_service.is_ml_mode else "Rule-Based"
    logger.info(f"[MODEL_LOADER] ════ 파이프라인 완료 → 추론 모드: {mode} ════")
    return mode
