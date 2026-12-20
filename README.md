# 🛡️ Fintech FDS Agent
### 거래 사기 탐지 · 심사 API

> 캡스톤 디자인 프로젝트 | 원병찬 (1인 개발, 지도교수 자문)

---

## 📌 프로젝트 개요

비대면 금융 거래가 늘면서 사기 수법도 빠르게 바뀌고 있습니다.
규칙만으로 판단하는 FDS는 수법이 바뀔 때마다 규칙을 사람이 고쳐야 하는 한계가 있습니다.

이 프로젝트는 **ML 모델로 거래의 사기 위험 점수를 계산하는 심사 API**로,

- 거래 한 건을 **100ms 이내**에 심사하고 (같은 컨테이너 안 측정 p99 17.1 ms, 아래 응답 시간 참고)
- 위험 점수를 등급으로 나눠 **권고 조치(승인 → 추가인증 → 차단 → 계좌 동결)** 를 함께 돌려주며
- 모델이 왜 그 판단을 내렸는지 **SHAP 기여도**로 근거를 함께 제공합니다

> 조치는 응답과 감사 로그에 남기는 라벨입니다. 이 API가 계좌 상태를 직접 바꾸지는 않습니다.

---

## 🗂️ 데이터셋

### PaySim (Kaggle)

실제 금융 데이터는 개인정보 보호로 접근이 불가하여,
실제 모바일 금융 서비스의 거래 패턴을 통계적으로 모방한 합성 데이터셋을 활용했습니다.

| 항목 | 내용 |
|------|------|
| 총 거래 건수 | **6,362,620건** |
| 사기 거래 비율 | 약 **0.13%** (극심한 불균형) |
| 주요 컬럼 | `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud` |

> ⚠️ `Fraud.csv` 파일은 용량 문제로 저장소에 포함되지 않습니다.
> Kaggle의 [PaySim Financial Fraud Detection Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)에서 직접 다운로드하세요.
> 재학습에 쓴 파일의 SHA-256: `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`

### 데이터 불균형 해결 — 하이브리드 샘플링

전체 데이터의 0.13%만이 사기인 극심한 불균형 문제를 해결하기 위해,
단순 SMOTE 대신 **2단계 하이브리드 샘플링** 전략을 적용했습니다.

```
Step 1. RandomUnderSampler  →  정상:사기 = 10:1 로 정상 데이터 축소
Step 2. SMOTE               →  사기 데이터를 정상 데이터의 50% 수준까지 증식
```

### 피처 엔지니어링 (v3)

**심사 시점에 알 수 있는 값만** 씁니다. 학습(`ml/train.py`)과 서빙(API)이
같은 함수 `backend/app/services/features.py`의 `build_features`로 피처를 계산합니다.

| 피처 | 설명 |
|------|------|
| `type_enc` | 거래 유형 (CASH_IN=0, CASH_OUT=1, DEBIT=2, PAYMENT=3, TRANSFER=4) |
| `amount` | 거래 금액 |
| `oldbalanceOrg` / `oldbalanceDest` | 송금인 / 수취인의 거래 전 잔액 |
| `hour` | 거래 시각 (학습: `step % 24`, 서빙: 전문의 `transaction_dt.hour`) |
| `balance_drain_ratio` | 잔액 소진율 `amount / oldbalanceOrg` (0~1) |
| `orig_after_expected` | 거래가 실행되면 남을 잔액 `oldbalanceOrg - amount` (0이면 전액 이체, 음수면 잔액 초과) |
| `is_large_tx` | 100만 이상 TRANSFER / CASH_OUT |

> 이전 버전(v2, 노트북)은 거래 후 잔액(`newbalanceOrig` 등)과 그 파생 피처를 썼습니다.
> 이 값은 심사 시점에는 알 수 없어서, 서빙에서는 `old - amount`로 다시 계산되어 학습과 다른 값이 들어갔습니다.
> 자세한 내용은 [재검증 (v3)](#-재검증-v3--시간-분할누수-제거) 참고.

---

## 🧠 모델 구조 — Stacking Ensemble

```
[입력 데이터]
     │
     ├─── XGBoost  ───→  사기 확률 P1
     │
     └─── LightGBM ───→  사기 확률 P2
                               │
                      [P1, P2] 결합
                               │
               Logistic Regression (메타 모델)
                               │
                     최종 사기 확률 (0.0 ~ 1.0)
```

XGBoost와 LightGBM이 각각 독립적으로 사기 확률을 예측하고,
Logistic Regression 메타 모델이 두 예측을 종합하여 최종 확률을 산출합니다.

### 최종 모델 성능 (v3, 시간 분할 test)

step 기준 시간 분할(앞 70% 학습 / 다음 15% 검증 / 마지막 15% 테스트), 시드 3개 평균 ± 표준편차.

| 지표 | 결과 | 의미 |
|------|------|------|
| **ROC-AUC** | **1.0000 ± 0.0000** | 정상/사기 구분 능력 |
| **PR-AUC (AP)** | **0.9998 ± 0.0000** | 불균형 데이터에서의 구분 능력 |
| **Recall** | **99.53% ± 0.09%p** | test 사기 4,006건 중 평균 19건 미탐 |
| **Precision** | **100.00%** | test 정상 914,611건 중 오탐 0건 |

> 금융 보안에서는 사기를 놓치는 것(미탐)이 정상을 차단하는 것(오탐)보다 훨씬 큰 피해를 야기합니다.
> 따라서 **Recall을 핵심 지표**로 두고, 차단 임계값을 "검증 구간에서 Recall ≥ 0.99인 임계값 중 Precision 최대"로 정했습니다 (0.828).
>
> ⚠️ 이 점수는 PaySim 시뮬레이터의 특성(사기의 97.8%가 잔액 전액 이체)에 크게 기댑니다. [한계](#한계) 참고.

---

## 🏗️ 시스템 아키텍처

```
Fintech-FDS-Agent/
│
├── better_agent_v2.ipynb      ← 이전 모델(v2) 학습 노트북 (옛 결과 근거로 보존)
├── ml/
│   ├── train.py               ← 재학습·재검증 스크립트 (v3)
│   ├── bench_latency.py       ← 응답 시간 측정
│   ├── MODEL_CARD.md          ← 데이터·분할·시드·라이브러리·pkl 해시 (자동 생성)
│   ├── results/               ← metrics.json, latency.json
│   ├── Dockerfile             ← 학습·테스트·서빙 공용 환경
│   └── requirements-lock.txt
│
├── backend/                   ← FastAPI 서버
│   ├── main.py                ← 서버 진입점 (MLOps 파이프라인 포함)
│   ├── model_loader.py        ← 모델 로더 (GitHub Release → SHA-256 검증 → 로드)
│   ├── requirements.txt
│   ├── models/                ← manifest.json (커밋됨) + 기동 시 다운로드되는 .pkl
│   ├── data/                  ← SQLite DB 자동 생성
│   ├── tests/                 ← 피처·API 골든 테스트
│   └── app/
│       ├── config.py          ← 앱 이름·버전, CORS 설정
│       ├── models/database.py ← DB 스키마 및 더미 데이터
│       ├── schemas/telegram.py← 거래 전문 스키마 (Request/Response)
│       ├── services/features.py      ← 학습·서빙 공용 피처 계산
│       ├── services/model_service_v2.py ← ML 추론 엔진
│       └── routers/
│           ├── fds.py         ← /api/v1/fds/* 엔드포인트
│           └── accounts.py    ← /api/v1/accounts/* 엔드포인트
│
├── dashboard.py               ← Streamlit 대시보드 진입점
└── dashboard/                 ← 대시보드 모듈
    ├── utils/
    │   ├── constants.py       ← 더미 계좌, 시나리오, 색상 매핑
    │   ├── api_client.py      ← 백엔드 HTTP 통신 전담
    │   └── session.py         ← 세션 상태 관리
    ├── components/
    │   ├── sidebar.py         ← 사이드바 (시나리오 버튼, 통계)
    │   └── result_card.py     ← 심사 결과 카드 + 게이지
    └── pages/
        ├── tab_evaluate.py    ← 거래 심사 탭
        ├── tab_logs.py        ← 심사 이력 탭
        └── tab_stats.py       ← 통계 분석 탭
```

### 위험 등급별 권고 조치

| 위험 등급 | 점수 범위 | 권고 조치 |
|-----------|-----------|-----------|
| 🟢 SAFE | 0.00 ~ 0.10 | 자동 승인 |
| 🟡 LOW | 0.10 ~ 0.30 | 승인 + 로그 강화 |
| 🟠 MEDIUM | 0.30 ~ 차단 임계값 | SMS/ARS 추가 인증 요청 |
| 🔴 HIGH | 차단 임계값 ~ 0.85 | 즉시 거래 차단 |
| 🚨 CRITICAL | 0.85 ~ 1.00 | 계좌 동결 |

> 차단 임계값: ML 모드는 `backend/models/manifest.json`의 `block_threshold`(v3: **0.828**, 검증 구간에서 선택), Rule-Based 모드는 0.60.
> v3 ML 모드에서는 메타 모델 점수가 약 0.836에서 포화되어 **CRITICAL(계좌 동결)이 나오지 않습니다.** 사기 판정은 HIGH(차단)까지입니다.
>
> **규칙: 잔액 초과 출금은 차단합니다.** 입금(CASH_IN)을 뺀 거래에서 금액이 송금인 잔액보다 크면, 점수와 무관하게 등급을 최소 HIGH로 올려 차단합니다 (ML·Rule-Based 모드 공통).
> 모델 점수(`risk_score`)는 바꾸지 않고, 사유에 "→ 규칙 차단"을 남겨 모델 판단과 구분합니다.

---

## 🔬 재검증 (v3) — 시간 분할·누수 제거

이전 모델(v2, `better_agent_v2.ipynb`)의 평가 절차와 서빙 코드를 다시 점검했고,
`ml/train.py`로 재학습·재평가했습니다. 노트북은 옛 결과의 근거로 그대로 둡니다.

### 이전 버전에서 확인한 문제

| # | 문제 | 영향 |
|---|------|------|
| 1 | 메타 모델(LogisticRegression)을 **test 예측과 test 라벨로 학습**하고 같은 test로 평가 | 최종 지표가 낙관적으로 나옴 |
| 2 | XGBoost / LightGBM의 `eval_set`이 test | test 정보가 학습 과정에 노출됨 |
| 3 | 무작위 분할 (데이터에 시간 열 `step`이 있음) | 미래 거래로 과거를 맞히는 구조 |
| 4 | **학습 피처 ≠ 서빙 피처**: 학습은 실제 거래 후 잔액을 썼지만, 서빙은 `old - amount`로 다시 계산 | 16개 중 10개 피처가 서빙에서 상수가 되거나 정의가 달라짐. 중요도 1·3위(`balance_diff_orig`, `newbalanceOrig`)가 서빙에서 사실상 상수, `step`은 1로 고정, `isFlaggedFraud`는 데이터에 16건뿐인데 서빙 규칙으로는 40만 건에 1이 붙음 |

### 바꾼 절차

- **분할**: step 기준 시간 분할 train(step 1–323) / val(324–378) / test(379–743) = 70 / 15 / 15%
- **리샘플링**(언더샘플링 10:1 + SMOTE 0.5)은 train에만
- XGBoost(GPU)·LightGBM은 train으로 학습, `eval_set`은 val
- 메타 모델은 **val** 예측 확률로 학습, 차단 임계값도 val에서 선택 (기준을 먼저 정함: Recall ≥ 0.99 중 Precision 최대)
- test는 조합마다 마지막에 한 번만 평가, 시드 42 / 43 / 44 반복
- 피처는 심사 시점에 알 수 있는 8개로 제한, 학습·서빙 공용 함수로 계산 (골든 테스트로 두 경로의 피처 벡터와 API 점수가 같음을 확인)

### 옛 수치 vs 새 수치 (스태킹, test)

| 조건 | ROC-AUC | PR-AUC | Recall | Precision |
|------|---------|--------|--------|-----------|
| **v2 (노트북)**: 무작위 80/20, 메타를 test로 학습, `eval_set`=test, 임계값 0.5, 16개 피처 | 0.9997 | 0.9983 | 0.9976 | 0.9624 |
| 무작위 70/15/15, 누수 제거, 옛 16개 피처 | 0.9995 ± 0.0003 | 0.9971 ± 0.0012 | 0.9957 ± 0.0020 | 1.0000 ± 0.0000 |
| 무작위 70/15/15, 누수 제거, v3 8개 피처 | 0.9994 ± 0.0001 | 0.9974 ± 0.0011 | 0.9943 ± 0.0016 | 0.9965 ± 0.0061 |
| **v3: 시간 분할, 누수 제거, v3 8개 피처** | **1.0000 ± 0.0000** | **0.9998 ± 0.0000** | **0.9953 ± 0.0009** | **1.0000 ± 0.0000** |

- 새 수치는 시드 3개 평균 ± 표본표준편차. PR-AUC는 Average Precision (노트북의 사다리꼴 방식과 소수 4자리까지 같음).
- v2 수치는 노트북 출력 기준입니다 (이전 README의 Recall 99.70% / Precision 96.30%와 약간 다름).
- Precision이 오른 것은 임계값을 0.5 대신 검증 구간에서 골랐기 때문입니다 (v3: 0.828).

**v3 모델별 (시간 분할 test)**

| 모델 | ROC-AUC | PR-AUC | Recall | Precision | 미탐(FN, 4,006건 중) |
|------|---------|--------|--------|-----------|------|
| XGBoost 단독 | 1.0000 | 0.9997 | 0.9871 ± 0.0060 | 1.0000 | 52 ± 24 |
| LightGBM 단독 | 0.9999 | 0.9998 | 0.9898 ± 0.0041 | 1.0000 | 41 ± 17 |
| 스태킹 | 1.0000 | 0.9998 | 0.9953 ± 0.0009 | 1.0000 | 19 ± 4 |

### 피처 제거 실험 (스태킹, test)

| 실험 | 분할 | PR-AUC | Recall | Precision | 오탐(FP) |
|------|------|--------|--------|-----------|------|
| ① 옛 16개 피처 | 시간 | 0.9999 ± 0.0001 | 0.9953 ± 0.0009 | 1.0000 | 0 |
| ① 옛 16개 − `isFlaggedFraud` | 시간 | 0.9999 ± 0.0001 | 0.9968 ± 0.0007 | 1.0000 | 0 |
| ② v3 8개 | 시간 | 0.9998 ± 0.0000 | 0.9953 ± 0.0009 | 1.0000 | 0 |
| ② v3 − 잔액 파생 2개 (`balance_drain_ratio`, `orig_after_expected`) | 시간 | 0.9086 ± 0.0027 | 0.9893 ± 0.0017 | 0.2509 ± 0.0132 | 11,858 ± 802 |
| ② v3 − 잔액 파생 2개 | 무작위 | 0.8569 ± 0.0167 | 0.9919 ± 0.0032 | 0.1020 ± 0.0223 | 11,170 ± 2,827 |

- ① `isFlaggedFraud`는 빼도 차이가 시드 간 편차 수준입니다 (데이터에 16건뿐).
- ② 잔액 파생 피처 2개를 빼면 같은 Recall에서 오탐이 약 1.2만 건으로 늘어납니다. **성능 대부분이 "거래 금액 ≈ 거래 전 잔액" 패턴에서 나옵니다.**

### 응답 시간

`/api/v1/fds/evaluate` 순차 1,000건 요청, 앞 50건(워밍업) 제외 950건. 측정 중 ML 모드(`FDS_v3_time_split`).
uvicorn 워커 1개(CPU), 클라이언트는 같은 컨테이너 안(네트워크 지연 미포함).
요청마다 계좌 조회, 추론, SHAP, SQLite 원장·감사 로그 기록을 모두 거칩니다.

| 구간 | p50 | p95 | p99 |
|------|-----|-----|-----|
| 전 구간 (HTTP 왕복) | **9.3 ms** | **14.2 ms** | **17.1 ms** |
| 모델 심사 (`processing_time_ms`: 피처·추론·SHAP·등급 판단) | 6.1 ms | 9.8 ms | 12.1 ms |

> 같은 측정을 backend 폴더와 SQLite를 Windows 폴더 마운트에 둔 채로 하면 전 구간 p50 200.8 ms / p99 297.2 ms입니다.
> 차이는 대부분 요청마다 하는 SQLite 쓰기가 Windows↔Docker 파일 공유를 거치며 생깁니다. 원자료: `ml/results/latency.json`.
> 대시보드의 'API 왕복'은 Windows 호스트에서 Docker로 보낸 요청의 왕복 시간이라 이 표와 측정 조건이 다릅니다. '모델 심사'는 이 표의 같은 이름 행과 같은 값(`processing_time_ms`)입니다.

### 한계

- **PaySim은 시뮬레이션 데이터입니다.** 사기 거래의 97.8%가 잔액 전액 이체(`amount == oldbalanceOrg`)이고, 정상 거래에서는 거의 나오지 않습니다. 높은 점수는 이 패턴 덕분이며, 실제 금융 데이터에 그대로 옮겨진다고 볼 수 없습니다.
- 시간 분할 test 구간(후반 step)은 사기 비율이 0.436%로 train(0.082%)·val(0.058%)보다 높고, 정상 거래가 적습니다. Precision과 PR-AUC는 이 분포의 영향을 받습니다.
- `hour`는 학습에서 `step % 24`, 서빙에서 서버 시각을 씁니다. PaySim step이 실제 몇 시인지는 정의되어 있지 않습니다.
- 수취인의 거래 전 잔액(`oldbalanceDest`)은 다른 은행 계좌라면 실제로는 알기 어렵습니다. 이 API는 요청 전문으로 받습니다.

### 재현

```bash
# 환경 (Windows Smart App Control이 sklearn 확장 모듈을 막아 Linux 컨테이너 사용)
docker build -t fds-ml -f ml/Dockerfile backend

# 학습·평가 (GPU, 약 12분) → ml/results/metrics.json, backend/models/*.pkl + manifest.json, ml/MODEL_CARD.md
docker run --rm --gpus all -v "<repo>:/work" -v "<Fraud.csv 폴더>:/data:ro" -w /work fds-ml \
    python -u ml/train.py --data /data/Fraud.csv

# 골든 테스트 (학습 경로 = API 경로)
docker run --rm -v "<repo>:/work" -w /work/backend fds-ml \
    python -m pytest tests/test_features_golden.py tests/test_api_golden.py

# 대시보드 표시 규칙 테스트 (금액 입력·사유 문구, 저장소 루트에서 · streamlit 필요)
python -m pytest dashboard/tests -q
```

상세 수치는 `ml/results/metrics.json`, 데이터·라이브러리 버전과 pkl SHA-256은 `ml/MODEL_CARD.md`에 있습니다.

---

## ☁️ MLOps 아키텍처 — 동적 모델 로딩

### 설계 원칙

모델 바이너리(`.pkl`)는 소스코드와 완전히 분리하여 관리합니다.
대신 각 pkl의 SHA-256과 피처 순서를 담은 `backend/models/manifest.json`은 코드와 함께 커밋합니다.

```
Git 저장소 (코드)                    정적 스토리지 (모델)
──────────────                      ──────────────────────
main.py                             GitHub Release (model-v3)
model_loader.py              ←───   base_models.pkl
backend/models/manifest.json        meta_model.pkl
...
```

### 서버 기동 시 자동 파이프라인

```
서버 시작 (uvicorn)
      │
      ▼
backend/models/ 에 .pkl 존재 여부 확인
      │
  ┌───┴────────────────────┐
  │ 없음                   │ 있음 (캐시 히트)
  ▼                        │
GitHub Release에서          │
자동 Pull (urllib)         │
      │                    │
      ▼                    ▼
manifest.json과 대조: pkl SHA-256, 피처 순서
      │ (하나라도 다르면 로드하지 않고 Rule-Based 폴백)
      ▼
  joblib.load()
      │
      ▼
fds_service (글로벌 객체) 바인딩
      │
      ▼
  ML 모드 활성화
  (실패 시 → Rule-Based 폴백)
```

### 클라우드 모델 서빙과의 비교

> **한 줄 요약:** 서버 기동 시 정적 스토리지(GitHub Release)에서 모델 파일을 받아 로컬에 캐싱하고, 해시를 검증한 뒤 메모리에 올립니다. AWS SageMaker·GCP Vertex AI가 S3/GCS에서 모델을 받아 서빙하는 흐름을 단순화한 형태입니다.

| 항목 | 본 프로젝트 | 현업 (AWS) |
|------|-------------|------------|
| 모델 저장소 | GitHub Release | S3 Model Registry |
| Pull 방식 | urllib (표준 라이브러리) | boto3.download_file() |
| 로컬 캐싱 경로 | backend/models/ | /tmp/model/ (컨테이너) |
| 서빙 진입점 | FastAPI lifespan | SageMaker Endpoint |
| 폴백 전략 | Rule-Based 엔진 | 이전 버전 모델 |
| 무결성 검증 | manifest.json SHA-256 대조 (로드 전) | ETag / 버전 해시 비교 |

> **다른 스토리지로 옮길 때:** 공개 URL이나 presigned URL이면 `model_loader.py` 의 `RELEASE_BASE_URL` 만 바꾸면 됩니다.
> 인증이 필요한 S3 / GCS라면 다운로드 부분(`urllib`)을 SDK 호출로 바꿔야 합니다.

---

## 🚀 실행 방법

### 사전 준비

- Python 3.9 이상 (재학습·테스트는 3.12로 확인, `ml/Dockerfile`)

### Step 1 — 백엔드 서버 실행

```bash
cd backend

# 가상환경 생성 및 활성화 (처음 한 번만)
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac / Linux

# 패키지 설치 (처음 한 번만)
pip install -r requirements.txt
pip install "streamlit>=1.52" plotly  # 대시보드용

# 서버 실행
uvicorn main:app --reload --port 8000
```

> 📥 서버 최초 기동 시 `backend/models/` 폴더에 모델 파일이 없으면
> **자동으로 GitHub Release(`model-v3`)에서 다운로드**하고, `manifest.json`의 SHA-256과 대조한 뒤 로드합니다.
> 이후 재실행부터는 캐시된 파일을 검증 후 바로 로드합니다.
> 이전 버전(v2) pkl이 남아 있으면 해시가 달라 로드되지 않으니, 지우고 재시작하세요.

서버가 뜨면 아래 주소에서 API 문서를 확인할 수 있습니다.
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Step 2 — Streamlit 대시보드 실행

```bash
# 프로젝트 루트에서 실행 (backend 폴더 아님)
streamlit run dashboard.py
```

브라우저에서 http://localhost:8501 로 접속하면 시뮬레이션 대시보드가 열립니다.

---

## 🖥️ 시뮬레이션 대시보드

FastAPI 백엔드와 연동되는 거래 심사 시뮬레이션 UI입니다 (더미 계좌 사용).

### 주요 기능

| 탭 | 기능 |
|----|------|
| 🔍 거래 심사 | 시나리오 선택 또는 직접 입력 → 거래 심사하기 → 위험 점수, 권고 조치, 심사 사유와 XGBoost SHAP 확인 |
| 📋 심사 이력 | 세션 로그 + 서버 DB 로그 동시 조회, 등급/조치별 필터 |
| 📊 통계 분석 | 위험 등급 파이차트, 시간대별 바차트, 세션 스캐터 플롯 |

### 사이드바 빠른 시나리오

v3 ML 모드에서 대시보드로 실행한 결과입니다.

| 시나리오 | 입력 | v2 예상 | v3 결과 (점수) |
|----------|------|---------|----------------|
| 소액 이체 | TRANSFER 5만 / 잔액 150만 (3.3%), 가맹점 | SAFE | SAFE → 승인 (0.0001) |
| 잔액 대비 고액 이체 | TRANSFER 27.5만 / 잔액 32만 (85.9%), 가맹점 | LOW ~ MEDIUM | SAFE → 승인 (0.0001) |
| 신규 기기에서 출금 | CASH_OUT 800만 / 잔액 980만 (81.6%), 개인 | HIGH → 차단 | MEDIUM → 추가인증 (0.7480) |
| 고위험 계좌 간 이체 | TRANSFER 1,400만 / 잔액 1,500만 (93.3%), 개인 | CRITICAL → 동결 | HIGH → 차단 (0.8335) |
| 잔액 초과 이체 | TRANSFER 200만 / 잔액 87만 (230%), 개인 | CRITICAL | HIGH → 차단, **규칙** (모델 점수 0.0001) |

> - v3 ML 모드에서는 CRITICAL(계좌 동결)이 나오지 않습니다 (메타 모델 점수가 약 0.836에서 포화).
> - **잔액 초과 거래는 규칙으로 차단합니다.** 모델만으로는 승인됩니다. PaySim에서 사기는 잔액을 정확히 전액 보내는 거래이고, 금액이 잔액보다 큰 거래는 대부분 거래 전 잔액이 0으로 기록된 정상 거래라서 모델이 이를 정상으로 배웠기 때문입니다.
> - 신규 기기 / 신규 수취인 / 1시간 내 거래 건수는 ML 점수에 들어가지 않습니다. Rule-Based 엔진과 사유 문장에만 쓰입니다.

---

## 🔌 API 엔드포인트

| Method | 경로 | 설명 |
|--------|------|------|
| `POST` | `/api/v1/fds/evaluate` | 단건 거래 FDS 심사 |
| `POST` | `/api/v1/fds/batch` | 배치(다건) 거래 분석 |
| `GET` | `/api/v1/fds/health` | 서비스 상태 확인 |
| `GET` | `/api/v1/fds/logs` | 심사 이력 조회 |
| `GET` | `/api/v1/fds/stats` | 통계 데이터 (대시보드용) |
| `GET` | `/api/v1/accounts/` | 전체 계좌 목록 조회 |

---

## 🛠️ 기술 스택

| 구분 | 기술 |
|------|------|
| ML 모델 | XGBoost, LightGBM, Scikit-learn (Stacking Ensemble) |
| 불균형 처리 | Imbalanced-learn (SMOTE + RandomUnderSampler) |
| 백엔드 | FastAPI, Pydantic, SQLite |
| 프론트엔드 | Streamlit, Plotly |
| MLOps | GitHub Release (정적 모델 스토리지), manifest SHA-256 검증 |
| 학습 환경 | `ml/train.py` + Docker (XGBoost GPU, LightGBM CPU) |
| 모델 직렬화 | Joblib |

---

## 📈 현재 진행 상황

- [x] 데이터 전처리 및 피처 엔지니어링
- [x] XGBoost + LightGBM Stacking Ensemble 학습
- [x] 재검증 v3: 시간 분할, 평가 누수 제거, 학습·서빙 피처 통일 (시간 분할 test Recall 99.53%, PR-AUC 0.9998)
- [x] FastAPI 백엔드 구축 (거래 심사 / 배치 분석 / 심사 이력 / 통계)
- [x] SQLite 기반 거래 원장 및 FDS 감사 로그 DB
- [x] Rule-Based 폴백 엔진 (모델 파일 없이도 동작)
- [x] Streamlit 거래 심사 시뮬레이션 대시보드 (모듈화 완료)
- [x] MLOps 동적 모델 로딩 (GitHub Release → Startup 자동 Pull → SHA-256 검증 → 로컬 캐싱)
- [ ] SHAP 기반 XAI 고도화
- [ ] Docker 컨테이너화 및 클라우드 배포
- [ ] LSTM / GNN 기반 시계열·네트워크 분석 도입

---

## 📁 .gitignore 주요 제외 항목

```
backend/.venv/          # 가상환경
backend/data/*.db       # SQLite DB (서버 실행 시 자동 생성)
backend/models/*.pkl    # 학습된 모델 파일 (서버 기동 시 자동 다운로드)
```

모델 파일(`.pkl`)은 용량 문제로 저장소에 포함되지 않습니다.
서버 최초 기동 시 `model_loader.py` 가 GitHub Release에서 자동으로 다운로드합니다.

---

## 📝 향후 계획

본 프로젝트는 추후 논문으로 정리하여 학술지 또는 학술대회에 게재할 예정입니다.