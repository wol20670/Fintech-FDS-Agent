"""
공통 상수 및 더미 데이터 정의
- API 주소, 계좌 목록, 시나리오, 색상 매핑 등
- 변경이 필요한 값은 여기서만 수정하면 됩니다

[PaySim 모델 특성 메모]
PaySim 학습 데이터에서 사기 거래는 아래 조건에서만 발생합니다:
  - 거래 유형: TRANSFER 또는 CASH_OUT 만 해당
  - 수취인 유형: 반드시 개인 계좌(C)여야 높은 위험도 판정
  - 가맹점(M) 수취 거래는 학습 데이터에 사기가 없어 항상 SAFE 판정
따라서 고위험 시나리오는 수취인을 개인 계좌(C)로 설정해야 합니다.
"""

API_BASE = "http://localhost:8000/api/v1"

# ── 더미 계좌 (시나리오의 거래 전 잔액은 서버 원장과 독립적) ──
ACCOUNTS = {
    "C1000000001": {"name": "김*현", "grade": "NORMAL",  "balance": 1_500_000,  "type": "C"},
    "C1000000002": {"name": "이*수", "grade": "NORMAL",  "balance": 2_300_000,  "type": "C"},
    "C1000000003": {"name": "박*진", "grade": "NORMAL",  "balance": 870_000,    "type": "C"},
    "C1000000004": {"name": "최*미", "grade": "NORMAL",  "balance": 5_100_000,  "type": "C"},
    "C1000000005": {"name": "정*호", "grade": "NORMAL",  "balance": 320_000,    "type": "C"},
    "C1000000008": {"name": "한*석", "grade": "CAUTION", "balance": 9_800_000,  "type": "C"},
    "C1000000009": {"name": "서*영", "grade": "CAUTION", "balance": 4_500_000,  "type": "C"},
    "C1000000010": {"name": "임*우", "grade": "HIGH",    "balance": 15_000_000, "type": "C"},
    "C1000000011": {"name": "오*철", "grade": "HIGH", "balance": 0, "type": "C"},
    "M2000000001": {"name": "대형마트A",   "grade": "NORMAL", "balance": 50_000_000, "type": "M"},
    "M2000000002": {"name": "온라인쇼핑B", "grade": "NORMAL", "balance": 30_000_000, "type": "M"},
    
}

# ── 빠른 시나리오 ──
# [PaySim 주의사항]
# ML 모델이 사기로 학습한 패턴: TRANSFER/CASH_OUT + 수취인 개인(C) + 잔액 전액 이체
# 가맹점(M) 수취 거래는 PaySim에서 사기가 없어 항상 낮은 위험도로 판정됨
SCENARIOS = [
    {
        "label": "소액 이체",
        "icon":  ":material/swap_horiz:",
        "desc":  "김*현 → 대형마트A / 50,000원",
        "params": dict(
            sender="C1000000001", receiver="M2000000001",
            tx_type="TRANSFER", amount=50_000,
            channel="MB", new_device=False, new_receiver=False, cnt_1h=1,
        ),
    },
    {
        "label": "잔액 대비 고액 이체",
        "icon":  ":material/database:",
        "desc":  "정*호 → 대형마트A / 275,000원 (잔액 86%)",
        "params": dict(
            sender="C1000000005", receiver="M2000000001",
            tx_type="TRANSFER", amount=275_000,
            channel="IB", new_device=False, new_receiver=False, cnt_1h=2,
        ),
    },
    {
        "label": "신규 기기에서 출금",
        "icon":  ":material/laptop_windows:",
        "desc":  "한*석 → 이*수 / 8,000,000원 (개인→개인, 신규)",
        # 수취인을 개인 계좌(C)로 설정 → PaySim 사기 패턴과 일치
        "params": dict(
            sender="C1000000008", receiver="C1000000002",
            tx_type="CASH_OUT", amount=8_000_000,
            channel="MB", new_device=True, new_receiver=True, cnt_1h=5,
        ),
    },
    {
        "label": "고위험 계좌 간 이체",
        "icon":  ":material/share:",
        "desc":  "임*우 → 오*철 / 14,000,000원 (잔액의 93%)",
        # 수취인을 개인 계좌(C)로 설정 → 잔액 거의 전액 개인 이체 = 핵심 사기 패턴
        "params": dict(
            sender="C1000000010", receiver="C1000000011",
            tx_type="TRANSFER", amount=14_000_000,
            channel="IB", new_device=True, new_receiver=True, cnt_1h=8,
        ),
    },
    {
        "label": "잔액 초과 이체",
        "icon":  ":material/credit_card:",
        "desc":  "박*진 → 김*현 / 2,000,000원 (잔액 870,000원)",
        # 잔액 초과 출금은 규칙으로 차단
        "params": dict(
            sender="C1000000003", receiver="C1000000001",
            tx_type="TRANSFER", amount=2_000_000,
            channel="AT", new_device=False, new_receiver=False, cnt_1h=1,
        ),
    },
]

# ── 표시용 매핑 (화면 표시만 바꾼다 · API 요청값·DB 저장값·모델 입력값은 원본 코드 그대로) ──
GRADE_KO    = {"NORMAL": "정상", "CAUTION": "주의", "HIGH": "고위험"}
ACCOUNT_TYPE_KO = {"C": "개인", "M": "가맹점"}
TX_TYPE_KO = {
    "TRANSFER": "계좌이체",
    "CASH_OUT": "현금 출금",
    "PAYMENT":  "결제",
    "CASH_IN":  "현금 입금",
    "DEBIT":    "직불 거래",
}
CHANNEL_KO = {"MB": "모바일뱅킹", "IB": "인터넷뱅킹", "AT": "ATM", "TL": "영업점 창구"}
LEVEL_KO = {"SAFE": "안전", "LOW": "낮음", "MEDIUM": "보통", "HIGH": "높음", "CRITICAL": "매우 높음"}

RISK_COLOR = {
    "SAFE":     "#069985",
    "LOW":      "#4586db",
    "MEDIUM":   "#ce881b",
    "HIGH":     "#e04962",
    "CRITICAL": "#b72246",
}
# 배지·표에 쓰는 짧은 조치명 / 결과 카드 제목
ACTION_KO = {
    "APPROVE":         "승인",
    "ADDITIONAL_AUTH": "추가 인증",
    "HOLD":            "추가 인증",
    "BLOCK":           "차단",
    "FREEZE":          "동결",
}
ACTION_TITLE = {
    "APPROVE":         "승인 권고",
    "ADDITIONAL_AUTH": "추가 인증 권고",
    "HOLD":            "추가 인증 권고",
    "BLOCK":           "거래 차단 권고",
    "FREEZE":          "계좌 동결 권고",
}
ACTION_COLOR = {
    "APPROVE":         RISK_COLOR["SAFE"],
    "ADDITIONAL_AUTH": RISK_COLOR["MEDIUM"],
    "HOLD":            RISK_COLOR["MEDIUM"],
    "BLOCK":           RISK_COLOR["HIGH"],
    "FREEZE":          RISK_COLOR["CRITICAL"],
}

AMOUNT_MIN, AMOUNT_MAX, AMOUNT_STEP = 1_000, 100_000_000, 10_000

# 시간 표시 — 측정 구간이 다르다(포트폴리오의 컨테이너 내부 벤치마크와도 다른 조건)
ENGINE_MS_HELP = "서버 응답의 processing_time_ms: 피처 계산·모델(폴백 시 규칙) 추론·SHAP·등급 판단 구간. 계좌 조회·DB 기록·HTTP 제외"
ROUND_TRIP_HELP = "대시보드에서 요청을 보내 응답을 받기까지 걸린 시간. 네트워크와 서버의 DB 기록 포함"
