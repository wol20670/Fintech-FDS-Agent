"""대시보드 표시 규칙 단위 테스트(백엔드 골든·회귀 테스트와 별개).
실행: 저장소 루트에서 python -m pytest dashboard/tests -q  (streamlit 설치 필요)"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from utils.session import parse_amount  # noqa: E402
from utils.ui import reason_ko  # noqa: E402

FORMAT, COMMA, RANGE = "금액은 양의 정수로 입력해 주세요.", "쉼표는 천 단위로 구분해 주세요.", "금액은 1,000원부터 100,000,000원까지 입력할 수 있습니다."


@pytest.mark.parametrize("text, value", [
    ("1000", 1_000), ("1000000", 1_000_000), ("1,000", 1_000), ("1,000,000", 1_000_000),
    ("1,000,000원", 1_000_000), ("1,000,000 원", 1_000_000), ("  1,000,000원 ", 1_000_000), ("100,000,000", 100_000_000),
])
def test_amount_accepts(text, value):
    assert parse_amount(text) == (value, None)


@pytest.mark.parametrize("text, error", [
    ("", "거래 금액을 입력해 주세요."), ("   ", "거래 금액을 입력해 주세요."),
    ("1,5,00", COMMA), ("1,00,000", COMMA), ("1000,000", COMMA), ("1,,000", COMMA), (",1000", COMMA), ("1000,", COMMA),
    ("1 2 3 4", FORMAT), ("1 000", FORMAT), ("-50000", FORMAT), ("+50000", FORMAT), ("1000.5", FORMAT),
    ("1e6", FORMAT), ("1000원원", FORMAT), ("5만", FORMAT), ("abc", FORMAT), ("１０００", FORMAT),
    ("999", RANGE), ("100,000,001", RANGE), ("9" * 40, RANGE), ("0" * 5000, RANGE),
])
def test_amount_rejects(text, error):
    assert parse_amount(text) == (None, error)


@pytest.mark.parametrize("raw, ctx, shown", [
    ("고액 TRANSFER 거래 (₩2,000,000)", (), "고액 계좌이체 (₩2,000,000)"),
    ("고액 CASH_OUT 거래 (₩8,000,000)", (), "고액 현금 출금 (₩8,000,000)"),
    ("고액 PAYMENT 거래", (), "고액 결제"),
    ("고액 CASH_IN 거래", (), "고액 현금 입금"),
    ("고액 DEBIT 거래", (), "고액 직불 거래"),
    ("신규 디바이스에서 접속", (), "신규 기기 접속"),
    ("최초 거래하는 수취인", (), "최초 거래 수취인"),
    ("수취인이 개인 계좌 (가맹점 아님)", (), "개인 계좌 수취"),
    ("수취인이 가맹점 계좌", (), "가맹점 계좌 수취"),
    ("최근 1시간 내 8건 거래 (속도 제한 주의)", (), "최근 1시간 내 8건 거래 (거래 빈도 주의)"),
    # '전액'은 금액과 잔액이 실제로 같을 때만. 반올림해 100.0%로 보여도 다르면 '대부분'
    ("잔액 거의 전액 이체 (소진율 100.0%)", ("TRANSFER", 15_000_000, 15_000_000), "잔액 전액 이체 (소진율 100.0%)"),
    ("잔액 거의 전액 이체 (소진율 100.0%)", ("TRANSFER", 9_999_000, 10_000_000), "잔액 대부분 이체 (소진율 100.0%)"),
    ("잔액 거의 전액 이체 (소진율 96.2%)", ("CASH_OUT", 4_330_000, 4_500_000), "잔액 대부분 출금 (소진율 96.2%)"),
    ("잔액 거의 전액 이체 (소진율 100.0%)", ("PAYMENT", 320_000, 320_000), "잔액 전액 결제 (소진율 100.0%)"),
    ("잔액 거의 전액 이체 (소진율 100.0%)", (None, None, None), "잔액 대부분 사용 (소진율 100.0%)"),
    # 그대로 두는 문구
    ("잔액 대비 고액 거래 (소진율 85.9%)", (), "잔액 대비 고액 거래 (소진율 85.9%)"),
    ("잔액 초과 거래 (잔액 ₩870,000 < 거래액 ₩2,000,000) → 규칙 차단", (),
     "잔액 초과 거래 (잔액 ₩870,000 < 거래액 ₩2,000,000) → 규칙 차단"),
])
def test_reason_ko(raw, ctx, shown):
    assert reason_ko(raw, *ctx) == shown
