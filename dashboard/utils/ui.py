"""화면 공통 조각 — 카드 제목, 빈 상태, 아이콘, 서버 사유 파싱."""
from html import escape
from urllib.parse import quote

# 선형 아이콘(24px viewBox) — 외부 아이콘 폰트·라이브러리 없이 쓴다.
# st.html 은 <svg> 를 걸러내므로 SVG 를 CSS mask(data URI)로 칠하고, HTML 에는 <i class="ic ic-이름"> 만 넣는다.
_PATHS = {
    "shield_check": '<path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
    "shield_alert": '<path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6z"/><path d="M12 8v5"/><path d="M12 16h.01"/>',
    "alert": '<path d="M12 4L2.5 20h19z"/><path d="M12 10v4"/><path d="M12 17h.01"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
    "inbox": '<path d="M4 13l2-8h12l2 8"/><path d="M4 13v6h16v-6h-5l-1 2h-4l-1-2z"/>',
}


def _svg(paths: str) -> str:
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')


ICON_CSS = ".ic{display:inline-block;flex:none;background:currentColor;-webkit-mask:var(--m) center/contain no-repeat;mask:var(--m) center/contain no-repeat}" + "".join(
    f'.ic-{name}{{--m:url("data:image/svg+xml,{quote(_svg(paths))}")}}' for name, paths in _PATHS.items())


def icon(name: str, size: int = 22) -> str:
    return f'<i class="ic ic-{name}" style="width:{size}px;height:{size}px"></i>'


def card_title(title: str, count: int | None = None) -> str:
    badge = f'<span class="count">{count:,}건</span>' if count is not None else ""
    return f'<div class="card-title">{escape(title)}{badge}</div>'


def empty_state(title: str, body: str = "", tone: str = "") -> str:
    return (f'<div class="empty {tone}">{icon("alert" if tone == "error" else "inbox", 26)}'
            f'<b>{escape(title)}</b>{escape(body)}</div>')


def is_rule_based(reason: str) -> bool:
    """서버 사유의 첫 항목이 '[Rule-Based …]'이면 규칙 기반 폴백으로 심사한 결과다."""
    return reason.startswith("[Rule-Based")


def score_label(reason: str) -> str:
    return "규칙 점수" if is_rule_based(reason) else "모델 점수"


def reason_items(reason: str) -> list[str]:
    """서버 사유에서 맨 앞 '[엔진] 리스크 점수: …' 요약만 떼고 나머지 항목을 그대로 돌려준다(문구는 바꾸지 않는다)."""
    items = [part for part in (reason or "").split(" | ") if part]
    if items and items[0].startswith("[") and "리스크 점수" in items[0]:
        items = items[1:]
    return items
