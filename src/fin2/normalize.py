"""Financial Table Normalizer: numbers, units and VAS column roles."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

DASHES = "-‐‑‒–—−"
NUMBER_TOKEN = re.compile(r"^\(?[-‐‑‒–—−]?\d[\d.,\s]*\d?\)?$|^\(?[-‐‑‒–—−]?\d\)?$")
CODE_TOKEN = re.compile(r"^\d{2,3}[a-z]?$")
NOTE_TOKEN = re.compile(r"^(?:V|VI|VII|IV)?\.?\d{1,2}(?:\.\d{1,2})?[a-z]?$|^\d{1,2}\([a-z]\)$")

UNIT_PATTERNS = (
    (re.compile(r"ngh[iì]n\s+t[ỷy]\s+đồng", re.I), "VND", 10**12),
    (re.compile(r"t[ỷy]\s+đồng|VND\s*(?:'?bn|billion)|billion\s+VND", re.I), "VND", 10**9),
    (re.compile(r"tri[ệe]u\s+đồng|VND\s*(?:'?m\b|million)|million\s+VND", re.I), "VND", 10**6),
    (re.compile(r"ngh[iì]n\s+đồng|VND\s*(?:'?000|thousand)|thousand\s+VND", re.I), "VND", 10**3),
    (re.compile(r"\bUSD\b"), "USD", 1),
    (re.compile(r"\bVND\b|\bđồng\b|Việt Nam đồng", re.I), "VND", 1),
)

CURRENT_HEADERS = ("số cuối năm", "số cuối kỳ", "năm nay", "kỳ này", "cuối năm", "cuối kỳ",
                   "closing balance", "ending balance", "current year", "this year")
PRIOR_HEADERS = ("số đầu năm", "số đầu kỳ", "năm trước", "kỳ trước", "đầu năm", "đầu kỳ",
                 "opening balance", "beginning balance", "previous year", "prior year", "last year")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class ParsedNumber:
    value: int | None
    negative_by_parens: bool = False
    decimals: int = 0


def detect_separator(tokens: list[str]) -> str:
    """Return the thousands separator ('.' VI or ',' EN) by majority vote over numeric tokens."""
    votes: Counter[str] = Counter()
    for token in tokens:
        core = token.strip("()" + DASHES + " ")
        groups_dot = re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", core)
        groups_comma = re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", core)
        if groups_dot and not groups_comma:
            votes["."] += 1
        elif groups_comma and not groups_dot:
            votes[","] += 1
    return "," if votes[","] > votes["."] else "."


def parse_number(text: str, thousands: str = ".") -> ParsedNumber | None:
    """Parse a financial amount. Parentheses and leading dashes mean negative; '-' alone is zero."""
    raw = nfc(text).strip().replace(" ", " ")
    if not raw:
        return None
    if raw.strip(DASHES + " ") == "":
        return ParsedNumber(0)
    parens = raw.startswith("(") and raw.endswith(")")
    core = raw[1:-1].strip() if parens else raw
    negative = parens
    if core and core[0] in DASHES:
        negative, core = True, core[1:].strip()
    core = core.replace(" ", "")
    if not core or not re.fullmatch(r"[\d.,]+", core) or not core[0].isdigit():
        return None
    decimal_sep = "," if thousands == "." else "."
    integer, _, fraction = core.partition(decimal_sep)
    if thousands in fraction:
        return None
    groups = integer.split(thousands)
    if len(groups) > 1 and (not 1 <= len(groups[0]) <= 3 or any(len(g) != 3 for g in groups[1:])):
        return None
    digits = "".join(groups)
    if not digits.isdigit():
        return None
    value = int(digits)
    decimals = len(fraction) if fraction.isdigit() else 0
    if decimals:
        value = int(Decimal(f"{digits}.{fraction}").quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return ParsedNumber(-value if negative else value, parens, decimals)


def format_number(value: int, thousands: str = ".", parens: bool = True) -> str:
    body = f"{abs(value):,}".replace(",", thousands)
    if value < 0:
        return f"({body})" if parens else f"-{body}"
    return body


def detect_unit(text: str) -> tuple[str | None, int]:
    for pattern, currency, scale in UNIT_PATTERNS:
        if pattern.search(nfc(text)):
            return currency, scale
    return None, 1


def fold(text: str) -> str:
    """Lowercase without Vietnamese diacritics, for header matching."""
    text = unicodedata.normalize("NFD", nfc(text).lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def column_role(header: str) -> str | None:
    lowered = fold(header)
    if re.search(r"\bma\s*so\b|\bcode\b", lowered):
        return "code"
    if re.search(r"thuyet\s*minh|\bnotes?\b", lowered):
        return "note"
    if any(fold(key) in lowered for key in CURRENT_HEADERS):
        return "current"
    if any(fold(key) in lowered for key in PRIOR_HEADERS):
        return "prior"
    if re.search(r"chi\s*tieu|tai\s*san|nguon\s*von|items?|assets|resources", lowered):
        return "label"
    return None


def is_number_token(text: str) -> bool:
    return bool(NUMBER_TOKEN.match(nfc(text).strip()))


def is_code_token(text: str) -> bool:
    return bool(CODE_TOKEN.match(nfc(text).strip()))
