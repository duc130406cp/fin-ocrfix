# Page triage: digital / scan / broken_font, and statement section B01/B02/B03/B09

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

SECTION_RULES = (
    ("B01", re.compile(r"\bB\s?0?1[a-z]?\s?[-/]\s?(DN|HN|TCTD|CTCK)|BẢNG\s+CÂN\s+ĐỐI\s+KẾ\s+TOÁN|"
                       r"BALANCE\s+SHEET|STATEMENT\s+OF\s+FINANCIAL\s+POSITION", re.I)),
    ("B02", re.compile(r"\bB\s?0?2[a-z]?\s?[-/]\s?(DN|HN|TCTD|CTCK)|BÁO\s+CÁO\s+KẾT\s+QUẢ\s+"
                       r"(HOẠT\s+ĐỘNG\s+)?KINH\s+DOANH|INCOME\s+STATEMENT|STATEMENT\s+OF\s+"
                       r"(COMPREHENSIVE\s+)?INCOME|PROFIT\s+OR\s+LOSS", re.I)),
    ("B03", re.compile(r"\bB\s?0?3[a-z]?\s?[-/]\s?(DN|HN|TCTD|CTCK)|LƯU\s+CHUYỂN\s+TIỀN\s+TỆ|"
                       r"CASH\s+FLOWS?", re.I)),
    ("B09", re.compile(r"\bB\s?0?9[a-z]?\s?[-/]\s?(DN|HN|TCTD|CTCK)|THUYẾT\s+MINH\s+(CÁC\s+)?BÁO\s+CÁO|"
                       r"NOTES\s+TO\s+THE", re.I)),
)

# Typical mojibake from TCVN3/VNI fonts rendered as Latin-1, and private-use glyphs.
LEGACY_MARKS = re.compile("[¸µ¶·¹¼½¾ÆÇÐ×Þßæçðñ÷øþÿ\ue000-\uf8ff]")


CODE_LINE = re.compile(r"^\s*\d{2,3}[a-z]?\s*$", re.M)
CONTENTS = re.compile(r"\bM[ỤU]C\s+L[ỤU]C\b|\bTABLE\s+OF\s+CONTENTS\b|^\s*CONTENTS\s*$", re.I | re.M)


def detect_section(text: str) -> str:
    # Earliest statement title on the page; B01-B03 also need at least five code lines
    text = unicodedata.normalize("NFC", text)
    if is_contents(text):
        return "other"
    has_codes = len(CODE_LINE.findall(text)) >= 5
    found = []
    for section, pattern in SECTION_RULES:
        match = pattern.search(text)
        if match and (section == "B09" or has_codes):
            found.append((match.start(), section))
    return min(found)[1] if found else "other"


def is_contents(text: str) -> bool:
    return bool(CONTENTS.search(unicodedata.normalize("NFC", text)[:600]))


FORM_CODE = re.compile(r"[a-z]\s?\d{2}[a-z0-9/.–—-]*|[-–—:]")
HEADING = re.compile(r"(?:[ivxlc]+|\d{1,2}|[a-z])[.)]")
NOTE_WORDS = {"thuyết", "minh", "bổ", "sung", "khoản", "mục", "trong", "trên", "cho", "notes", "to", "in", "on"}
TITLE_LEAD = {"báo", "cáo", "bảng", "mẫu", "số", "form", "consolidated", "separate", "interim", "condensed",
              "audited", "unaudited", "standalone", "combined", "the", "statement", "statements", "of"}


def page_title(text: str) -> str:
    # Section of the first title line in the page header
    lines = [re.sub(r"\([^)]*\)", "", line).strip()
             for line in unicodedata.normalize("NFC", text)[:400].splitlines()]
    for index, line in enumerate(lines):
        for candidate in (line, f"{line} {lines[index + 1]}" if index + 1 < len(lines) else line):
            letters = [c for c in candidate if c.isalpha()]
            for section, pattern in SECTION_RULES:
                match = pattern.search(candidate)
                if not match:
                    continue
                words = [word.strip(":,;") for word in candidate[:match.start()].lower().split()]
                lead = [word for word in words if word and word not in TITLE_LEAD and not FORM_CODE.fullmatch(word)]
                if not lead and len(candidate) <= 80:
                    return section
                capitals = sum(c.isupper() for c in letters) >= 0.8 * len(letters)
                if capitals and not (words and HEADING.fullmatch(words[0])) and not NOTE_WORDS & set(words):
                    return section
    return "other"


def text_kind(text: str) -> str | None:
    # 'broken_font' if the text layer is unreadable, else None
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return None
    bad = len(LEGACY_MARKS.findall(text)) + text.count("�")
    if bad / len(letters) > 0.03:
        return "broken_font"
    cid = len(re.findall(r"\(cid:\d+\)", text))
    if cid > 5:
        return "broken_font"
    return None


def text_rotation(page) -> int | None:
    # Clockwise turn (0, 90, 180, 270) that makes the text layer read left to right; None without a clear direction
    import pymupdf

    matrix = page.rotation_matrix
    turns: Counter[int] = Counter()
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            dx, dy = line["dir"]
            angle = math.degrees(math.atan2(dx * matrix.b + dy * matrix.d, dx * matrix.a + dy * matrix.c))
            turns[-round(angle / 90) * 90 % 360] += sum(c.isalnum() for s in line["spans"] for c in s["text"])
    if not turns.total():
        return None
    turn, count = turns.most_common(1)[0]
    return turn if count > 0.6 * turns.total() else None


def classify_pdf_page(page) -> tuple[str, str]:
    # Return (kind, section) for a PyMuPDF page
    text = unicodedata.normalize("NFC", page.get_text())
    area = abs(page.rect) or 1.0
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    letters = sum(c.isalpha() for c in text)
    if letters < 40 or covered / area > 0.8:
        return "scan", "other"
    kind = text_kind(text) or "digital"
    return kind, detect_section(text) if kind == "digital" else "other"
