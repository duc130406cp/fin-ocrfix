"""Write demo/fixtures/bctc-mini.pdf (B01/B02, every VAS equation holds) and contract mocks in demo/fixtures/v3/."""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]

B01 = [
    ("A. TAI SAN NGAN HAN", "100", 3_150_000_000, 2_400_000_000),
    ("I. Tien va cac khoan tuong duong tien", "110", 1_820_000_000, 1_200_000_000),
    ("1. Tien", "111", 820_000_000, 700_000_000),
    ("2. Cac khoan tuong duong tien", "112", 1_000_000_000, 500_000_000),
    ("II. Dau tu tai chinh ngan han", "120", 330_000_000, 200_000_000),
    ("1. Chung khoan kinh doanh", "121", 400_000_000, 250_000_000),
    ("2. Du phong giam gia chung khoan kinh doanh", "122", -70_000_000, -50_000_000),
    ("III. Cac khoan phai thu ngan han", "130", 1_000_000_000, 1_000_000_000),
    ("B. TAI SAN DAI HAN", "200", 1_850_000_000, 1_600_000_000),
    ("I. Tai san co dinh", "220", 1_850_000_000, 1_600_000_000),
    ("TONG CONG TAI SAN", "270", 5_000_000_000, 4_000_000_000),
    ("C. NO PHAI TRA", "300", 2_000_000_000, 1_500_000_000),
    ("I. No ngan han", "310", 2_000_000_000, 1_500_000_000),
    ("D. VON CHU SO HUU", "400", 3_000_000_000, 2_500_000_000),
    ("I. Von chu so huu", "410", 3_000_000_000, 2_500_000_000),
    ("TONG CONG NGUON VON", "440", 5_000_000_000, 4_000_000_000),
]

B02 = [
    ("1. Doanh thu ban hang va cung cap dich vu", "01", 9_000_000_000, 8_000_000_000),
    ("2. Cac khoan giam tru doanh thu", "02", -100_000_000, -80_000_000),
    ("3. Doanh thu thuan", "10", 8_900_000_000, 7_920_000_000),
    ("4. Gia von hang ban", "11", -6_000_000_000, -5_500_000_000),
    ("5. Loi nhuan gop", "20", 2_900_000_000, 2_420_000_000),
    ("6. Doanh thu hoat dong tai chinh", "21", 100_000_000, 90_000_000),
    ("7. Chi phi tai chinh", "22", -200_000_000, -150_000_000),
    ("8. Chi phi ban hang", "25", -500_000_000, -400_000_000),
    ("9. Chi phi quan ly doanh nghiep", "26", -300_000_000, -260_000_000),
    ("10. Loi nhuan thuan tu hoat dong kinh doanh", "30", 2_000_000_000, 1_700_000_000),
    ("11. Thu nhap khac", "31", 50_000_000, 40_000_000),
    ("12. Chi phi khac", "32", -30_000_000, -20_000_000),
    ("13. Loi nhuan khac", "40", 20_000_000, 20_000_000),
    ("14. Tong loi nhuan ke toan truoc thue", "50", 2_020_000_000, 1_720_000_000),
    ("15. Chi phi thue TNDN hien hanh", "51", -404_000_000, -344_000_000),
    ("16. Loi nhuan sau thue TNDN", "60", 1_616_000_000, 1_376_000_000),
]


def amount(value: int) -> str:
    body = f"{abs(value):,}".replace(",", ".")
    return f"({body})" if value < 0 else body


def draw(page: pymupdf.Page, title: str, form: str, headers: tuple[str, str], rows: list) -> None:
    page.insert_text((40, 50), title, fontsize=13, fontname="hebo")
    page.insert_text((440, 50), form, fontsize=9)
    page.insert_text((40, 68), "Tai ngay 31 thang 12 nam 2024 - Don vi tinh: VND", fontsize=9)
    y = 100
    page.insert_text((40, y), "Chi tieu", fontsize=9, fontname="hebo")
    page.insert_text((300, y), "Ma so", fontsize=9, fontname="hebo")
    for right, text in ((470, headers[0]), (560, headers[1])):
        page.insert_text((right - pymupdf.get_text_length(text, "hebo", 9), y), text, fontsize=9, fontname="hebo")
    for label, code, current, prior in rows:
        y += 18
        page.insert_text((40, y), label, fontsize=9)
        page.insert_text((305, y), code, fontsize=9)
        for right, value in ((470, current), (560, prior)):
            text = amount(value)
            page.insert_text((right - pymupdf.get_text_length(text, "helv", 9), y), text, fontsize=9)


def write_mocks(pdf: Path) -> None:
    """Contract mocks (DocumentSession, PageParseResult, AuditResult) produced by the real API."""
    import json
    import sys
    import tempfile

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "demo/api"))
    from fastapi.testclient import TestClient

    import app as api
    from fin2.sessions import DocumentStore

    out = ROOT / "demo/fixtures/v3"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        api.store = DocumentStore(Path(tmp))
        client = TestClient(api.app)
        session = client.post("/api/document/upload", files={"file": (pdf.name, pdf.read_bytes())}).json()
        doc = session["document_id"]
        parses = [client.post(f"/api/document/{doc}/page/{p}/parse", json={}).json() for p in (1, 2)]
        cell = next(c for r in parses[0]["tables"][0]["rows"] if r["code"] == "110"
                    for c in r["cells"] if c["col_index"] == 3)
        audit = client.post(f"/api/document/{doc}/cells",
                            json={"edits": [{"cell_id": cell["cell_id"], "text": "1.320.000.000"}]}).json()
        parses[0] = client.post(f"/api/document/{doc}/page/1/parse", json={}).json()
    for parse in parses:
        parse["seconds"] = 0.0
    files = {"document_session.json": session, "page_parse_p1.json": parses[0], "page_parse_p2.json": parses[1],
             "audit_result.json": audit}
    for name, payload in files.items():
        (out / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(out / name)


def main() -> None:
    doc = pymupdf.open()
    draw(doc.new_page(), "BANG CAN DOI KE TOAN", "Mau so B01-DN", ("So cuoi nam", "So dau nam"), B01)
    draw(doc.new_page(), "BAO CAO KET QUA HOAT DONG KINH DOANH", "Mau so B02-DN", ("Nam nay", "Nam truoc"), B02)
    out = ROOT / "demo/fixtures/bctc-mini.pdf"
    doc.save(out, garbage=4, deflate=True, no_new_id=True)
    print(out, out.stat().st_size)
    write_mocks(out)


if __name__ == "__main__":
    main()
