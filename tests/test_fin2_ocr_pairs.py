import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2.ocr_pairs import DPI_RANGE, align_rows, keep_pair, page_params  # noqa: E402


def word(text, x, y, w=40, h=20):
    return {"text": text, "x": x, "y": y, "width": w, "height": h, "conf": 90.0}


def test_align_rows_takes_pdf_words_inside_the_ocr_row():
    ocr_rows = [[word("Tong", 0, 0), word("cong", 50, 0)], [word("Tien", 0, 100)]]
    pdf = [(0, 2, 38, 18, "Tổng"), (52, 2, 88, 18, "cộng"), (0, 102, 38, 118, "Tiền"),
           (0, 50, 38, 66, "khác")]
    assert align_rows(ocr_rows, pdf) == [("Tong cong", "Tổng cộng"), ("Tien", "Tiền")]


def test_align_rows_skips_rows_spanning_two_pdf_lines():
    ocr_rows = [[word("a", 0, 0, h=40)]]
    pdf = [(0, 0, 10, 8, "dòng"), (0, 30, 10, 38, "khác")]
    assert align_rows(ocr_rows, pdf) == []


def test_keep_pair_rejects_inserted_words_and_keeps_mark_errors():
    assert keep_pair("năng Iai. Ngoài việc", "năng lai. Ngoài việc")
    assert keep_pair("trách nêu trên", "trách nêu trên.")
    assert not keep_pair("LAO ĐỘNG của Tổng", "LAO ĐỘNG ĐỘNG của Tổng")
    assert not keep_pair("1.234.567", "1.234.567")
    assert not keep_pair("hoàn toàn khác", "một câu khác hẳn")


def test_page_params_never_rotate_and_stay_in_range():
    for seed in range(20):
        params = page_params(random.Random(seed))
        assert params["rotation_degrees"] == 0.0
        assert DPI_RANGE[0] <= params["dpi"] <= DPI_RANGE[1]


def test_finetune_mix_splits_documents_and_balances_v2():
    from fin2 import finetune_data as fd

    pairs = [{"id": f"D{d}-p1-{i}", "doc_id": f"D{d}", "lang": "vi", "source": "a", "target": "b" if i % 2 else "a"}
             for d in range(40) for i in range(5)]
    v2 = {lang: [{"id": f"{lang}{i}", "split": "train", "doc_id": f"C{i % 5}_2024_BCTN_VI", "source": "x",
                  "target": "y"} for i in range(500)] for lang in ("vi", "en")}
    tickers = {f"D{d}": f"T{d}" for d in range(40)}
    mixed, val, stats = fd.build(pairs, v2, tickers, blocked={"ZZZ"}, v3_eval={"C0"})
    sampled = {r["id"][3:] for r in mixed if r["id"].startswith("v2_")}
    v2_doc = {r["id"]: r["doc_id"] for rows in v2.values() for r in rows}
    assert sampled and not any(v2_doc[i].startswith("C0_") for i in sampled)
    assert stats["v2_rows_excluded_by_company"]["C0"] == 200
    selection = set(stats["selection_documents"])
    assert selection and all(p["doc_id"] not in selection for p in pairs if f"v3_{p['id']}" in {r["id"] for r in mixed})
    assert {r["id"] for r in val}.isdisjoint(r["id"] for r in mixed)
    real = stats["train_real_pairs"]
    assert stats["mix_by_origin"] == {"v3": real, "v2": round(real * 0.7) + round(real * 0.3)}
    try:
        fd.build(pairs, v2, tickers, blocked={"T0"})
    except ValueError:
        pass
    else:
        raise AssertionError("pairs from an evaluation company must be refused")
