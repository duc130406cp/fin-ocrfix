"""So sánh với hệ sửa lỗi chỉ dùng luật trên file dán demo.

Hệ luật là đường cơ sở của nhóm (src/fin2/rule_postocr.py), dùng đúng cấu hình đã chọn trên tập val
(results/v3/rule_baseline/config.json) và từ điển dựng từ dữ liệu train v2 (tải từ Hugging Face lần đầu).

Chạy từ thư mục gốc repo:
    .venv\\Scripts\\python.exe demo_cases\\so_sanh_voi_luat.py demo_cases\\06_dan_ocr_that_vi.txt demo_cases\\06_dap_an_ocr_that_vi.txt vi
    .venv\\Scripts\\python.exe demo_cases\\so_sanh_voi_luat.py demo_cases\\07_dan_ocr_that_en.txt demo_cases\\07_dap_an_ocr_that_en.txt en
"""

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2.rule_postocr import Lexicon, RuleConfig, correct_lines  # noqa: E402


def main(src_path: str, ref_path: str, lang: str) -> None:
    config = json.loads((ROOT / "results/v3/rule_baseline/config.json").read_text(encoding="utf-8"))[lang]
    cfg = RuleConfig(**config)
    train = hf_hub_download("duc130406cp/fin-ocrfix-data", f"data/v2/train_ocr_mix_{lang}.jsonl", repo_type="dataset")
    lexicon = Lexicon.from_jsonl(Path(train), lang, cfg.max_ngram)
    sources = Path(src_path).read_text(encoding="utf-8").strip().splitlines()
    targets = Path(ref_path).read_text(encoding="utf-8").strip().splitlines()
    correct = 0
    for i, (source, pred, target) in enumerate(zip(sources, correct_lines(sources, lexicon, cfg), targets), 1):
        mark = "ĐÚNG" if pred == target else ("GIỮ NGUYÊN" if pred == source else "SAI")
        correct += pred == target
        print(f"{i:2} [{mark}] {pred}" + ("" if pred == target else f"\n       đáp án: {target}"))
    print(f"\nChỉ dùng luật: {correct}/{len(sources)} dòng đúng hoàn toàn")


if __name__ == "__main__":
    main(*sys.argv[1:4])
