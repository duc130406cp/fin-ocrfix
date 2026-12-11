# fin-ocrfix

Hậu xử lý lỗi OCR cho báo cáo tài chính tiếng Việt và tiếng Anh bằng Transformer.

## Cài đặt

```bash
pip install -r requirements.txt
pytest -q
```

Pipeline tạo dữ liệu sử dụng Tesseract OCR `5.3.4` kèm gói ngôn ngữ `vie` và `eng` (`tesseract-ocr`, `tesseract-ocr-vie`).

## Demo

Giao diện web so sánh bản sửa của các mô hình, tô màu chỗ khác nhau và khoanh đỏ con số bị đổi sai.

```powershell
.\demo\start.ps1        # Windows
```

```bash
./demo/start.sh         # macOS / Linux
```

Cần Python (đã `pip install -r requirements.txt`) và Node.js 20 trở lên. Chi tiết, cấu hình và xử lý sự cố: [demo/README.md](demo/README.md).

## Bộ dữ liệu R1 ngày 3–7

Nguồn gồm **20 PDF số năm 2024 của 10 doanh nghiệp**, mỗi doanh nghiệp có cả VI
và EN: DHG, FPT, GMD, HPG, IMP, PNJ, REE, SAB, SSI, VCB. Nguồn và SHA-256 được
ghi trong `data/sources.csv`; PDF gốc và ảnh dòng không đưa vào Git.

| File | Dòng gốc | Bản ghi gồm light + heavy |
|---|---:|---:|
| `data/vi_dev.jsonl` | 50 | 100 |
| `data/vi_test.jsonl` | 1.000 | 2.000 |
| `data/en_dev.jsonl` | 50 | 100 |
| `data/en_test.jsonl` | 500 | 1.000 |

Seed 42; test VI có 800 dòng văn bản và 200 dòng chứa số. Dev mỗi ngôn ngữ có
40 dòng văn bản và 10 dòng chứa số. Mỗi dòng gốc sinh hai mức nhiễu và luôn ở
cùng split. Các target dev mẫu đã dùng làm few-shot được giữ trong dev mới.

Tái tạo trong môi trường hiện tại:

```bash
source /home/armordkay/venvs/ai/bin/activate
python -m pip install -r requirements-r1.txt
python src/download_sources.py --sources data/sources.csv --pdf_dir data/pdf
OMP_THREAD_LIMIT=1 python src/build_dataset.py --sources data/sources.csv \
  --pdf_dir data/pdf --out /tmp/fin-ocrfix-rebuild --seed 42 --stratified \
  --protected_dev_dir data/samples/week1_day1_2 --workers 4
```

Chọn thư mục `--out` mới khi chạy lại. Không dùng `--overwrite` cho bộ test đã
chốt. Các file `dataset.meta.json`, `line_manifest.jsonl` và `dataset.lock.json`
lưu thông số, bbox/ảnh và checksum để đối chiếu.

Bộ mẫu 50 cặp trước đây đã được lưu tại `data/samples/week1_day1_2/`.
**Các kết quả trong `results/dev/` hiện tương ứng bộ mẫu cũ**, cần chấm lại với
`--gold data/samples/week1_day1_2/{vi,en}_dev.jsonl`, hoặc chạy lại mô hình trên
dev mới. Bốn file dữ liệu mới chưa qua quy trình 100 dòng, hai người gắn nhãn
độc lập ở B2; `error_types` vẫn để trống. Chi tiết ở `docs/r1_dataset_notes.md`.

## Cấu trúc thư mục

```text
fin-ocrfix/
├── data/
│   ├── sources.csv              # Nguồn 20 PDF (10 doanh nghiệp) và checksum SHA-256
│   ├── terms.csv                # Danh sách thuật ngữ tài chính VI/EN
│   ├── dataset.meta.json        # Metadata và cấu hình tạo dữ liệu
│   ├── dataset.lock.json        # Khoá checksum bộ dữ liệu ngày 3–7
│   ├── dataset_stats.json       # Thống kê mô tả dữ liệu (CER/WER/số liệu/thuật ngữ)
│   ├── validation.json          # Kết quả đối chiếu tái lập byte-level
│   ├── integration.json         # Kết quả smoke test tích hợp trên tập dev
│   ├── line_manifest.jsonl      # Truy vết bbox và ảnh dòng
│   ├── vi_dev.jsonl
│   ├── vi_test.jsonl
│   ├── en_dev.jsonl
│   ├── en_test.jsonl
│   ├── qa/                      # Gói QA & gắn nhãn chéo 100 dòng (B2/B4) cho R1–R5
│   └── samples/week1_day1_2/    # Lưu trữ bộ mẫu 50 cặp tuần 1 ngày 1–2
├── docs/
│   ├── r1_dataset_notes.md      # Ghi chú pipeline dữ liệu R1
│   ├── r1_data_stats.md         # Bảng thống kê mô tả dữ liệu cho data.tex
│   ├── r1_report_draft.md       # Bản nháp báo cáo phần R1 (data.tex)
│   ├── r2_bartpho_notes.md      # Ghi chú 2 checkpoint BARTpho (R2)
│   ├── r3_coedit_notes.md       # Ghi chú CoEdIT, baseline và phân tích R3
│   ├── r3_report_draft.md       # Bản nháp báo cáo phần R3
│   └── r4_qwen_notes.md         # Ghi chú Qwen3.5 và prompt R4
├── notebooks/
│   ├── r2_run_all.ipynb
│   ├── r3_coedit_smoke_test.ipynb
│   ├── r3_run_all.ipynb
│   ├── r4_qwen35_smoke_test.ipynb
│   └── r4_run_all.ipynb
├── demo/                        # Demo so sánh mô hình (R2), xem demo/README.md
│   ├── api/app.py               # Máy chủ mô hình FastAPI
│   ├── web/                     # Giao diện Next.js + shadcn/ui
│   └── start.ps1, start.sh      # Chạy cả hai bằng một lệnh
├── prompts/
│   ├── vi_basic.txt
│   ├── vi_strict.txt
│   ├── en_basic.txt
│   └── en_strict.txt
├── results/
│   └── dev/                     # Kết quả chạy thử R2/R4 trên bộ mẫu dev cũ
├── src/
│   ├── download_sources.py      # Tải PDF nguồn & xác minh SHA-256 (R1)
│   ├── build_dataset.py         # Pipeline tạo dữ liệu OCR từ PDF số (R1)
│   ├── r1_qa_and_stats.py       # Thống kê mô tả dữ liệu & quy trình QA B2/B4 (R1)
│   ├── run_seq2seq_vi.py        # Inference BARTpho tiếng Việt (R2)
│   ├── run_seq2seq_en.py        # Inference CoEdIT & baseline không sửa (R3)
│   ├── run_llm.py               # Inference Qwen3.5 (R4)
│   ├── metrics.py               # Metric đánh giá (R5)
│   ├── evaluate.py              # Chấm predictions và xuất summary.csv (R5)
│   ├── analyze.py               # Vẽ biểu đồ RQ1–RQ4 & phân tích lỗi (R3)
│   └── demo.py                  # Lõi demo: chạy mô hình, nhãn từng dòng, cache model (R2)
├── tests/
│   ├── test_download_sources.py
│   ├── test_build_dataset.py
│   ├── test_r1_qa_and_stats.py
│   ├── test_run_seq2seq_vi.py
│   ├── test_run_seq2seq_en.py
│   ├── test_run_llm.py
│   ├── test_terms_csv.py
│   ├── test_metrics.py
│   ├── test_evaluate.py
│   ├── test_analyze.py
│   ├── test_demo.py
│   └── test_demo_api.py
├── requirements.txt
└── requirements-r1.txt          # Phiên bản kiểm chứng cho pipeline R1
```
