# FinOCRFix

FinOCRFix là dự án hậu xử lý lỗi OCR cho báo cáo tài chính tiếng Việt và tiếng Anh bằng **Transformer**. Dự án so sánh mô hình seq2seq (**ByT5**) với LLM cỡ nhỏ (**Qwen3.5-0.8B**), tập trung vào lỗi dấu và việc bảo toàn số liệu, thuật ngữ tài chính; kèm thử nghiệm Dynamic Short Convolutions, kiểm tra ngữ pháp và cấu trúc câu, và một ứng dụng web để rà soát từng chỉnh sửa.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)

**Môn học:** Xử lý ngôn ngữ tự nhiên (INT3406#)  
**Giảng viên:** TS. Trần Hồng Việt  
**Trợ giảng:** HVCH. Nguyễn Tiến Khôi

**Nhóm 09**

| MSSV | Họ và tên |
|---|---|
| 24022295 | Nguyễn Việt Đức |
| 24022289 | Đồng Minh Đức |
| 24022259 | Trần Quốc Anh |
| 24022373 | Nguyễn Công Kiên |
| 24022493 | Nguyễn Văn Vũ |

## Tính năng chính

- **OCR ảnh và PDF**: chọn bộ OCR (RapidOCR + VietOCR, RapidOCR hoặc Tesseract), giữ vị trí từng dòng trên trang gốc.
- **Sửa lỗi OCR**: sửa dấu, ký tự, tách và gộp từ bằng ByT5-base do nhóm fine-tune; so sánh được với các mô hình khác.
- **Bảo vệ số liệu**: không để mô hình tự ý đổi con số; số, đơn vị và viết tắt luôn chờ người duyệt.
- **Rà soát ngữ pháp và cấu trúc câu**: gợi ý chỉnh sửa, không tự áp dụng.
- **Duyệt và xuất**: chấp nhận hoặc từ chối từng chỉnh sửa rồi xuất văn bản cuối.

## Kết quả chính

CER là tỷ lệ ký tự sai (%), càng thấp càng tốt. Tập kiểm tra gồm báo cáo của các công ty không có trong dữ liệu huấn luyện, chấm đúng một lần theo [giao thức đánh giá](docs/eval_protocol_v2.md); "nặng" và "nhẹ" là mức nhiễu ảnh, "scan" là trang scan thật.

**Mô hình do nhóm fine-tune** (có lớp bảo vệ số liệu):

| Hệ thống | VI nặng | VI nhẹ | EN nặng | EN nhẹ | Scan VI | Scan EN |
|---|---|---|---|---|---|---|
| OCR gốc | 11,92 | 1,71 | 8,97 | 0,22 | 2,59 | 2,12 |
| **ByT5-base** | **5,88** | **0,32** | **4,53** | **0,15** | **1,39** | 1,70 |
| Qwen3.5-0.8B | 10,94 | 1,31 | 8,44 | 0,21 | 1,67 | 1,93 |
| ByT5-small | 6,84 | 0,45 | 5,55 | 0,15 | 1,62 | 1,75 |
| ByT5-small + tích chập tĩnh | 6,93 | 0,47 | 5,61 | 0,16 | 1,59 | **1,64** |
| ByT5-small + DSC | 6,84 | 0,46 | 5,55 | 0,16 | 1,56 | 1,74 |

**Mô hình có sẵn, chưa fine-tune** (chấm trên một phần tập kiểm tra nên dòng OCR gốc hơi khác):

| Mô hình | VI nặng | VI nhẹ | EN nặng | EN nhẹ |
|---|---|---|---|---|
| OCR gốc | 11,51 | 1,31 | 9,19 | 0,26 |
| Qwen3.5-2B | 14,97 | 3,01 | 8,59 | 2,48 |
| BARTpho sửa chính tả | 11,57 | 2,54 | – | – |
| CoEdIT-large | – | – | 10,71 | 3,84 |

**Kết luận:**

- **Seq2seq tốt hơn LLM cỡ nhỏ:** ByT5-base giảm khoảng một nửa lỗi OCR, Qwen3.5-0.8B chỉ giảm nhẹ (p < 0,001).
- **Lỗi dấu:** ByT5-base giảm tỷ lệ lỗi dấu tiếng Việt 9,2 điểm.
- **Số liệu và thuật ngữ:** ByT5-base không làm đổi giá trị số nào; độ phủ thuật ngữ tài chính tăng 31 điểm.
- **DSC:** không cải thiện rõ rệt so với bản gốc (p = 0,35).
- **Ngữ pháp:** ByT5-base fine-tune tốt nhất cho tiếng Anh (F0.5 0,59); Qwen3.5-2B tốt nhất cho tiếng Việt (0,50).
- **Mô hình có sẵn** gần như không sửa được lỗi OCR, nên cần fine-tune.

Khoảng tin cậy, kiểm định và số đo bộ OCR nằm trong [results/v2/](results/v2/).

## Cấu trúc dự án

```text
fin-ocrfix/
├── src/                      # Dữ liệu, huấn luyện, suy luận, đánh giá
├── demo/
│   ├── api/app.py            # Backend FastAPI
│   ├── web/                  # Frontend Next.js
│   ├── start.ps1             # Chạy cả hai trên Windows
│   └── start.sh              # Chạy cả hai trên Linux
├── data/                     # Tập đánh giá, thuật ngữ, danh sách nguồn
├── results/v2/               # Chỉ số, phân tích, biểu đồ (figures/)
├── docs/                     # Giao thức đánh giá và nhật ký sửa đổi
├── notebooks/demo.ipynb      # Notebook trình diễn
├── tests/                    # Kiểm thử
├── tools/download_data.py    # Tải dữ liệu từ Hugging Face
├── requirements.txt
└── README.md
```

Mô hình và dữ liệu trên Hugging Face: [ByT5-base](https://huggingface.co/duc130406cp/fin-ocrfix-byt5-base), [ByT5-base lỗi OCR thật](https://huggingface.co/duc130406cp/fin-ocrfix-byt5-base-ocr), [Qwen3.5-0.8B](https://huggingface.co/duc130406cp/fin-ocrfix-qwen3.5-0.8b), [dữ liệu và dự đoán](https://huggingface.co/datasets/duc130406cp/fin-ocrfix-data).

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Python 3.11**
- **GPU NVIDIA** có driver CUDA (chạy được trên CPU nhưng chậm)
- **Node.js 20.9+** và **npm**
- **Tesseract** kèm gói ngôn ngữ `vie` và `eng` ([hướng dẫn cài](https://tesseract-ocr.github.io/tessdoc/Installation.html))

### 2. Cài đặt môi trường Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```
Trên Linux dùng `source .venv/bin/activate`. Nếu PowerShell chặn kích hoạt môi trường ảo, chạy trước: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 3. Tải dữ liệu và mô hình OCR

```powershell
python tools/download_data.py
python -X utf8 src/ocr_engines.py --download
```
*Thêm `--train`, `--predictions` hoặc `--scan` để tải dữ liệu huấn luyện, dự đoán đã lưu hoặc ảnh scan. Mô hình sửa lỗi tự tải ở lần chạy đầu.*

## Chạy ứng dụng

Chạy cả backend và frontend bằng một lệnh: `.\demo\start.ps1` (Windows) hoặc `./demo/start.sh` (Linux). Hoặc chạy từng phần:

### Bước 1: Chạy backend

```powershell
python -X utf8 demo/api/app.py
```
- Kiểm tra trạng thái: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
- Tài liệu API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Bước 2: Chạy frontend
Mở terminal thứ hai:

```powershell
cd demo/web
npm install
npm run dev
```
*(Nếu PowerShell báo lỗi `npm.ps1 cannot be loaded`, dùng `npm.cmd install` và `npm.cmd run dev`)*

Truy cập ứng dụng tại: **[http://localhost:3000](http://localhost:3000)**

## Sử dụng

1. **Tài liệu gốc**: tải ảnh hoặc PDF, chọn ngôn ngữ và **Bộ OCR**, bấm **Khoanh vùng** nếu chỉ cần một phần, rồi bấm **Chạy OCR**. Ảnh nét, độ phân giải cao cho kết quả tốt hơn.
2. **Sửa lỗi**: chọn dòng và mô hình (mặc định **ByT5-base**), rồi bấm **Chạy so sánh**.
3. **Duyệt chỉnh sửa**: **Chấp nhận** hoặc **Từ chối** từng chỉnh sửa; số, đơn vị, viết tắt và ngữ pháp luôn cần duyệt tay.
4. **Xuất văn bản**: bấm **Xuất văn bản cuối** để tải tệp `.txt`.

Có thể dùng thử bằng [notebooks/demo.ipynb](notebooks/demo.ipynb) mà không cần giao diện.

## FinOCRFix 2.0 (v3): Số hoá và kiểm tra BCTC

Trang mặc định là **Workbench**: tải PDF/ảnh một lần, chọn trang, bấm **Phân tích BCTC**. Luồng xử lý:

1. **OCR**: PP-OCRv5 tìm dòng và đọc số, VietOCR đọc lại chữ tiếng Việt; số của PP-OCRv5 chỉ thay số của VietOCR khi hai bộ khớp vị trí.
2. **Sửa lỗi chọn lọc**: ByT5-base fine-tune thêm trên lỗi OCR thật chỉ sửa dòng văn bản và ô chữ có độ tin cậy OCR thấp; ô số liệu không đi qua mô hình, lớp bảo vệ chặn phần lớn thay đổi số trong văn bản.
3. **Kiểm tra kế toán**: bảng B01/B02/B03 được kiểm tra cộng dọc, cân đối và đối chiếu chéo theo VAS (Thông tư 200); ô lệch tô đỏ, đề xuất sửa chỉ hiện khi có nghiệm duy nhất. Bấm đúp một số để sửa, phương trình được tính lại ngay.
4. **Xuất**: Excel giữ công thức `=SUM` và Audit Report HTML liệt kê từng phương trình lệch.

Chế độ cũ nằm ở **Lab Mode** (`/?mode=lab`).

### Kết quả

| Thử nghiệm | Kết quả |
|---|---|
| Kiểm tra B01-B03 trên 38 BCTC heldout và test: 2.280 ca chèn lỗi, 380 ca sạch | phát hiện lỗi recall 99,2%, precision 1,0, không báo nhầm ca sạch; đề xuất đúng nghiệm duy nhất 56,9%, lên 89,4% khi biết ô có độ tin cậy thấp (độ tin cậy giả lập, là cận trên) |
| Bảng thuyết minh B09, 106 ca (test) | luật tìm tổng: recall 68,8%, sửa đúng 23,6%, sửa sai 12,5%; gpt-4.1-mini đơn thuần: sửa đúng 5,6%, sửa sai 86% |
| OCR trên 180 dòng scan độc lập | PP-OCRv5 + VietOCR có lỗi dấu thấp nhất (2,4%); khác biệt CER giữa các bộ không có ý nghĩa thống kê |
| Fine-tune ByT5-base trên 7.850 cặp lỗi OCR thật (11 phút trên RTX PRO 6000), có lớp bảo vệ, 80 dòng scan dùng để phát triển | CER sau OCR 4,83%; mô hình gốc 4,62%, mô hình fine-tune 4,40%; dòng bị sửa sai giảm từ 12,5% xuống 3,8%; còn 1 dòng bị đổi số ở cả hai |
| 8 BCTC scan thật (409 trang, split train) | 529 phương trình đạt, 42 sai, 3 mơ hồ; mỗi file Excel giữ 44-59 công thức `=SUM`; 7-12 giây mỗi trang trên GPU T4, ByT5 sửa 247 dòng văn bản |

Biểu đồ đánh đổi chất lượng và chi phí: [results/v3/figures/pareto.png](results/v3/figures/pareto.png).

### Cài đặt thêm

PaddleOCR chạy trong venv riêng:

```powershell
py -3.12 -m venv .venv-paddle
.venv-paddle\Scripts\python.exe -m pip install -r requirements-paddle.txt -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ --extra-index-url https://pypi.org/simple
.venv-paddle\Scripts\python.exe src/fin2/paddle_worker.py --port 8010
```

Chế độ **Hybrid AI** đọc `.env` (không commit): `OPENAI_API_KEY`, `FIN_LLM_MODEL` (mặc định `gpt-4.1-mini`), `FIN_LLM_BASE_URL`. Phản hồi được cache theo SHA-256 trong `results/v3/cache/llm`; `FIN_LLM_OFFLINE=1` chỉ dùng cache.

### Tái lập

```powershell
python tools/download_data.py --v3
python -X utf8 src/fin2/fintable.py evaluate
python -X utf8 src/fin2/fintable_notes.py evaluate --offline --split test --systems rule_only,rule_total_heuristic,rule_sum_search,cascade_numeric,api_only --results_dir results/v3/local/rescore
python -X utf8 src/fin2/fintable_notes.py pareto --results_dir results/v3/local/rescore
python -X utf8 src/fin2/real_trial.py --exports results/v3/local/real_trial
```
*Chấm lại kiểm tra B01-B03, chấm lại bảng thuyết minh từ cache API (không cần khóa API), vẽ lại Pareto và chạy thử trên BCTC thật (tự tải PDF, kiểm tra SHA-256). Kết quả chấm lại nằm trong `results/v3/local/`.*

## Tái lập kết quả

```powershell
python -X utf8 -m pytest -q
python tools/download_data.py --predictions
python -X utf8 src/recompute_v2.py --match s2s-b- llm-0.8-
python -X utf8 src/analyze_v2.py --metrics_dir results/v2/metrics/selected --out results/v2/recheck/analysis
python -X utf8 src/report_figures.py --analysis results/v2/recheck/analysis --out results/v2/recheck/figures
```
*Chạy kiểm thử, chấm lại ByT5-base và Qwen3.5-0.8B từ dự đoán đã lưu rồi so với chỉ số trong repo, dựng lại bảng phân tích và biểu đồ.*

Huấn luyện lại ByT5-base (cần `python tools/download_data.py --train`):

```powershell
python -X utf8 src/train_seq2seq.py --model google/byt5-base --revision 92d8c008d55cf7c254915bac165171dfe6c20c44 --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/s2s-b-s3 --system S2S-B --seed 3 --lr 4e-4 --budget_examples 240000 --batch_size 32 --grad_accum 2 --precision bf16
```
*Với GPU nhỏ dùng `--batch_size 4 --grad_accum 16 --gradient_checkpointing`; GPU không hỗ trợ bf16 thì dùng `--precision fp32`.*

## Khắc phục lỗi

- **Giao diện báo chưa chạy được OCR**
  Cài Tesseract cùng gói `vie` và `eng`, hoặc chọn bộ OCR RapidOCR.
- **Thiếu trọng số mô hình**
  Lần chạy đầu cần mạng; chạy lại `python -X utf8 src/ocr_engines.py --download` nếu thiếu VietOCR.
- **Kiểm thử báo thiếu tệp dữ liệu**
  Chạy `python tools/download_data.py` trước khi chạy `pytest`.
- **Frontend không gọi được API**
  Kiểm tra backend có lỗi không và cổng `8000` có bị chiếm không.
- **CUDA out of memory**
  Chọn ít mô hình hơn và đặt `DEMO_MAX_LOADED_MODELS=1` trước khi chạy backend.

## Tài liệu tham khảo

1. Pham, Tran, Nguyen (2013). [Vietnamese Text Accent Restoration With Statistical Machine Translation](https://aclanthology.org/Y13-1044.pdf).
2. Do và cộng sự (2025). [Reference-Based Post-OCR Processing with LLM for Precise Diacritic Text in Historical Document Recognition](https://arxiv.org/abs/2410.13305). arXiv:2410.13305.
3. Kanerva và cộng sự (2025). [OCR Error Post-Correction with LLMs in Historical Documents: No Free Lunches](https://arxiv.org/abs/2502.01205). arXiv:2502.01205.
4. Sieberling và cộng sự (2026). [arXiv:2606.03825](https://arxiv.org/abs/2606.03825), Dynamic Short Convolutions (DSC).
