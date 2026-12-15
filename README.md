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

- **OCR ảnh và PDF**: đọc báo cáo bằng RapidOCR kết hợp VietOCR (tiếng Việt) hoặc RapidOCR (tiếng Anh), giữ tọa độ từng dòng để đối chiếu với trang gốc.
- **Sửa lỗi OCR**: sửa dấu, ký tự, tách và gộp từ bằng ByT5-base đã huấn luyện; có thể so sánh với Qwen3.5 và các mô hình công khai.
- **Bảo vệ số liệu**: lớp guard chặn mọi chỉnh sửa làm đổi giá trị số; số, đơn vị và viết tắt luôn chờ người duyệt.
- **Rà soát ngữ pháp và cấu trúc câu**: gợi ý riêng cho văn bản tài chính, không tự áp dụng.
- **Duyệt và xuất**: xem trước, chấp nhận hoặc từ chối từng chỉnh sửa rồi xuất văn bản cuối.

## Kết quả chính

Thước đo là **CER**: tỷ lệ ký tự sai so với văn bản đúng (%), càng thấp càng tốt. Tập kiểm tra gồm báo cáo tài chính của các công ty không có trong dữ liệu huấn luyện; "nặng" và "nhẹ" là mức nhiễu của ảnh trước khi OCR, "scan" là trang scan thật. Lỗi OCR gốc do Tesseract 5.3.4 sinh ra. Mọi cấu hình được chọn trên tập validation, rồi tập kiểm tra chỉ được chấm đúng một lần theo [giao thức đánh giá](docs/eval_protocol_v2.md). Khoảng tin cậy và kiểm định thống kê nằm trong [results/v2/analysis/](results/v2/analysis/).

**Mô hình do nhóm fine-tune.** Đầu ra đi qua lớp bảo vệ số liệu: nếu mô hình định đổi một con số, hệ thống giữ lại bản OCR của dòng đó.

| Hệ thống | VI nặng | VI nhẹ | EN nặng | EN nhẹ | Scan VI | Scan EN |
|---|---|---|---|---|---|---|
| OCR gốc | 11,92 | 1,71 | 8,97 | 0,22 | 2,59 | 2,12 |
| **ByT5-base** | **5,88** | **0,32** | **4,53** | **0,15** | **1,39** | 1,70 |
| Qwen3.5-0.8B | 10,94 | 1,31 | 8,44 | 0,21 | 1,67 | 1,93 |
| ByT5-small | 6,84 | 0,45 | 5,55 | 0,15 | 1,62 | 1,75 |
| ByT5-small + tích chập tĩnh | 6,93 | 0,47 | 5,61 | 0,16 | 1,59 | **1,64** |
| ByT5-small + DSC | 6,84 | 0,46 | 5,55 | 0,16 | 1,56 | 1,74 |

ByT5-base và Qwen3.5-0.8B huấn luyện 3 seed với cùng 240 nghìn ví dụ. Ba biến thể ByT5-small dùng 120 nghìn ví dụ để so riêng tác dụng của DSC: bản gốc 3 seed, hai bản có tích chập 6 seed.

**Mô hình có sẵn, dùng nguyên không fine-tune**, để so sánh. Nhóm này chỉ được chấm trên một phần của tập kiểm tra, nên dòng OCR gốc hơi khác bảng trên:

| Mô hình | VI nặng | VI nhẹ | EN nặng | EN nhẹ |
|---|---|---|---|---|
| OCR gốc | 11,51 | 1,31 | 9,19 | 0,26 |
| Qwen3.5-2B | 14,97 | 3,01 | 8,59 | 2,48 |
| BARTpho sửa chính tả | 11,57 | 2,54 | – | – |
| CoEdIT-large | – | – | 10,71 | 3,84 |

Các mô hình này gần như không sửa được lỗi OCR, nhiều chỗ còn làm văn bản tệ hơn, nên cần fine-tune. ByT5 gốc chỉ được tiền huấn luyện để điền đoạn bị che, chưa fine-tune thì không biết sửa lỗi, nên không có trong bảng.

**Kết luận chính:**

- **Seq2seq tốt hơn LLM cỡ nhỏ.** ByT5-base giảm CER tiếng Việt nhiễu nặng từ 11,92% xuống 5,88% và tiếng Anh từ 8,97% xuống 4,53%; Qwen3.5-0.8B chỉ giảm 1,0 và 0,5 điểm. Chênh lệch giữa hai mô hình có ý nghĩa thống kê ở cả hai ngôn ngữ (p < 0,001 sau hiệu chỉnh Holm).
- **Lỗi dấu:** ByT5-base giảm tỷ lệ lỗi dấu tiếng Việt 9,2 điểm. Mô hình phục hồi dấu ByT5-small tốt dần theo lượng dữ liệu: CER 1,16% → 0,77% → 0,59% với 0,25, 0,5 và 1 triệu âm tiết.
- **Bảo toàn số liệu và thuật ngữ:** với ByT5-base, lớp bảo vệ không làm đổi giá trị số nào và không làm hỏng thuật ngữ; độ phủ thuật ngữ tài chính tăng 31 điểm, độ chính xác số tăng 0,8 điểm.
- **DSC:** ByT5-small + DSC cho CER ngang bản gốc và bản tích chập tĩnh; khác biệt giữa DSC và tích chập tĩnh không có ý nghĩa thống kê (p = 0,35). Với ByT5-small và ngân sách này, DSC không cải thiện rõ rệt.
- **Ngữ pháp và cấu trúc câu (FinGram):** ByT5-base huấn luyện cho ngữ pháp đạt ERRANT F0.5 0,59 trên tiếng Anh, cao hơn CoEdIT-large (0,42) và Qwen3.5-2B chưa fine-tune (0,46). Với tiếng Việt, Qwen3.5-2B chưa fine-tune tốt hơn (M2 F0.5 0,50 so với 0,23), BARTpho sửa chính tả chỉ đạt 0,04.
- **Giới hạn:** với câu có lỗi ngữ pháp nhưng không có nhiễu OCR, mô hình sửa OCR ByT5-base vẫn đổi 15,4% số dòng, vượt ngưỡng 5% đặt trước: mô hình sửa OCR đôi khi sửa cả ngữ pháp dù không được yêu cầu. Mô hình ngữ pháp riêng báo nhầm 3,3% câu đúng tiếng Anh và 0% câu đúng tiếng Việt. Vì vậy trong ứng dụng, chỉnh sửa ngữ pháp luôn cần người duyệt.

**Chọn engine OCR cho ứng dụng.** Thí nghiệm dùng Tesseract 5.3.4 làm nguồn lỗi cố định, để mọi hệ thống được so trên cùng một kiểu lỗi. Ứng dụng thực tế chọn engine theo số đo trên trang scan thật: tiếng Việt dùng RapidOCR tách dòng kết hợp VietOCR, tiếng Anh dùng RapidOCR (CER 0,44% so với 10,37% của Tesseract khi đọc cả trang). Tesseract là phương án dự phòng; người dùng đổi được bộ OCR ngay trên giao diện. Số đo ở [results/v2/ocr_engines/](results/v2/ocr_engines/).

## Cấu trúc dự án

Dự án gồm 4 phần chính:
1. **Mô hình và đánh giá (`src/`)**: sinh dữ liệu, huấn luyện ByT5/Qwen, DSC, lớp bảo vệ số liệu, chấm điểm và kiểm định thống kê.
2. **Backend API (`demo/api/`)**: FastAPI, cung cấp OCR, sửa lỗi và xuất văn bản.
3. **Frontend (`demo/web/`)**: giao diện Next.js để rà soát chỉnh sửa.
4. **Kết quả (`results/v2/`)**: chỉ số, bảng phân tích, biểu đồ và cấu hình đã khóa.

```text
fin-ocrfix/
├── src/                      # Mã nguồn: dữ liệu, huấn luyện, suy luận, đánh giá
├── demo/
│   ├── api/app.py            # Backend FastAPI
│   ├── web/                  # Frontend Next.js
│   ├── start.ps1             # Chạy backend và frontend trên Windows
│   └── start.sh              # Chạy backend và frontend trên Linux
├── data/                     # Khóa dữ liệu, thuật ngữ, nguồn báo cáo (dữ liệu tải từ Hugging Face)
├── results/v2/               # Chỉ số, phân tích, cấu hình đã chọn; biểu đồ báo cáo ở figures/
├── docs/                     # Giao thức đánh giá và nhật ký sửa đổi
├── notebooks/demo.ipynb      # Notebook trình diễn
├── tests/                    # Kiểm thử
├── tools/download_data.py    # Tải dữ liệu từ Hugging Face
├── requirements.txt          # Thư viện Python
└── README.md
```

Mô hình và dữ liệu lưu trên Hugging Face:
- ByT5-base fine-tune (mô hình mặc định của ứng dụng): [duc130406cp/fin-ocrfix-byt5-base](https://huggingface.co/duc130406cp/fin-ocrfix-byt5-base)
- Qwen3.5-0.8B fine-tune: [duc130406cp/fin-ocrfix-qwen3.5-0.8b](https://huggingface.co/duc130406cp/fin-ocrfix-qwen3.5-0.8b)
- Dữ liệu và dự đoán: [duc130406cp/fin-ocrfix-data](https://huggingface.co/datasets/duc130406cp/fin-ocrfix-data)

Ba biến thể ByT5-small và mô hình ByT5-base sửa ngữ pháp chỉ lưu dự đoán và hash trọng số: mỗi lần huấn luyện sinh dự đoán trên tập validation và tập kiểm tra ngay rồi xóa trọng số vì giới hạn dung lượng, nên kết quả của chúng chấm lại được nhưng không có trong ứng dụng.

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- **Python 3.11**
- **GPU NVIDIA** có driver CUDA (chạy được trên CPU nhưng chậm)
- **Node.js 20.9+** và **npm**
- **Tesseract** kèm gói ngôn ngữ `vie` và `eng` ([hướng dẫn cài](https://tesseract-ocr.github.io/tessdoc/Installation.html))

### 2. Cài đặt môi trường Python
Tại thư mục gốc dự án, mở terminal và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```
Trên Linux, kích hoạt môi trường bằng `source .venv/bin/activate`. Nếu PowerShell chặn kích hoạt môi trường ảo, chạy trước: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 3. Tải dữ liệu và mô hình OCR

```powershell
python tools/download_data.py
python -X utf8 src/ocr_engines.py --download
```
*Lệnh đầu tải tập đánh giá về `data/` và kiểm tra SHA-256; thêm `--train` để tải dữ liệu huấn luyện, `--predictions` để tải dự đoán đã lưu, `--scan` để tải ảnh dòng của tập scan thật. Lệnh sau tải trọng số VietOCR. Mô hình sửa lỗi tự tải từ Hugging Face ở lần chạy đầu.*

Dữ liệu trung gian (PDF nguồn, ảnh render, cặp OCR trước khi trộn) không phát hành; các script trong `src/` dựng lại từ danh sách nguồn trong `data/v2/sources_*.csv`. Dữ liệu huấn luyện ngữ pháp lấy từ W&I+LOCNESS và FCE, cần xin từ nhóm phát hành gốc vì giấy phép không cho phân phối lại. Các tập đánh giá trong `data/` là bản chuẩn; bản trên Hugging Face chỉ để xem.

## Chạy ứng dụng

Cách nhanh nhất là chạy cả backend và frontend bằng một lệnh: `.\demo\start.ps1` (Windows) hoặc `./demo/start.sh` (Linux). Hoặc chạy từng phần:

### Bước 1: Chạy backend
Mở terminal (đã kích hoạt môi trường ảo):

```powershell
python -X utf8 demo/api/app.py
```
Backend chạy tại:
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

1. **Tài liệu gốc**: tải ảnh hoặc PDF, chọn ngôn ngữ và **Bộ OCR** (mặc định RapidOCR + VietOCR cho tiếng Việt, RapidOCR cho tiếng Anh; có thể chọn Tesseract), bấm **Khoanh vùng** nếu chỉ cần đọc một phần, rồi bấm **Chạy OCR**. Ảnh mờ hoặc chữ nhỏ dễ bị đọc sai dấu; nên dùng ảnh nét, độ phân giải cao.
2. **Sửa lỗi**: chọn các dòng OCR cần xử lý, chọn mô hình (mặc định **ByT5-base**; có thể chọn **Qwen3.5-0.8B** fine-tune hoặc các mô hình công khai để so sánh) và chạy.
3. **Duyệt chỉnh sửa**: xem nội dung trước và sau, lọc theo loại, rồi **Chấp nhận** hoặc **Từ chối** từng chỉnh sửa. Chỉnh sửa số, đơn vị, viết tắt và ngữ pháp luôn cần duyệt tay.
4. **Xuất văn bản**: xem trước rồi bấm **Xuất văn bản cuối** để tải tệp `.txt`.

Có thể dùng thử nhanh bằng [notebooks/demo.ipynb](notebooks/demo.ipynb) mà không cần chạy giao diện.

## Tái lập kết quả

```powershell
python -X utf8 -m pytest -q
python tools/download_data.py --predictions
python -X utf8 src/recompute_v2.py --match s2s-b- llm-0.8-
python -X utf8 src/evaluate_v2.py --split test_v1 --official_test --pred_dir results/v2/evaluation/test/test_v1 --glob "s2s-b-*-test_*.jsonl" --variants raw guard --guard_config results/v2/guards/s2s-b.json --postprocess_config results/v2/postprocess/s2s-b.json --metrics_dir results/v2/recheck/metrics --summary results/v2/recheck/summary.csv --access_log results/v2/recheck/test_access.log
python -X utf8 src/analyze_v2.py --metrics_dir results/v2/metrics/selected --out results/v2/recheck/analysis
python -X utf8 src/report_figures.py --analysis results/v2/recheck/analysis --out results/v2/recheck/figures
```
*Các lệnh lần lượt: chạy kiểm thử, tải dự đoán đã lưu, chạy lại các lệnh chấm test chính thức của ByT5-base và Qwen3.5-0.8B rồi so với chỉ số đã lưu, chấm riêng ByT5-base trên một phần tập kiểm tra, dựng lại bảng và kiểm định, rồi vẽ các biểu đồ dùng trong báo cáo. Quy trình đánh giá đầy đủ nằm trong [giao thức](docs/eval_protocol_v2.md) và [nhật ký sửa đổi](docs/eval_protocol_v2_changes.md).*

Huấn luyện lại ByT5-base đúng cấu hình đã công bố (cần `python tools/download_data.py --train`; bản công bố chạy trên một GPU 96 GB hỗ trợ bf16):

```powershell
python -X utf8 src/train_seq2seq.py --model google/byt5-base --revision 92d8c008d55cf7c254915bac165171dfe6c20c44 --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/s2s-b-s3 --system S2S-B --seed 3 --lr 4e-4 --budget_examples 240000 --batch_size 32 --grad_accum 2 --precision bf16
```
*Cấu hình này khớp `training_manifest.json` của mô hình trên Hugging Face (lô hiệu dụng 64, 240 nghìn ví dụ). Với GPU nhỏ, giữ lô hiệu dụng 64 bằng `--batch_size 4 --grad_accum 16 --gradient_checkpointing`; GPU không hỗ trợ bf16 thì dùng `--precision fp32`, khi đó kết quả có thể lệch nhẹ so với bản công bố.*

## Khắc phục lỗi

- **Giao diện báo chưa chạy được OCR**
  Cài Tesseract cùng gói `vie` và `eng`; nếu cài ngoài đường dẫn mặc định, đặt biến `TESSERACT_CMD` rồi khởi động lại backend.
- **Thiếu trọng số mô hình**
  Lần chạy đầu cần mạng để tải ByT5-base và RapidOCR; chạy lại `python -X utf8 src/ocr_engines.py --download` nếu thiếu VietOCR.
- **Kiểm thử báo thiếu tệp dữ liệu**
  Chạy `python tools/download_data.py` trước khi chạy `pytest`.
- **Frontend không gọi được API**
  Kiểm tra terminal chạy backend có lỗi không và cổng `8000` có bị chiếm không. Đổi cổng bằng `python -X utf8 demo/api/app.py --port 8001` và đặt `DEMO_API_URL=http://127.0.0.1:8001` cho frontend.
- **CUDA out of memory**
  Chọn ít mô hình hơn và đặt `DEMO_MAX_LOADED_MODELS=1` trước khi chạy backend.

## Tài liệu tham khảo

1. Pham, Tran, Nguyen (2013). [Vietnamese Text Accent Restoration With Statistical Machine Translation](https://aclanthology.org/Y13-1044.pdf).
2. Do và cộng sự (2025). [Reference-Based Post-OCR Processing with LLM for Precise Diacritic Text in Historical Document Recognition](https://arxiv.org/abs/2410.13305). arXiv:2410.13305.
3. Kanerva và cộng sự (2025). [OCR Error Post-Correction with LLMs in Historical Documents: No Free Lunches](https://arxiv.org/abs/2502.01205). arXiv:2502.01205.
4. Sieberling và cộng sự (2026). [arXiv:2606.03825](https://arxiv.org/abs/2606.03825), Dynamic Short Convolutions (DSC).

Mô hình và công cụ chính: **ByT5**, **Qwen3.5**, **mBART-50**, **BARTpho**, **VietOCR**, **RapidOCR**, **Tesseract**, **CoEdIT**, PyTorch, Hugging Face Transformers, FastAPI và Next.js.
