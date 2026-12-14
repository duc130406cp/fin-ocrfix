# FinOCRFix

Hậu xử lý lỗi OCR cho báo cáo tài chính tiếng Việt và tiếng Anh bằng Transformer, so sánh seq2seq (ByT5) và LLM cỡ nhỏ (Qwen3.5-0.8B), tập trung vào lỗi dấu và bảo toàn số liệu, thuật ngữ tài chính; có thử nghiệm Dynamic Short Convolutions và kiểm tra ngữ pháp, cấu trúc câu.

**Môn học:** Xử lý ngôn ngữ tự nhiên (INT3406#)  
**Giảng viên:** TS. Trần Hồng Việt  
**Trợ giảng:** HVCH. Nguyễn Tiến Khôi

**Nhóm 09**

| MSSV | Họ và tên | Nhiệm vụ |
|---|---|---|
| 24022295 | Nguyễn Việt Đức | |
| 24022289 | Đồng Minh Đức | |
| 24022259 | Trần Quốc Anh | |
| 24022373 | Nguyễn Công Kiên | |
| 24022493 | Nguyễn Văn Vũ | |

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)

## Tính năng chính

- **OCR ảnh/PDF:** RapidOCR tách dòng kết hợp VietOCR nhận dạng tiếng Việt; RapidOCR cho tiếng Anh; Tesseract làm dự phòng. Giữ tọa độ dòng để đối chiếu với tài liệu gốc.
- **Sửa lỗi OCR:** phục hồi dấu, ký tự, lỗi tách/gộp và thiếu/thừa do OCR; so sánh ByT5 với Qwen3.5-0.8B.
- **Bảo vệ số liệu và thuật ngữ:** `guard-v2` kiểm soát biên dòng, mã, token số và mức chỉnh sửa; lớp rà soát đánh dấu số, đơn vị và viết tắt cần kiểm tra.
- **Rà soát từng chỉnh sửa:** hiển thị nội dung trước/sau và độ tin cậy OCR, mô hình; cho phép chấp nhận hoặc từ chối. Số liệu không bao giờ tự áp dụng.
- **Kiểm tra ngữ pháp và cấu trúc câu:** nhánh gợi ý riêng cho văn bản tài chính VI/EN, đánh giá trên FinGram; chỉnh sửa ngữ pháp luôn cần người duyệt.
- **Đánh giá theo giao thức đăng ký trước:** khóa dữ liệu bằng checksum, chọn cấu hình trên val, ghi nhật ký truy cập test và phân tích thống kê theo cụm.

**Dynamic Short Convolutions (DSC)** là tích chập ngắn theo kênh với kernel sinh riêng cho từng token từ trạng thái ẩn. Theo Sieberling và cộng sự (2026), [arXiv:2606.03825](https://arxiv.org/abs/2606.03825), tích chập có tính nhân quả. Mã tại `src/dsc.py` điều chỉnh cho ByT5 bằng cửa sổ đối xứng 5 vị trí, cộng đầu ra tích chập vào các phép chiếu Q/K/V của mọi lớp encoder; bộ sinh kernel có hạng 16. Mã cũng hỗ trợ thay tích chập tĩnh trong Gated DeltaNet của Qwen bằng DSC nhân quả, nhưng nhánh này không nằm trong thí nghiệm cuối do giới hạn thời gian. Khởi tạo giữ đầu ra ban đầu tương đương mô hình gốc; các đối chứng gồm không tích chập, tích chập tĩnh và nhánh khớp số tham số.

## Kết quả chính

Số liệu dưới đây là lượt chấm test **một lần** theo [giao thức đăng ký trước](docs/eval_protocol_v2.md), sau khi mọi cấu hình đã khóa trên val. ByT5-base và Qwen3.5-0.8B huấn luyện 3 seed với cùng ngân sách 240 nghìn ví dụ; các nhánh ByT5-small dùng 120 nghìn ví dụ, A0 3 seed, A1 và A2 6 seed; khoảng tin cậy và kiểm định theo cụm tài liệu nằm trong [results/v2/analysis/](results/v2/analysis/).

**CER (%) trên test, càng thấp càng tốt** (đầu ra có lớp bảo vệ số liệu; "nặng" và "nhẹ" là mức nhiễu OCR, "scan" là ảnh chụp thật):

| Hệ thống | VI nặng | VI nhẹ | EN nặng | EN nhẹ | Scan VI | Scan EN |
|---|---|---|---|---|---|---|
| OCR gốc (Tesseract 5.3.4) | 11,92 | 1,71 | 8,97 | 0,22 | 2,59 | 2,12 |
| **ByT5-base (seq2seq)** | **5,88** | **0,32** | **4,53** | **0,15** | **1,39** | 1,70 |
| Qwen3.5-0.8B (LLM nhỏ) | 10,94 | 1,31 | 8,44 | 0,21 | 1,67 | 1,93 |
| ByT5-small, không tích chập (A0) | 6,84 | 0,45 | 5,55 | 0,15 | 1,62 | 1,75 |
| ByT5-small, tích chập tĩnh (A1) | 6,93 | 0,47 | 5,61 | 0,16 | 1,59 | **1,64** |
| ByT5-small + DSC (A2) | 6,84 | 0,46 | 5,55 | 0,16 | 1,56 | 1,74 |

![So sánh hệ thống chính](results/v2/analysis/main_comparison.png)

**Kết luận chính:**

- **Seq2seq tốt hơn LLM cỡ nhỏ.** ByT5-base giảm CER tiếng Việt nhiễu nặng từ 11,92% xuống 5,88% (giảm 6,0 điểm) và tiếng Anh từ 8,97% xuống 4,53%. Qwen3.5-0.8B chỉ giảm 1,0 điểm (tiếng Việt) và 0,5 điểm (tiếng Anh). Hiệu số giữa hai mô hình có ý nghĩa thống kê ở cả hai ngôn ngữ (H5, H6, p < 0,001 sau hiệu chỉnh Holm).
- **Lỗi dấu:** ByT5-base giảm tỷ lệ lỗi dấu tiếng Việt 9,2 điểm (H7). Mô hình phục hồi dấu ByT5-small cải thiện đều theo lượng dữ liệu: CER 1,16% → 0,77% → 0,59% với 0,25, 0,5 và 1 triệu âm tiết ([đường học](results/v2/analysis/rq3b_learning_curve.png)).
- **Bảo toàn số liệu và thuật ngữ:** lớp bảo vệ không đổi bất kỳ giá trị số nào (0 lần), không làm hỏng thuật ngữ; độ phủ thuật ngữ tài chính tăng 31 điểm, độ chính xác số tăng 0,8 điểm (H8, H9).
- **DSC:** trên test, ByT5-small có DSC (A2) cho CER ngang bản không tích chập (A0) và bản tích chập tĩnh (A1); kiểm định đăng ký trước A2 so với A1 không có ý nghĩa thống kê (D1, p = 0,35). Kết luận: với ByT5-small và ngân sách này, DSC không cải thiện rõ rệt.
- **Ngữ pháp và cấu trúc câu (FinGram):** mô hình ByT5-base huấn luyện cho ngữ pháp đạt ERRANT F0.5 0,59 trên tiếng Anh, cao hơn CoEdIT-large (0,42) và Qwen3.5-2B zero-shot (0,46). Với tiếng Việt, Qwen3.5-2B zero-shot tốt hơn (M2 F0.5 0,50 so với 0,23), BARTpho sửa chính tả chỉ đạt 0,04.
- **Giới hạn:** trên bộ L1 (câu có lỗi ngữ pháp nhưng không có nhiễu OCR), mô hình sửa OCR ByT5-base vẫn đổi 15,4% dòng, vượt ngưỡng 5% của tiêu chí C6: mô hình sửa OCR đôi khi sửa cả ngữ pháp dù không được yêu cầu. Mô hình ngữ pháp riêng báo nhầm 3,3% câu đúng tiếng Anh và 0% câu đúng tiếng Việt. Vì vậy trong ứng dụng, chỉnh sửa ngữ pháp luôn cần người duyệt.

**Chọn engine OCR cho ứng dụng.** Thí nghiệm dùng Tesseract 5.3.4 làm nguồn lỗi cố định, để mọi hệ thống được so trên cùng một kiểu lỗi. Ứng dụng thực tế chọn engine theo số đo trên trang scan thật: tiếng Việt dùng RapidOCR tách dòng kết hợp VietOCR, tiếng Anh dùng RapidOCR (CER 0,44% so với 10,37% của Tesseract khi đọc cả trang). Tesseract chỉ còn là phương án dự phòng. Số đo ở [results/v2/ocr_engines/](results/v2/ocr_engines/).

## Cấu trúc dự án

1. **Dữ liệu:** nguồn báo cáo, thuật ngữ, tập huấn luyện/đánh giá và checksum.
2. **Mô hình:** huấn luyện, suy luận, DSC, hậu xử lý và rà soát chỉnh sửa.
3. **Ứng dụng:** backend FastAPI, frontend Next.js và notebook demo.
4. **Đánh giá:** bộ kiểm thử, chỉ số, kiểm định và kết quả đã lưu.
5. **Tài liệu:** kế hoạch, giao thức đánh giá và nhật ký sửa đổi.

```text
fin-ocrfix/
├── data/                         # Dữ liệu, nguồn PDF và checksum
│   ├── sources.csv               # Nguồn báo cáo của bộ dữ liệu v1
│   ├── terms.csv                 # Thuật ngữ VI/EN dùng để đánh giá
│   └── v2/                       # Val, test-B, scan, FinGram và khóa dữ liệu
├── demo/
│   ├── api/app.py                # Backend FastAPI
│   ├── web/                      # Frontend Next.js
│   ├── fixtures/                 # Mẫu phát lại kết quả
│   ├── start.ps1                 # Khởi chạy trên Windows
│   ├── start.sh                  # Khởi chạy trên Linux
│   └── README.md                 # Hướng dẫn demo chi tiết
├── docker/                       # Môi trường dựng dữ liệu
├── docs/
│   ├── ke_hoach_v2.md             # Thiết kế nghiên cứu
│   ├── eval_protocol_v2.md        # Giao thức đăng ký trước
│   ├── eval_protocol_v2.sha256    # Checksum giao thức
│   ├── eval_protocol_v2_changes.md # Lịch sử sửa đổi
│   └── grammar_baselines.md       # Hướng dẫn baseline ngữ pháp
├── notebooks/
│   └── demo.ipynb                # Notebook trình diễn
├── prompts/                      # Prompt OCR và ngữ pháp
├── results/                      # Dự đoán và kết quả v1
│   └── v2/                       # Kết quả, cấu hình và nhật ký v2
├── src/
│   ├── build_dataset.py          # Dựng dữ liệu OCR
│   ├── train_base.py             # Chuẩn bị dòng gốc cho huấn luyện
│   ├── train_seq2seq.py          # Huấn luyện ByT5, mBART-50 và đối chứng
│   ├── train_llm.py              # Huấn luyện Qwen toàn phần hoặc LoRA
│   ├── train_common.py           # Tiện ích huấn luyện dùng chung
│   ├── run_seq2seq_vi.py          # Suy luận seq2seq tiếng Việt
│   ├── run_seq2seq_en.py          # Suy luận seq2seq và baseline
│   ├── run_llm.py                # Suy luận Qwen
│   ├── dsc.py                    # Dynamic Short Convolutions
│   ├── model_catalog.py          # Danh mục và đường dẫn mô hình demo
│   ├── document_ocr.py           # Render tài liệu, OCR và tọa độ dòng
│   ├── ocr_engines.py            # RapidOCR và VietOCR
│   ├── demo.py                   # Lõi suy luận và cache mô hình
│   ├── postprocess.py            # Hậu xử lý đầu ra
│   ├── guardrails.py             # Lớp bảo vệ guard-v2
│   ├── review.py                 # Phân loại và duyệt chỉnh sửa
│   ├── evaluate_v2.py            # Chấm dự đoán và tổng hợp chỉ số
│   ├── analyze_v2.py             # Bảng, biểu đồ và kiểm định
│   ├── grammar_baselines.py      # Baseline ngữ pháp zero-shot
│   └── gec_eval.py               # Chấm ngữ pháp M2/ERRANT
├── tests/                        # Kiểm thử mã nguồn và dữ liệu khóa
├── tools/                        # Công cụ hỗ trợ OCR
├── pyproject.toml                # Cấu hình kiểm tra mã
├── requirements.txt              # Phụ thuộc Python, không ghim torch
└── README.md
```

## Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống

- Python **3.11**.
- Windows hoặc Linux với một GPU NVIDIA, driver hỗ trợ CUDA. VRAM cần thiết phụ thuộc mô hình, độ dài chuỗi và batch size.
- Node.js **20.9 trở lên** và npm cho frontend Next.js 16.
- Tesseract kèm dữ liệu ngôn ngữ **`vie`** và **`eng`**. Pipeline dựng dữ liệu dùng Tesseract **5.3.4**.

Trên Windows, cài Tesseract và bổ sung hai gói ngôn ngữ. Demo tự tìm chương trình qua `TESSERACT_CMD`, `PATH` hoặc thư mục cài mặc định `C:\Program Files\Tesseract-OCR`. Xem [hướng dẫn Tesseract](demo/README.md#cài-tesseract-để-đọc-chữ-từ-ảnh).

**Windows — PowerShell**, sau khi cài Tesseract:

```powershell
$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
& $env:TESSERACT_CMD --version
& $env:TESSERACT_CMD --list-langs
```

**Linux — Ubuntu:**

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng
tesseract --version
tesseract --list-langs
```

### 2. Chuẩn bị mô hình

Mô hình sửa lỗi mặc định `byt5-base` được tự tải từ [duc130406cp/fin-ocrfix-byt5-base](https://huggingface.co/duc130406cp/fin-ocrfix-byt5-base) khi chạy lần đầu và lưu trong bộ nhớ đệm Hugging Face. Không cần huấn luyện lại để chạy ứng dụng.

Theo `checkpoint_path` trong [src/model_catalog.py](src/model_catalog.py), thứ tự ưu tiên là `DEMO_BYT5_BASE_PATH`, thư mục `checkpoints/byt5-base` nếu tồn tại, rồi kho mô hình trên Hub. Đặt biến môi trường trước khi khởi động backend hoặc kernel để dùng checkpoint riêng.

| Mô hình trong demo | Nguồn mặc định | Biến môi trường thay thế |
|---|---|---|
| ByT5-base | `checkpoints/byt5-base` nếu có, nếu không tự tải từ Hub | `DEMO_BYT5_BASE_PATH` |
| ByT5 + DSC | `checkpoints/byt5-dsc` (tự chuẩn bị) | `DEMO_BYT5_DSC_PATH` |
| Qwen3.5-0.8B | `checkpoints/qwen-merged` (tự chuẩn bị) | `DEMO_QWEN_MERGED_PATH` |

Các baseline công khai BARTpho, CoEdIT và Qwen zero-shot cũng được tải khi dùng lần đầu.

Giữ đủ cấu hình, tokenizer và trọng số của checkpoint. Với ByT5 + DSC, cần thêm `dsc_config.json` và `dsc.safetensors`. Loader demo yêu cầu checkpoint Qwen hoàn chỉnh; adapter LoRA phải được gộp vào mô hình nền trước khi dùng.

Sau khi cài môi trường Python ở bước 3, tải trọng số VietOCR:

```powershell
python -X utf8 src/ocr_engines.py --download
```

Lệnh Python trên dùng giống nhau trên Linux:

```bash
python -X utf8 src/ocr_engines.py --download
```

Lệnh kiểm SHA-256 và lưu mặc định tại `~/.cache/fin-ocrfix/models/vietocr/vgg_transformer.pth`. Có thể đổi thư mục bằng `FIN_OCRFIX_OCR_MODELS`; nếu chỉ đặt `FIN_OCRFIX_DATA`, thư mục mô hình là `<FIN_OCRFIX_DATA>/models`. RapidOCR tự tải mô hình khi chạy lần đầu. Phần suy luận VietOCR đã có trong mã nguồn, không cần cài thêm gói `vietocr`.

### 3. Cài đặt môi trường Python

Chạy từ thư mục gốc repository. Cài PyTorch phù hợp GPU/driver trước `requirements.txt`; ví dụ dưới đây dùng cấu hình RTX 2060 được ghi trong repository.

**Windows — PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn `Activate.ps1`, cho phép script trong phiên terminal hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Linux — từ thư mục gốc repository:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

`kenlm` là phụ thuộc tùy chọn cho mô hình ngôn ngữ và cổng từ vựng; không cần cho luồng demo mặc định.

## Chạy chương trình

### Bước 1: Chạy backend

Mở terminal tại gốc repository, kích hoạt môi trường Python rồi chạy Uvicorn:

```powershell
python -X utf8 -m uvicorn app:app --app-dir demo/api --host 127.0.0.1 --port 8000
```

Điểm khởi chạy có sẵn trong mã cũng dùng Uvicorn:

```powershell
python -X utf8 demo/api/app.py
```

Các lệnh trên dùng được trên Linux sau khi kích hoạt môi trường tương ứng.

- Kiểm tra backend: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health).
- Tài liệu API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Bước 2: Chạy frontend

Mở terminal thứ hai tại gốc repository:

```powershell
cd demo/web
npm install
npm run dev
```

Trên PowerShell, nếu `npm.ps1` bị chặn, dùng `npm.cmd install` và `npm.cmd run dev`. Trên Linux, dùng cùng các lệnh `npm` ở trên.

Mở [http://localhost:3000](http://localhost:3000). Next.js chuyển tiếp yêu cầu `/api/*` tới backend tại `http://127.0.0.1:8000`; có thể đổi địa chỉ này bằng biến `DEMO_API_URL` trong terminal chạy frontend.

## Chạy demo

1. **Thanh điều khiển:** chọn Tiếng Việt hoặc Tiếng Anh, mở **Chọn mô hình** và chọn **ByT5-base** để dùng mô hình tự tải. Trạng thái kết nối hiển thị ở đầu trang.
2. **Tài liệu gốc bên trái:** tải ảnh/PDF, chuyển trang và phóng to. Bấm **Khoanh vùng** để chọn đoạn cần đọc hoặc giữ toàn trang, rồi bấm **Chạy OCR**. PDF được render thành ảnh trước khi OCR.
3. **OCR thô bên phải:** chọn các dòng cần xử lý; bấm vào dòng hoặc hộp trên ảnh để đối chiếu vị trí. Khi chưa tải tài liệu, có thể dán văn bản OCR có sẵn.
4. **Chạy so sánh:** hệ thống xử lý tối đa 2.000 dòng, mỗi dòng tối đa 600 ký tự, chia thành các lô tối đa 20 dòng. Dòng dưới 5 từ hoặc chỉ có số được giữ nguyên, chuyển sang kiểm tra OCR.
5. **Bản soát:** chuyển tab mô hình, bật/tắt **Tô thay đổi**. Mục **Đánh giá với đáp án chuẩn** nhận đáp án cùng thứ tự và số dòng; chỉ khi có đáp án mới chấm sửa đúng/sai.
6. **Duyệt chỉnh sửa:** lọc theo loại hoặc trạng thái chờ duyệt, xem nội dung trước/sau và độ tin cậy, rồi chọn **Chấp nhận** hoặc **Từ chối**. **Chấp nhận tất cả an toàn** loại trừ số, đơn vị, viết tắt và ngữ pháp.
7. **Xuất văn bản:** kiểm tra **Xem trước văn bản cuối**, sau đó bấm **Xuất văn bản cuối** để tải `.txt`. Máy chủ chặn xuất khi còn chỉnh sửa số chưa được quyết định.

Ảnh tối đa 8 MB/12 triệu pixel; PDF tối đa 20 MB/200 trang và không có mật khẩu. Đổi trang, vùng OCR hoặc ngôn ngữ sẽ xóa kết quả hiện tại; nên xuất trước khi chuyển trang. Mục **Ví dụ dev và phát lại kết quả** có mẫu minh họa, với nhãn phân biệt kết quả phát lại và chạy trực tiếp.

### Demo bằng notebook

Mở [notebooks/demo.ipynb](notebooks/demo.ipynb) bằng JupyterLab từ gốc repository. Cài thêm JupyterLab trong môi trường đã kích hoạt.

**Windows — PowerShell:**

```powershell
python -m pip install jupyterlab
python -m jupyterlab notebooks/demo.ipynb
```

**Linux:**

```bash
python -m pip install jupyterlab
python -m jupyterlab notebooks/demo.ipynb
```

Notebook dùng `src/demo.py` để sửa vài dòng VI/EN, in quyết định bảo vệ số và có ô nhập đường dẫn ảnh tùy chọn. Không cần tải dữ liệu huấn luyện.

## Tái lập kết quả

### Huấn luyện lại trên máy cục bộ

Chỉ tải dữ liệu khi cần huấn luyện lại. Lệnh sau tải từ kho dataset [duc130406cp/fin-ocrfix-data](https://huggingface.co/datasets/duc130406cp/fin-ocrfix-data) vào `data/v2/` và kiểm SHA-256 theo `dataset_v2.lock.json`. Dữ liệu đánh giá đã có trong repository.

**Windows — PowerShell:**

```powershell
python tools/download_data.py
$env:CUDA_VISIBLE_DEVICES="0"
python -X utf8 src/train_seq2seq.py --model google/byt5-base --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/byt5-base --seed 42 --lr 1e-4 --epochs 1 --batch_size 1 --grad_accum 16 --eval_batch_size 1 --gradient_checkpointing --device cuda
python -X utf8 src/train_llm.py --model Qwen/Qwen3.5-0.8B --method lora --lora_r 16 --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/qwen-lora --seed 42 --lr 2e-4 --epochs 1 --batch_size 1 --grad_accum 16 --eval_batch_size 1 --gradient_checkpointing --device cuda
```

**Linux:**

```bash
python tools/download_data.py
export CUDA_VISIBLE_DEVICES=0
python -X utf8 src/train_seq2seq.py --model google/byt5-base --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/byt5-base --seed 42 --lr 1e-4 --epochs 1 --batch_size 1 --grad_accum 16 --eval_batch_size 1 --gradient_checkpointing --device cuda
python -X utf8 src/train_llm.py --model Qwen/Qwen3.5-0.8B --method lora --lora_r 16 --train data/v2/train_ocr_mix_vi.jsonl data/v2/train_ocr_mix_en.jsonl --val data/v2/val_vi.jsonl data/v2/val_en.jsonl --output_dir results/v2/local/qwen-lora --seed 42 --lr 2e-4 --epochs 1 --batch_size 1 --grad_accum 16 --eval_batch_size 1 --gradient_checkpointing --device cuda
```

Chạy hai lệnh huấn luyện lần lượt trên một GPU NVIDIA; mỗi ví dụ chạy một epoch, không thay thế cấu hình thực nghiệm đã đăng ký. `--precision auto` là mặc định, chọn bf16 hoặc fp32 theo GPU; cần đủ VRAM cho mô hình và trạng thái huấn luyện. Checkpoint chỉ được ghi trong `results/v2/` hoặc ngoài repository. Để dùng ByT5 vừa huấn luyện, đặt `DEMO_BYT5_BASE_PATH` tới thư mục đầu ra. Qwen LoRA phải được gộp với mô hình nền trước khi đặt `DEMO_QWEN_MERGED_PATH`.

### Đánh giá và phân tích

Chạy từ gốc repository với môi trường Python đã kích hoạt:

```powershell
python -X utf8 -m pytest -q
```

Các lệnh Python một dòng dưới đây dùng được trên cả PowerShell và Linux. Bộ chấm nhận file `{hệ_thống}_{lang}_{noise}.jsonl`, chứa `id` và `prediction`; `source`, nếu có, phải khớp dữ liệu gốc.

**Chấm val:** sau khi gom các dự đoán đã kiểm hash vào bố cục `results/v2/evaluation/`, chạy:

```powershell
python -X utf8 src/evaluate_v2.py --split val --pred_dir results/v2/evaluation/val --glob "*.jsonl" --variants raw --metrics_dir results/v2/recheck/metrics --summary results/v2/recheck/summary.csv
```

**Chấm test:** ví dụ cho các seed ByT5-base trên test v1, dùng cấu hình hậu xử lý và guard đã chọn trên val:

```powershell
python -X utf8 src/evaluate_v2.py --split test_v1 --official_test --pred_dir results/v2/evaluation/test/test_v1 --glob "s2s-b-*-test_*.jsonl" --variants raw guard --guard_config results/v2/guards/s2s-b.json --postprocess_config results/v2/postprocess/s2s-b.json --metrics_dir results/v2/recheck/metrics --summary results/v2/recheck/summary.csv --access_log results/v2/recheck/test_access.log
```

Các cấu hình `guards/` và `postprocess/` phải lấy từ lựa chọn val đã khóa, không dùng ngưỡng mặc định để thay thế kết quả chính thức. Các tập test khác dùng `--split test_b`, `scan`, `fingram_test` hoặc `l1`, với thư mục dự đoán tương ứng dưới `results/v2/evaluation/test/`.

**Phân tích bảng, biểu đồ và kiểm định:**

```powershell
python -X utf8 src/analyze_v2.py --metrics_dir results/v2/recheck/metrics --out results/v2/recheck/analysis
```

Phân tích đọc JSON chỉ số, không đọc `summary.csv` để kiểm định. Cần cung cấp các lựa chọn đã khóa trong `analysis_inputs.json` và bằng chứng thống kê theo giao thức; thiếu dữ liệu thì các kiểm định liên quan được ghi là chưa đủ bằng chứng.

**Baseline ngữ pháp:** chọn một baseline để chạy FinGram dev, ví dụ Qwen có revision đã ghim trong `src/model_revisions.json`:

```powershell
python -X utf8 src/grammar_baselines.py --baseline qwen3.5-2b
```

CoEdIT và bmd1905 yêu cầu commit SHA thực tế, đủ 40 ký tự:

```powershell
python -X utf8 src/grammar_baselines.py --baseline coedit-large bmd1905 --coedit_large_revision "<SHA CoEdIT>" --bmd1905_revision "<SHA bmd1905>"
```

Dự đoán dev nằm trong `results/v2/grammar_baselines/dev/predictions/`. Ví dụ chấm VI:

```powershell
python -X utf8 src/gec_eval.py --split dev --lang vi --pred results/v2/grammar_baselines/dev/predictions/zs-bmd1905-fingram-dev_vi_gram.jsonl --out results/v2/recheck/metrics/zs-bmd1905-fingram-dev_vi_gram.gec.json
```

VI dùng M2; EN cần ERRANT 3.0.2 và mô hình spaCy `en_core_web_sm`, cài trong môi trường riêng phù hợp. Xem [hướng dẫn baseline ngữ pháp](docs/grammar_baselines.md).

Theo [giao thức](docs/eval_protocol_v2.md), lượt chấm test chính thức chỉ chạy **một lần**, sau khi khóa mọi lựa chọn trên val. `--official_test` kiểm hash giao thức đã commit/đẩy lên remote và ghi nhật ký truy cập. Các lệnh trên minh họa quy trình chấm dự đoán đã lưu; không sinh lại dự đoán test sau khi mở gói niêm phong. Kiểm tra tái lập suy luận dùng 100 dòng val.

## Khắc phục lỗi

- **Thiếu Tesseract hoặc dữ liệu ngôn ngữ:** cài chương trình cùng `vie`/`eng`; đặt `TESSERACT_CMD` nếu cài ngoài đường dẫn mặc định, rồi khởi động lại backend. Frontend hiện kiểm tra Tesseract và gói ngôn ngữ trước khi cho chạy OCR.
- **Thiếu trọng số:** lần đầu chạy ByT5-base cần mạng để tải mô hình từ Hugging Face. Nếu đặt `DEMO_BYT5_BASE_PATH` hoặc có `checkpoints/byt5-base`, kiểm tra cấu hình, tokenizer và trọng số ở đó; bỏ biến môi trường nếu muốn dùng nguồn mặc định. Chạy `python -X utf8 src/ocr_engines.py --download` nếu thiếu VietOCR; lần đầu dùng mô hình Hugging Face hoặc RapidOCR cần mạng.
- **Cổng đang được sử dụng:** dừng tiến trình demo cũ hoặc đổi backend bằng `python -X utf8 demo/api/app.py --port 8001`; đặt `DEMO_API_URL=http://127.0.0.1:8001` trong terminal frontend. Đổi cổng web bằng `npm run dev -- --port 3001`.
- **CUDA out of memory:** chọn ít mô hình hơn, giảm số dòng và đặt `DEMO_MAX_LOADED_MODELS=1` trước khi khởi động backend; PowerShell dùng `$env:DEMO_MAX_LOADED_MODELS="1"`, Linux dùng `export DEMO_MAX_LOADED_MODELS=1`. ByT5/T5 dùng fp32 hoặc bf16 phù hợp phần cứng, tránh ép fp16.
- **Lỗi chính sách `npm.ps1`:** trên PowerShell dùng `npm.cmd` thay `npm`; không cần đổi ExecutionPolicy của hệ thống.

## Báo cáo và slide

- Báo cáo: đang cập nhật
- Slide: đang cập nhật

## Tài liệu tham khảo

1. Pham, Tran, Nguyen (2013). [Vietnamese Text Accent Restoration With Statistical Machine Translation](https://aclanthology.org/Y13-1044.pdf).
2. Do và cộng sự (2025). [Reference-Based Post-OCR Processing with LLM for Precise Diacritic Text in Historical Document Recognition](https://arxiv.org/abs/2410.13305). arXiv:2410.13305.
3. Kanerva và cộng sự (2025). [OCR Error Post-Correction with LLMs in Historical Documents: No Free Lunches](https://arxiv.org/abs/2502.01205). arXiv:2502.01205.
4. Sieberling và cộng sự (2026). [arXiv:2606.03825](https://arxiv.org/abs/2606.03825), Dynamic Short Convolutions (DSC).

Mô hình và công cụ chính: **ByT5**, **Qwen3.5**, **mBART-50**, **BARTpho**, **VietOCR**, **RapidOCR**, **Tesseract**, **CoEdIT**, PyTorch, Hugging Face Transformers, FastAPI và Next.js.

## Giấy phép

Mã nguồn do Nhóm 09 phát triển được phát hành theo [MIT](LICENSE). Mô hình, thư viện và phần mã kế thừa có giấy phép riêng; xem [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md). Dữ liệu lấy từ báo cáo tài chính công khai của doanh nghiệp, dùng cho nghiên cứu và giáo dục; giấy phép MIT của mã nguồn không áp dụng cho tài liệu nguồn.
