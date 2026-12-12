# Demo fin-ocrfix

Trang web so sánh cách các mô hình sửa lỗi OCR trong báo cáo tài chính. Mỗi dòng OCR được đặt cạnh đáp án và bản sửa của từng mô hình, có tô màu chỗ khác nhau:

| Ký hiệu | Nghĩa |
|---|---|
| Nền xanh | Mô hình sửa đúng |
| Chữ đỏ, gạch sóng | Mô hình sửa sai |
| **Vòng bút chì đỏ** | Con số bị mô hình đổi sai, ví dụ `2O24` thành `224` |
| Gạch chân chấm | Lỗi OCR còn sót, mô hình chưa sửa |
| Gạch ngang xanh / đỏ | Ký tự bị xoá đúng / sai |
| Chữ nghiêng xanh dương | Chữ cái nằm lẫn trong con số, ví dụ `O` trong `2O24` |

Không nhập đáp án thì phần bị đổi được gạch chân xanh dương, còn con số bị đổi vẫn được khoanh đỏ để người xem kiểm lại.

## Chạy nhanh

Yêu cầu:
- Python 3.10 trở lên, đã chạy `pip install -r requirements.txt` ở thư mục gốc repo.
- Node.js 20 trở lên.
- GPU là tuỳ chọn; chạy trên CPU vẫn được nhưng chậm.

```powershell
# Windows (PowerShell), từ thư mục gốc repo
.\demo\start.ps1
```

```bash
# macOS / Linux / Git Bash
./demo/start.sh
```

Lần đầu chạy, script tự `npm install` và `npm run build`. Sau đó nó bật máy chủ mô hình, nạp sẵn 2 model BARTpho, bật giao diện và mở **http://localhost:3000**. Bấm `Ctrl+C` để tắt cả hai.

Tuỳ chọn của `start.ps1`:

| Tham số | Tác dụng |
|---|---|
| `-Dev` | Chế độ phát triển, tự tải lại khi sửa code giao diện |
| `-Rebuild` | Build lại giao diện trước khi chạy (sau khi `git pull`) |
| `-Preload "a,b"` | Model nạp sẵn khi khởi động. `-Preload ""` để không nạp sẵn |
| `-ApiPort 8001 -WebPort 3001` | Đổi cổng nếu cổng mặc định đang bận |

## Chạy tay (hai cửa sổ terminal)

```bash
# Cửa sổ 1, ở thư mục gốc repo: máy chủ mô hình (cổng 8000)
python demo/api/app.py --preload bmd1905/vietnamese-correction-v2,nrl-ai/vn-spell-correction-small

# Cửa sổ 2: giao diện (cổng 3000)
cd demo/web
npm install          # lần đầu
npm run dev          # hoặc: npm run build && npm start
```

## Kiến trúc

```
Trình duyệt ──► Next.js (demo/web, cổng 3000)
                 │  app/api/[...path]/route.ts: proxy /api/* (chờ tối đa 10 phút)
                 ▼
               FastAPI (demo/api/app.py, cổng 8000)
                 │  khoá GPU, cache model LRU, giới hạn đầu vào
                 ▼
               src/demo.py ──► run_seq2seq_vi / run_seq2seq_en / run_llm + metrics (R5)
```

- **Mô hình chạy bằng Python**, vì Next.js không chạy được PyTorch. FastAPI dùng lại đúng các hàm inference của R2, R3, R4 và metric của R5. Nhờ vậy nhãn "tệ hơn OCR", "làm hỏng dòng đúng"… trên demo tính giống hệt số liệu trong báo cáo.
- **Tô màu chạy ở trình duyệt**, bằng `jsdiff` (`demo/web/lib/diff.ts`). Con số được xét đúng/sai theo *cả con số*, không theo từng ký tự, và dùng cùng regex với `NUMBER_RE` trong `src/metrics.py`.
- **Cơ chế giúp chạy ổn định:**
  - Một khoá GPU: các yêu cầu xếp hàng, không chạy chồng.
  - Giữ tối đa 2 model trong bộ nhớ (LRU), model dùng lâu nhất bị giải phóng trước.
  - Gặp lỗi tràn VRAM thì tự giải phóng cache rồi thử lại một lần.
  - Giới hạn tối đa 20 dòng, mỗi dòng tối đa 600 ký tự, ảnh tối đa 8 MB.
  - Mỗi mô hình lỗi riêng, không làm hỏng kết quả của mô hình khác.
  - Mọi thông báo lỗi bằng tiếng Việt, kèm cách khắc phục.

### Endpoint

| Endpoint | Việc |
|---|---|
| `GET /api/health` | GPU, model đang nạp, Tesseract có sẵn không, máy chủ có bận không |
| `GET /api/models` | Danh sách mô hình theo ngôn ngữ, mô hình nào đã tải về máy |
| `GET /api/examples` | Ví dụ lấy từ `vi_dev` / `en_dev` (không dùng tập test) |
| `POST /api/correct` | `{lang, text, target?, models[]}` → bản sửa và nhãn từng dòng |
| `POST /api/ocr` | Ảnh → văn bản bằng Tesseract (cần cài Tesseract) |

### Cấu hình máy chủ mô hình

Truyền qua tham số dòng lệnh (`python demo/api/app.py --help`) hoặc biến môi trường:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DEMO_DTYPE` | `auto` | `auto`, `fp16`, `bf16`, `fp32` |
| `DEMO_MAX_LOADED_MODELS` | `2` | Số model giữ trong bộ nhớ. GPU 8 GB mà muốn chạy Qwen thì đặt `1` |
| `DEMO_PRELOAD` | (trống) | Model nạp sẵn, cách nhau bằng dấu phẩy |
| `DEMO_QUEUE_TIMEOUT` | `300` | Số giây chờ tối đa khi GPU đang bận |
| `DEMO_API_URL` | `http://127.0.0.1:8000` | Phía Next.js: địa chỉ máy chủ mô hình |
| `DEMO_API_TIMEOUT_MS` | `600000` | Phía Next.js: thời gian chờ tối đa cho một yêu cầu |

## Kiểm thử

```bash
pytest tests/test_demo.py tests/test_demo_api.py   # lõi demo + API (CPU, không cần GPU)
cd demo/web && npm test                            # logic tô màu (vitest)
cd demo/web && npm run typecheck && npm run lint
```

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| "Chưa kết nối được máy chủ mô hình" | Máy chủ Python chưa chạy. Chạy `python demo/api/app.py` ở thư mục gốc repo |
| "Cổng 3000 đang bị tiến trình PID … dùng" | Còn một máy chủ cũ chưa tắt: `taskkill /PID <pid> /T /F`, hoặc dùng `-WebPort 3001` |
| Lần đầu chạy một mô hình rất lâu | Đang tải checkpoint từ Hugging Face (CoEdIT khoảng 3 GB, Qwen vài GB). Xem tiến độ ở cửa sổ máy chủ mô hình |
| "GPU không đủ bộ nhớ" | Bỏ bớt mô hình, hoặc chạy với `DEMO_MAX_LOADED_MODELS=1` |
| Không tải được ảnh lên | Máy chưa cài Tesseract hoặc thiếu gói tiếng Việt. Xem mục "Cài Tesseract" bên dưới |
| Lỗi `huggingface-hub` / `transformers` không tương thích | `pip install "huggingface-hub<2.0"` |

## Cài Tesseract (để đọc chữ từ ảnh)

Tính năng tải ảnh lên cần chương trình Tesseract OCR kèm gói tiếng Việt. Không có Tesseract thì demo vẫn chạy, chỉ phải dán văn bản OCR vào thay vì tải ảnh.

**Windows:**
```powershell
winget install --id UB-Mannheim.TesseractOCR -e
# Bộ cài mặc định chỉ có tiếng Anh. Thêm gói tiếng Việt (mở PowerShell bằng quyền Administrator):
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata_fast/raw/main/vie.traineddata `
  -OutFile "C:\Program Files\Tesseract-OCR\tessdata\vie.traineddata"
```

Bộ cài không thêm Tesseract vào PATH. Demo tự tìm trong `C:\Program Files\Tesseract-OCR`; nếu cài chỗ khác, đặt biến `TESSERACT_CMD` trỏ tới `tesseract.exe`.

Nếu winget báo "đã cài" mà thư mục trên không tồn tại, cài đè bằng `winget install --id UB-Mannheim.TesseractOCR -e --force`.

**Ubuntu / Colab:** `sudo apt-get install tesseract-ocr tesseract-ocr-vie`

Gói tiếng Việt dùng bản `tessdata_fast`, giống gói `tesseract-ocr-vie` của Ubuntu mà R1 dùng để tạo dữ liệu, để OCR trên demo gần với dữ liệu thí nghiệm.

## Ghi chú thiết kế

Giao diện được thiết kế theo skill `frontend-design` và rà theo `web-design-guidelines`; cả hai skill nằm trong `.claude/skills/`.

- **Ý tưởng:** bản soát của kiểm toán viên. Giấy xám ánh xanh như sổ cái, mực xanh đen, bút chì đỏ khoanh số sai, dấu tích xanh kiểm toán. Điểm nhấn duy nhất là vòng bút chì đỏ quanh con số bị đổi sai, vì đó là rủi ro chính của đề tài (RQ2, RQ4).
- **Màu:** giấy `#F2F5F1`, tờ soát `#FBFCFA`, mực `#1C2A3A`, dòng kẻ `#CAD8CD`, xanh kiểm toán `#1E7A4C`, đỏ bút chì `#C4291C`, xanh bút chì `#2C5BBF`.
- **Chữ:**
  - *Be Vietnam Pro*, kiểu chữ do người Việt thiết kế cho tiếng Việt, dùng cho giao diện.
  - *IBM Plex Mono* cho các dòng văn bản, để các phiên bản xếp chồng thẳng hàng từng ký tự. Bản trên Google Fonts không có số 0 gạch chéo, nên chữ cái nằm lẫn trong con số được tô riêng.
- **Chỉ có chế độ sáng**, vì demo được chiếu lên máy chiếu.
