# Demo fin-ocrfix

Trang Next.js đối chiếu ảnh/PDF báo cáo tài chính với OCR và bản sửa Transformer.
Bên trái là trang gốc; bên phải giữ OCR thô và các tab kết quả theo mô hình.
Khi có đáp án chuẩn, phần tô màu có ý nghĩa:

| Ký hiệu | Nghĩa |
|---|---|
| Nền xanh | Mô hình sửa đúng |
| Chữ đỏ, gạch sóng | Mô hình sửa sai |
| **Vòng bút chì đỏ** | Con số bị mô hình đổi sai, ví dụ `2O24` thành `224` |
| Gạch chân chấm | Lỗi OCR còn sót, mô hình chưa sửa |
| Gạch ngang xanh / đỏ | Ký tự bị xoá đúng / sai |
| Chữ nghiêng xanh dương | Chữ cái nằm lẫn trong con số, ví dụ `O` trong `2O24` |

Không nhập đáp án thì phần bị đổi được gạch chân xanh dương, còn con số bị đổi vẫn được khoanh đỏ để người xem kiểm lại.

## Luồng trình diễn tài liệu

1. Chọn tiếng Việt/Anh rồi tải ảnh hoặc PDF. Chuyển trang, phóng to nếu cần.
2. Bấm **Khoanh vùng**, kéo chọn một đoạn văn bản, hoặc đọc toàn trang bằng
   **Chạy OCR**. PDF số và PDF scan đều được render thành ảnh rồi qua Tesseract;
   không lấy lớp text PDF để giả lập OCR.
3. Bấm dòng OCR hoặc vùng chữ trên ảnh để đối chiếu vị trí. OCR thô được giữ
   nguyên. Mỗi lượt inference chọn tối đa 20 dòng, tối đa 600 ký tự/dòng; mọi
   dòng OCR vẫn hiện, kể cả dòng chưa được chọn.
4. Mở **Chọn mô hình**, bấm **Chạy so sánh**, xem các tab bản sửa và bật/tắt tô
   thay đổi. **Đánh giá với đáp án chuẩn** là tùy chọn, cùng thứ tự/số dòng đã chọn.
5. **Xuất kết quả JSON** lưu OCR, predictions, metric, ID dòng, bbox theo pixel
   trang render, số trang, vùng OCR chuẩn hóa và SHA-256 của tệp. Không nhúng lại
   ảnh base64 vào kết quả.

Đổi trang, vùng hoặc ngôn ngữ sẽ xóa OCR/kết quả cũ để tránh đối chiếu nhầm.
Không giữ kết quả nhiều trang trong một phiên; xử lý/xuất từng trang. Có thể dán
OCR có sẵn khi chưa tải tài liệu, nhưng chế độ này không có tọa độ trên ảnh.
Ví dụ dev và replay nằm trong mục thu gọn riêng; replay luôn có nhãn rõ.

Ảnh tối đa 8 MB/12 triệu pixel, PDF tối đa 20 MB/200 trang; không nhận PDF có mật
khẩu. Trang PDF render tối đa khoảng 200 DPI, giới hạn cạnh 4.000 pixel và diện
tích 12 triệu pixel. OCR dùng `--psm 6`, phù hợp đoạn chữ; với bảng nhiều cột nên
khoanh từng vùng. Demo chưa khôi phục cấu trúc bảng hoặc kiểm tra phép tính kế toán.

Ảnh dưới dùng fixture PDF tự sinh, minh họa liên kết dòng thứ 2 với trang gốc:

![Đối chiếu PDF, OCR và kết quả theo dòng](artifacts/document.png)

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

Lần đầu chạy, script tự `npm ci` và `npm run build`. Sau đó nó bật máy chủ mô hình, nạp sẵn 2 model BARTpho, bật giao diện và mở **http://localhost:3000**. Bấm `Ctrl+C` để tắt cả hai.

Tuỳ chọn của `start.ps1`:

| Tham số | Tác dụng |
|---|---|
| `-Dev` | Chế độ phát triển, tự tải lại khi sửa code giao diện |
| `-Rebuild` | Build lại giao diện trước khi chạy (sau khi `git pull`) |
| `-Check -Preload ""` | Kiểm tra khởi động API/web rồi tự tắt cả hai, không mở trình duyệt |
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
  - Giới hạn inference 20 dòng/lượt, 600 ký tự/dòng; OCR không cắt mất dòng thừa.
  - Mỗi mô hình lỗi riêng, không làm hỏng kết quả của mô hình khác.
  - Mọi thông báo lỗi bằng tiếng Việt, kèm cách khắc phục.

### Endpoint

| Endpoint | Việc |
|---|---|
| `GET /api/health` | GPU, model đang nạp, Tesseract có sẵn không, máy chủ có bận không |
| `GET /api/models` | Danh sách mô hình theo ngôn ngữ, mô hình nào đã tải về máy |
| `GET /api/examples` | Ví dụ lấy từ `vi_dev` / `en_dev` (không dùng tập test) |
| `POST /api/correct` | `{lang, text, target?, models[]}` → bản sửa và nhãn từng dòng |
| `POST /api/document` | Multipart `file`, `page` (từ 1) → ảnh trang render, kích thước, số trang, SHA-256; không cần Tesseract |
| `POST /api/ocr` | Multipart `file`, `lang`, `page`, `region?` → OCR thô và bbox dòng; cần Tesseract |

`region` là chuỗi JSON `{x,y,width,height}` trong [0,1] theo trang render.
Bbox trả về dùng pixel của toàn trang, đã cộng offset vùng cắt. Hai endpoint
nhận lại file mỗi lượt, không tạo kho lưu tài liệu. Metadata tọa độ trong JSON
xuất được frontend gắn vào response hiệu chỉnh, không đưa ảnh vào Transformer.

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
pytest tests/test_demo.py tests/test_demo_api.py tests/test_document_ocr.py
cd demo/web && npm test                            # logic tô màu (vitest)
cd demo/web && npm run typecheck && npm run lint
```

Kiểm thử trình duyệt dùng Playwright, tự quản lý máy chủ và dọn tiến trình:

```powershell
cd demo/web
npm.cmd ci
npx.cmd playwright install chromium
npm.cmd run build
npm.cmd run test:e2e
```

Đặt `DEMO_LIVE_MODELS=1` để chạy thêm model thật, `DEMO_LIVE_OCR=1` để kiểm tra
tải ảnh/PDF, vùng cắt và tọa độ với Tesseract. Checkpoint cần có sẵn hoặc được tải lần đầu. Bản ghi kiểm
thử thật và ảnh chụp nằm trong `demo/artifacts/`; replay luôn được ghi rõ là kết
quả test lưu sẵn. Video có thể tạo lại bằng `npm.cmd run record:demo` khi API/web
đang chạy trên cổng 8017/3017, hoặc đặt `DEMO_WEB_URL` theo địa chỉ đang dùng.

Môi trường demo đã kiểm chứng được liệt kê trong `requirements-demo.txt`
(Python 3.11; CUDA chọn theo hướng dẫn PyTorch). Nó khác môi trường sinh dữ liệu
R1 trong `requirements-r1.txt`. Loader tắt Hub kernel tùy chọn trên các phiên bản
Transformers hỗ trợ để dùng đường PyTorch chuẩn; không cần Triton riêng cho demo.

Nếu PowerShell chặn script, có thể chạy `powershell -ExecutionPolicy Bypass -File
demo/start.ps1` từ thư mục gốc; thay đổi này chỉ áp dụng cho tiến trình đó. Script
dùng `npm.cmd`, không đổi execution policy của hệ thống. Log nằm trong `demo/.logs/`.

Nhãn số liệu phân biệt tập số khớp đáp án, còn lỗi số, mất số vốn đúng và khác
thứ tự/số lần lặp. Tô màu là công cụ căn chỉnh trực quan, không phải cùng một
thước đo với NumPres. Không có đáp án thì chỉ báo thay số cần kiểm tra. Nhánh lọc
thận trọng là đối chứng hậu nghiệm, có thể từ chối cả sửa đúng.

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| "Chưa kết nối được máy chủ mô hình" | Máy chủ Python chưa chạy. Chạy `python demo/api/app.py` ở thư mục gốc repo |
| "Cổng 3000 đang bị tiến trình PID … dùng" | Còn một máy chủ cũ chưa tắt: `taskkill /PID <pid> /T /F`, hoặc dùng `-WebPort 3001` |
| Lần đầu chạy một mô hình rất lâu | Đang tải checkpoint từ Hugging Face (CoEdIT khoảng 3 GB, Qwen vài GB). Xem tiến độ ở cửa sổ máy chủ mô hình |
| "GPU không đủ bộ nhớ" | Bỏ bớt mô hình, hoặc chạy với `DEMO_MAX_LOADED_MODELS=1` |
| Xem được tài liệu nhưng không chạy OCR | Cài Tesseract và gói ngôn ngữ tương ứng, rồi khởi động lại API |
| Không mở được ảnh/PDF | Kiểm tra loại tệp, giới hạn kích thước/số trang và PDF không có mật khẩu |
| Lỗi `huggingface-hub` / `transformers` không tương thích | Dùng môi trường đã kiểm chứng trong `requirements-demo.txt`; không trộn phiên bản từ run lịch sử |

## Cài Tesseract (để đọc chữ từ ảnh)

Nhận dạng chữ từ ảnh/PDF cần Tesseract kèm gói ngôn ngữ. Không có Tesseract vẫn
xem được tài liệu, dùng replay hoặc dán văn bản OCR có sẵn trước khi tải tài liệu.

**Windows:**
```powershell
winget install --id UB-Mannheim.TesseractOCR -e
$tessDataDir = Join-Path $env:LOCALAPPDATA "fin-ocrfix\tessdata"
New-Item -ItemType Directory -Path $tessDataDir -Force | Out-Null
Copy-Item "C:\Program Files\Tesseract-OCR\tessdata\eng.traineddata" $tessDataDir
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata_fast/raw/main/vie.traineddata `
  -OutFile (Join-Path $tessDataDir "vie.traineddata")
```

Bộ cài không thêm Tesseract vào PATH. Demo tự tìm trong `C:\Program Files\Tesseract-OCR`; nếu cài chỗ khác, đặt biến `TESSERACT_CMD` trỏ tới `tesseract.exe`.

Demo ưu tiên `TESSDATA_PREFIX` nếu đã đặt; nếu chưa, nó tự dùng thư mục ngôn ngữ
riêng ở `%LOCALAPPDATA%/fin-ocrfix/tessdata` khi có `eng.traineddata`, nên thêm
gói tiếng Việt không cần quyền ghi vào Program Files.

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
