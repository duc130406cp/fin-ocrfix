# Demo fin-ocrfix

Ứng dụng đối chiếu ảnh/PDF báo cáo tài chính với OCR thô và bản sửa của từng mô hình.
Giao diện Next.js gọi API FastAPI; mô hình chạy trên CPU hoặc GPU của máy chủ.

## Chạy ứng dụng

Cần Python 3.10 trở lên, các gói trong `requirements.txt` ở gốc repository và Node.js 20 trở lên.
Cài Tesseract cùng dữ liệu ngôn ngữ `vie`, `eng`: giao diện hiện vẫn kiểm tra chúng trước khi bật nút OCR.
Trên Windows, API tự tìm Tesseract ở thư mục cài mặc định; có thể đặt `TESSERACT_CMD` và `TESSDATA_PREFIX` nếu cài ở nơi khác.

Chạy từ gốc repository:

```powershell
.\demo\start.ps1
```

Trên macOS/Linux hoặc Git Bash:

```bash
./demo/start.sh
```

Script tự cài và build giao diện khi cần, nạp sẵn hai mô hình BARTpho rồi chạy demo tại
**http://localhost:3000**. Mô hình được chọn mặc định trên giao diện là **ByT5-base**.
Bấm `Ctrl+C` để dừng. PowerShell hỗ trợ `-Dev`, `-Rebuild`, `-Preload ""` để bỏ nạp sẵn,
và `-ApiPort 8001 -WebPort 3001` để đổi cổng.

Có thể chạy riêng trong hai terminal:

```bash
python demo/api/app.py
```

```bash
cd demo/web
npm ci
npm run dev
```

## Mô hình

Danh sách lấy từ `src/model_catalog.py` và được API lọc theo ngôn ngữ:

| Mô hình | Ngôn ngữ | Nguồn trọng số |
|---|---|---|
| Không sửa (`baseline`) | Việt, Anh | Giữ nguyên OCR |
| ByT5-base (`byt5-base`) | Việt, Anh | `checkpoints/byt5-base`, nếu thiếu thì tải `duc130406cp/fin-ocrfix-byt5-base` |
| ByT5 + DSC (`byt5-dsc`) | Việt, Anh | `checkpoints/byt5-dsc` |
| Qwen3.5-0.8B LoRA đã gộp (`qwen-0.8b-lora`) | Việt, Anh | `checkpoints/qwen-merged` |
| BARTpho · bmd1905 | Việt | `bmd1905/vietnamese-correction-v2` |
| BARTpho · nrl-ai small | Việt | `nrl-ai/vn-spell-correction-small` |
| CoEdIT large | Anh | `grammarly/coedit-large` |
| Qwen3.5-2B, prompt basic hoặc strict | Việt, Anh | `Qwen/Qwen3.5-2B` |

Có thể đổi đường dẫn ba checkpoint đầu bằng `DEMO_BYT5_BASE_PATH`, `DEMO_BYT5_DSC_PATH`
và `DEMO_QWEN_MERGED_PATH`. Checkpoint Qwen LoRA phải được gộp trước khi nạp.
Các trọng số từ Hugging Face cần mạng khi chưa có trong bộ nhớ đệm.

## OCR và đối chiếu tài liệu

1. Chọn tiếng Việt hoặc tiếng Anh, tải ảnh/PDF, rồi chọn trang hoặc khoanh vùng cần đọc.
2. Bấm **Chạy OCR**. PDF được render thành ảnh trước khi OCR; kết quả có hộp tọa độ để bấm vào dòng và đối chiếu trên trang gốc.
3. Chọn dòng, mô hình và bấm **Chạy so sánh**. Mỗi lượt tối đa 2.000 dòng, 600 ký tự/dòng; giao diện tự chia thành lô tối đa 20 dòng và hiển thị tiến độ từng lô.
4. Xem các tab bản sửa và bật/tắt **Tô thay đổi**. Có thể nhập đáp án chuẩn cùng số dòng và thứ tự để chấm; khi thiếu đáp án, phần tô màu chỉ đánh dấu thay đổi cần kiểm tra.

Tiếng Việt dùng **RapidOCR phát hiện vùng chữ + VietOCR nhận dạng**; tiếng Anh dùng
**RapidOCR**. API tự chuyển sang **Tesseract dự phòng** nếu không nạp được bộ OCR mặc định.
Tham số `engine` của `/api/ocr` cho phép chọn rõ `rapidocr+vietocr`, `rapidocr` hoặc `tesseract`;
khi chọn rõ mà bộ OCR không sẵn sàng, API trả lỗi. `DEMO_OCR_ENGINE` đặt bộ OCR cho cả hai ngôn ngữ.

Ảnh tối đa 8 MB/12 triệu pixel; PDF tối đa 20 MB/200 trang, không có mật khẩu.
Đổi trang, vùng hoặc ngôn ngữ sẽ xóa OCR và kết quả hiện tại; xử lý và xuất từng trang.
Khi chưa tải tài liệu, có thể dán OCR có sẵn hoặc dùng ví dụ dev. Phần phát lại dùng kết quả
đã lưu, có nhãn riêng và không chạy mô hình. Ứng dụng chưa khôi phục cấu trúc bảng hay kiểm tra phép tính kế toán.

## Duyệt chỉnh sửa và xuất kết quả

Mỗi tab mô hình có bảng **Duyệt chỉnh sửa**, bộ lọc loại lỗi và bộ lọc **Chỉ chờ duyệt**.
Bảng hiển thị nội dung trước/sau, độ tin cậy OCR, độ tin cậy mô hình nếu có và nút chấp nhận/từ chối.
Các chỉnh sửa liên quan tới số, đơn vị, viết tắt và ngữ pháp cần duyệt riêng;
**Chấp nhận tất cả an toàn** chỉ nhận các chỉnh sửa đang chờ ngoài những nhóm này.

Bản xem trước cập nhật theo quyết định. **Xuất văn bản cuối** tải tệp `.txt` sau khi API
dựng lại văn bản từ OCR, dự đoán và quyết định duyệt. Cần hoàn tất mọi lô của mô hình;
chỉnh sửa số chưa có quyết định sẽ chặn xuất và được chỉ ra trong bảng.
Phát lại vẫn cần kết nối API để xuất. Tùy chọn **Thêm đối chứng lọc thận trọng** tạo thêm
bản giữ OCR khi thay số hoặc có đầu ra bất thường.

## Cấu hình và kiểm thử

API mặc định ở `127.0.0.1:8000`; proxy Next.js đọc địa chỉ từ `DEMO_API_URL`.
`DEMO_DTYPE` chọn độ chính xác, `DEMO_MAX_LOADED_MODELS` giới hạn cache mô hình (mặc định 2),
`DEMO_PRELOAD` chọn mô hình nạp sẵn và `DEMO_QUEUE_TIMEOUT` đặt thời gian chờ GPU (mặc định 300 giây).
Các endpoint gồm `/api/health`, `/api/models`, `/api/examples`, `/api/document`, `/api/ocr`,
`/api/correct` và `/api/export`.

```bash
pytest tests/test_demo.py tests/test_demo_api.py tests/test_document_ocr.py tests/test_ocr_engines.py tests/test_review.py
cd demo/web
npm test
npm run typecheck
npm run lint
npm run test:e2e
```

Playwright cần Chromium (`npx playwright install chromium`) và bản build giao diện
(`npm run build`). Log của script PowerShell nằm trong `demo/.logs/`.
