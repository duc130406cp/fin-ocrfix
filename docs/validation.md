# Kiểm chứng bản cải thiện — 12/12/2026

## Kết quả đã chạy trực tiếp

| Kiểm tra | Kết quả |
|---|---|
| Python | 160 test đạt, 10 subtest đạt |
| Ruff | Toàn bộ `src`, `tests`, `demo/api` đạt |
| Frontend unit tests | 24 test Vitest đạt |
| Frontend | TypeScript, ESLint và production build đạt |
| Trình duyệt | 11 test Playwright đạt, không skip trong lượt kiểm chứng đầy đủ |
| Model thật qua API | 7 cấu hình demo đạt: BARTpho-v2 VI, Small VI, Qwen basic/strict VI, CoEdIT EN, Qwen basic/strict EN |
| OCR thật | Ảnh fixture EN/VI; PDF hai trang gồm trang scan và trang số, OCR vùng cắt giữ tọa độ toàn trang |
| CLI Qwen | Chạy 1 dòng EN dev light với revision cố định; có raw output, fingerprint, số token sinh và lý do dừng EOS |
| Khởi động Windows | `start.ps1 -Check -ApiPort 8027 -WebPort 3027` khởi động thành công rồi tự dọn cả API/web |
| Đối chiếu benchmark | Chấm lại đủ 18 cấu hình, mọi ô của summary khớp |
| Toàn vẹn | 31 file giữ nguyên so `31d6e51`: 27 file dev/test, predictions, prompt, summary và 4 file mẫu lưu trữ; chuẩn hóa CRLF/LF |
| Báo cáo | `report/main.pdf` và `report/slides.pdf` biên dịch bằng XeLaTeX; có bibliography và bảng sinh từ CSV |

Kiểm thử trình duyệt bao phủ replay khi API tắt, xuất JSON, màn hình hẹp, proxy
Next.js→FastAPI, lệch số dòng đáp án, inference model thật và tải ảnh OCR hai
ngôn ngữ. Luồng tích hợp ảnh VI→Tesseract→Small chạy thật; PDF kiểm tra chuyển
trang, crop OCR, pixel bbox, liên kết dòng và JSON xuất khi chỉ chọn dòng thứ 2.
Một ca mock riêng có 24 dòng xác nhận không cắt mất OCR, chỉ giới hạn chọn 20
dòng inference. Chưa có đáp án thì không hiển thị nhãn số bị đổi sai. Test model
thật kiểm tra không có lỗi, đúng số output và trạng thái giao diện; không dùng
một ca demo để khẳng định chất lượng trên toàn benchmark.

Một cảnh báo deprecation từ plugin pytest của môi trường vẫn xuất hiện; không có
test thất bại. Workflow GitHub Actions đã được thêm nhưng chưa chạy trên GitHub
trong phiên này. Không coi kiểm chứng Windows là bằng chứng đã thử mọi hệ điều hành.

## Môi trường kiểm chứng demo

- Windows, Python 3.11.9, Node.js 24.16.0.
- GPU NVIDIA GeForce RTX 2060, 6 GB VRAM; API giữ tối đa một model trong kiểm thử.
- PyTorch `2.6.0+cu124`, Transformers `5.26.0`, Hugging Face Hub `2.6.0`.
- Tesseract `5.4.0.20240606`, có `eng` và `vie`.
- Next.js `16.5.1`; các phiên bản Python trực tiếp được ghi trong `requirements-demo.txt`.

Các revision đã tải cho phiên kiểm chứng:

| Checkpoint | Revision |
|---|---|
| bmd1905/vietnamese-correction-v2 | `a3d342348d39d87622aa58aabd07de38ade8c17b` |
| nrl-ai/vn-spell-correction-small | `32c09da013861cab106aca255949f6871a501965` |
| grammarly/coedit-large | `5637bcdf9d8d4419f97c8cfea36f7d35c79232b6` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

Đây là kiểm chứng triển khai hiện tại, không điền ngược các revision này vào run
benchmark lịch sử. Benchmark được tạo bằng Tesseract 5.3.4 và các môi trường trong
`results/logs`; chưa dựng lại toàn bộ ảnh/OCR hoặc chạy lại ma trận GPU trong phiên
cải thiện. `requirements-r1.txt` dành riêng cho pipeline sinh dữ liệu; môi trường
demo có PyMuPDF khác phiên bản R1. `requirements-demo.txt` pin các dependency trực
tiếp đã dùng, không phải lock xuyên mọi hệ điều hành; cài wheel PyTorch/CUDA phù
hợp thiết bị trước khi cài phần còn lại.

Loader hiện dùng đường PyTorch chuẩn, tắt Hub kernel tùy chọn qua API công khai
của Transformers khi có hỗ trợ. Kiểm thử thực tế ban đầu gặp `No module named
'triton'` khi phiên bản Transformers tự bật kernel không phù hợp Windows; thay
đổi này giải quyết lỗi mà không đổi checkpoint. Qwen vẫn dùng implementation
PyTorch tham chiếu cho các thành phần chưa có kernel tối ưu, nên có thể chậm hơn
môi trường benchmark lịch sử.

## Artifact để kiểm tra lại

- `results/validation/live_models.json`: payload/response của 7 lượt model thật và OCR EN.
- `results/validation/document-result.json`: JSON xuất từ luồng PDF→OCR→baseline, chọn dòng thứ 2 và giữ bbox gốc.
- `results/validation/document-ocr.json`: OCR thật của vùng trang scan và toàn trang PDF số qua Tesseract.
- `results/validation/frozen_inputs.json`: hash LF của 31 file không đổi so baseline trước cải thiện.
- `results/validation/cli/`: một lượt CLI Qwen trên dev; tách hoàn toàn khỏi predictions chính thức.
- `results/extended/analysis.json`: phương pháp bootstrap, hash input và chẩn đoán từng cấu hình.
- `results/extended/*.csv`: clean/dirty, chuyển trạng thái số, per-document, độ bất định, đầu ra và bộ lọc hậu nghiệm.
- `data/dataset.postqa.json`: xác nhận chỉ nhãn QA thay đổi so snapshot sinh dữ liệu.
- `demo/artifacts/`: ảnh chụp và clip từ các kiểm thử trình duyệt thực tế; video không có thuyết minh.

Fixture PDF có một trang chứa ảnh và một trang có text nhúng. Unit test cấm gọi
`Page.get_text` trong preview; kiểm thử trình duyệt nhận dạng cả hai qua OCR.
Đổi trang/vùng/ngôn ngữ xóa kết quả cũ, không giữ kết quả nhiều trang cùng lúc.
`--psm 6` phù hợp đoạn chữ; chưa kiểm chứng phục hồi bảng nhiều cột.
Không dùng các fixture tự sinh như bằng chứng đánh giá scan tài chính thật.
Không dùng các ca test replay làm ví dụ thiết kế prompt. Không dùng coverage hoặc
broken-valid=0 của bộ lọc để tuyên bố an toàn tài chính tự động.

## Lệnh kiểm tra

```powershell
python -m ruff check src tests demo/api
python -X utf8 -m pytest -q
python -X utf8 src/analyze_extended.py
python -X utf8 src/prepare_submission.py
python -X utf8 src/build_report.py --compile
```

```powershell
cd demo/web
npm.cmd ci
npx.cmd playwright install chromium
npm.cmd test
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build
$env:DEMO_LIVE_MODELS = "1"
$env:DEMO_LIVE_OCR = "1"
npm.cmd run test:e2e
```

Nếu chỉ kiểm tra CPU/API baseline/replay thì bỏ hai biến `DEMO_LIVE_*`; các test
model/OCR sẽ được báo skip có lý do. `prepare_submission.py` cần lịch sử Git chứa
snapshot `f08e437` để xác nhận sự thay đổi chỉ ở nhãn. Mọi kiểm tra có tải model
chỉ dùng checkpoint mở, không gọi API inference trả phí.
