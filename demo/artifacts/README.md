# Bằng chứng demo

Ảnh và video từ Playwright trên môi trường ghi trong `docs/validation.md`.
Video không có thuyết minh. Fixture tự sinh chỉ kiểm tra tích hợp, không phải
scan tài chính thật hay kết quả benchmark.

| Artifact | Nội dung |
|---|---|
| `document.png`, `document.webm` | PDF trang scan → OCR thật → baseline; chọn dòng thứ 2, liên kết bbox và xuất JSON |
| `live-document.png`, `ocr-vi.webm` | Ảnh VI → OCR thật → Small và baseline; soát cạnh tài liệu gốc |
| `pdf-crop.webm` | Khoanh vùng OCR trang scan, giữ tọa độ toàn trang, chuyển sang trang số và OCR lại |
| `ocr.webm` | Tải ảnh EN, OCR thật và chọn dòng trên ảnh |
| `live.png`, `walkthrough.webm` | Nhập văn bản dev VI, chạy Small thật với đáp án để chấm |
| `replay.png`, `replay.webm` | Phát lại predictions test đã lưu, API tắt; có nhãn replay và xuất JSON |
| `mobile.png` | Replay trên màn hình 390 pixel |

Lệnh kiểm chứng: `npm.cmd run test:e2e` trong `demo/web`, bật cả
`DEMO_LIVE_MODELS=1` và `DEMO_LIVE_OCR=1`. Các bản ghi mới nằm trong
`demo/web/test-results/`; không tự ghi đè bằng chứng đã bàn giao.
`npm.cmd run record:demo` tạo một clip trình diễn liên tục khi API/web đang chạy;
clip đó ghi đè `walkthrough.webm`, `replay.png`, `document.png`, `live.png` bằng
phiên ghi mới và có thể minh họa luồng khác các kiểm thử đơn lẻ ở bảng trên.
