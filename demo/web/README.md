# Giao diện demo fin-ocrfix

Next.js + shadcn/ui. Hướng dẫn cài đặt và chạy: xem [../README.md](../README.md).

Chế độ duyệt đọc danh mục từ `/api/models`, gửi từng lô tối đa 20 dòng và giữ kết quả của các lô đã xong nếu lô khác lỗi. Quyết định duyệt được lưu riêng theo mô hình và lô. Hai nút duyệt hàng loạt áp dụng cho toàn bộ lựa chọn hiện tại, kể cả những hàng đang bị bộ lọc ẩn; nút chấp nhận an toàn giữ nguyên các quyết định đã từ chối và không nhận chỉnh sửa số, đơn vị, viết tắt hay ngữ pháp.

Bản xem trước dùng tọa độ ký tự của máy chủ. Khi xuất, giao diện gọi `POST /api/export` cho từng lô và ghép các đoạn văn bản do máy chủ trả về thành tệp UTF-8. Chỉ xuất khi mọi lô của mô hình đang xem đã hoàn tất thành công. Phản hồi 409 hiển thị các chỉnh sửa số đang chặn và đưa con trỏ tới hàng tương ứng.

`public/replay.json` dùng mẫu từ `../fixtures/review-replay.json` và một biến thể có số. Có thể duyệt và xem trước khi API tắt; xuất tệp cần API. Điểm OCR và mô hình chưa có được hiển thị là “Chưa có”.

Chạy kiểm thử trình duyệt với API giả khi không có Python hoặc GPU:

```powershell
$env:DEMO_E2E_MOCK_ONLY = "1"
npm.cmd run test:e2e
```

API hiện chưa truyền tiến độ hoặc lỗi từng lô trong một yêu cầu sửa toàn trang. Giao diện chia yêu cầu để cập nhật tiến độ; mỗi lô giữ nguyên cặp nguồn, dự đoán và mã chỉnh sửa khi xuất.
