# Gói kiểm tra chất lượng & gắn nhãn chéo 100 dòng (B2 & B4)

- Tổng số dòng mẫu: **100 dòng** (`60` VI + `40` EN, seed `42`, phân tầng đều 10 doanh nghiệp × 2 mức nhiễu).
- Cơ chế gắn chéo: **5 thành viên** (`R1`–`R5`), mỗi thành viên chấm **40 dòng** (20 dòng chính + 20 dòng chéo) để mỗi dòng có đúng **2 người gắn độc lập**.
- Mở `viewer.html` bằng trình duyệt (khi có thư mục `data/lines/r1/` cục bộ) và chọn vai trò của mình để xem trực tiếp ảnh sạch + ảnh OCR song song với `target` và `source`.

## Hướng dẫn điền phiếu `sheet_R*.csv`

1. `text_matches_image`: điền `1` nếu `target` khớp nguyên văn ảnh sạch, `0` nếu lớp text PDF bị lỗi font/mất dấu/sai thứ tự.
2. `crop_ok`: điền `1` nếu ảnh cắt đúng 1 dòng (không mất chữ, không dính dòng khác), `0` nếu cắt hỏng.
3. `reject`: điền `1` nếu dòng cần loại (khi `text_matches_image=0` hoặc `crop_ok=0`), ngược lại `0`.
4. `error_types`: điền các mã lỗi OCR xuất hiện ở `source` so với `target`, cách nhau bằng dấu phẩy (để trống nếu `source == target` hoặc không có lỗi):
   - `DAU`: sai/mất dấu thanh, dấu phụ (tiếng Việt)
   - `KT`: nhầm ký tự chữ (`rn↔m`, `cl↔d`, ...)
   - `SO`: sai ký tự trong số, dấu phân cách hoặc đơn vị (`0↔O`, `1↔l`, ...)
   - `TACH`: tách hoặc gộp sai từ, mất/thừa khoảng trắng
   - `MAT`: mất hoặc thừa ký tự, từ
5. `note`: ghi chú ngắn nếu cần (không sửa trực tiếp cột `source` hoặc `target`).

## Tổng hợp & cập nhật nhãn (R1)

```bash
python src/r1_qa_and_stats.py aggregate-qa --qa_dir data/qa
# Sau khi nhóm chốt các dòng bất đồng trong data/qa/adjudication.csv:
python src/r1_qa_and_stats.py apply-labels --labels data/qa/adjudication.csv --data_dir data
```
