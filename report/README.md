# Báo cáo và slide

Nguồn báo cáo dùng XeLaTeX, chia theo nội dung để cả nhóm cùng biên tập. `generated/` được sinh từ CSV bằng `src/build_report.py`; không điền tay bảng số. Font Arial và Consolas có trên Windows; có thể thay bằng font hỗ trợ tiếng Việt trong Overleaf.

Từ thư mục gốc:

```powershell
python -X utf8 src/analyze_extended.py
python -X utf8 src/prepare_submission.py
python -X utf8 src/build_report.py
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error slides.tex
```

Đầu ra: `main.pdf`, `slides.pdf`. Trong Overleaf chọn compiler XeLaTeX, giữ cấu trúc `report/` và các hình được tham chiếu trong `results/extended/`.

Trước nộp, cả nhóm kiểm tra tên thành viên, mẫu bìa của môn, giới hạn trang và thời lượng trình bày theo yêu cầu thực tế của giảng viên. Báo cáo không tự nhận benchmark OCR bao phủ đầy đủ năng lực sửa ngữ pháp/cấu trúc câu tổng quát. Các phân tích hậu nghiệm được phân biệt với ma trận chính đã chốt.
