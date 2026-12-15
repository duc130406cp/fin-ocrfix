# FinOCRFix · Kịch bản hai người trình bày

Dự kiến 12 phút, mỗi người 6 phút. Dừng ở trang 14 để mời câu hỏi. Hai trang phụ lục được đánh số riêng, chỉ mở khi cần. Người 1 phụ trách dữ liệu và thiết kế thực nghiệm. Người 2 phụ trách kết quả, demo và kết luận. Cả hai nên mở sẵn PDF trên cùng máy để chỉ chuyển người nói một lần.

## Người 1 · Từ bài toán đến cách đánh giá

### Trang 1 · 0:00–0:25

“Em xin chào thầy và các bạn. Nhóm 09 xin giới thiệu FinOCRFix. Khi máy đọc sai một báo cáo tài chính, chúng ta muốn nó sửa được chữ. Nhưng nếu nó tự sửa cả số tiền thì sao?”

### Trang 2 · 0:25–1:15

Chỉ vào “đat” và “đông”, rồi chuyển xuống hai từ màu xanh. Đọc số 1.250 tỷ và năm 2024 ở cả hai dòng. Đây là ví dụ nhóm chạy trong notebook. Nếu OCR đọc nhầm số từ đầu, việc giữ nguyên số vẫn có thể giữ lại lỗi. Đó là lý do nhóm đo riêng chất lượng văn bản và độ an toàn của số liệu.

### Trang 3 · 1:15–2:10

Đi theo hai nhánh của sơ đồ. Một dòng trong PDF số cho ta bản chuẩn. Nhóm dựng ảnh dòng, thêm nhiễu rồi chạy Tesseract để lấy đầu vào. Trong tập huấn luyện, 77% ví dụ đến từ việc chạy OCR, 15% được tạo lỗi ở mức văn bản, 8% giữ nguyên. Hỏi ngắn “Nếu mọi dòng huấn luyện đều sai, mô hình học giữ nguyên dòng đúng bằng cách nào?”

### Trang 4 · 2:10–3:10

Nhấn mạnh 5.100 cặp kiểm tra gộp từ 23 công ty. Một dòng có thể tạo nhiều mức nhiễu. Nhóm tách theo doanh nghiệp và lọc gần trùng để tránh mô hình gặp lại nội dung khi kiểm tra. Ngoài ra còn 299 dòng scan thật, được báo cáo riêng. Không cộng nhóm scan vào 5.100 cặp.

### Trang 5 · 3:10–4:10

ByT5-base đọc toàn bộ dòng theo byte UTF-8 trước khi giải mã. Qwen3.5-0.8B đọc chỉ dẫn kèm dòng nguồn rồi sinh tiếp câu trả lời. Hai mô hình dùng cùng dữ liệu, mỗi lần học 240.000 ví dụ tính cả mẫu lặp. Mỗi mô hình chạy ba lần với các seed khác nhau. Ngân sách bằng nhau theo số ví dụ, thời gian và chi phí tính toán có thể khác nhau.

### Trang 6 · 4:10–5:10

Đọc “2 chữ O 24” để người nghe nhận ra chữ O trong năm. Đối chiếu với mã B09-DN. Cùng một kiểu nhầm ký tự nhưng quy tắc phải xét ngữ cảnh. Tiếp theo, chỉ dấu phẩy trong 1,250. Đổi dấu phân cách có thể đổi giá trị nên bộ lọc giữ nguyên văn bản nguồn. Đây là quy tắc của thí nghiệm. Phần mềm có thêm bước duyệt thủ công.

### Trang 7 · 5:10–6:00

Nếu cần 5 thao tác để đưa một dòng về đúng bản chuẩn dài 100 ký tự thì CER là 5%. Chỉ số này cho biết lượng lỗi, nhưng một chữ số bị đổi cũng chỉ tính như một ký tự sai. Vì vậy nhóm đo thêm lỗi dấu, thuật ngữ, số và sửa thừa.

**Chuyển lời lúc 6:00** — “Vậy mô hình nào sửa tốt hơn, và sau khi bật lớp bảo vệ thì còn rủi ro gì? Mình xin chuyển sang phần kết quả của bạn cùng nhóm.”

## Người 2 · Từ bằng chứng đến quyết định triển khai

### Trang 8 · 6:00–7:00

“Ở cả hai ngôn ngữ, ByT5-base giảm khoảng một nửa tỷ lệ lỗi khi nhiễu nặng.” Chỉ ba thanh tiếng Việt rồi đối chiếu tiếng Anh. Biểu đồ dùng đầu ra có bảo vệ. Phần kiểm định H5 và H6 bên dưới dùng đầu ra thô, lấy trung bình chênh lệch theo tài liệu. Vì vậy số kiểm định khác hiệu hai thanh. Không suy rộng p dưới 0,001 sang scan hoặc nhiễu nhẹ.

### Trang 9 · 7:00–7:40

Đọc hai con số 0,22% và 0,15% ở dòng tiếng Anh nhiễu nhẹ. Khi đầu vào gần đúng, lợi ích tuyệt đối nhỏ. Với scan tiếng Việt, CER từ 2,59% còn 1,39%. Scan tiếng Anh chỉ có hai tài liệu nên cần kiểm tra trên nguồn rộng hơn.

### Trang 10 · 7:40–8:20

Đọc ví dụ “Lợi nhuận sau thuế”. Tỷ lệ lỗi dấu giảm từ 11,60% xuống 2,57%, còn tỷ lệ tìm lại thuật ngữ tăng từ 46,78% lên 79,44%. Một chỉ số càng thấp càng tốt, chỉ số kia càng cao càng tốt.

### Trang 11 · 8:20–9:10

Chỉ cột bên phải trước. Mô hình thô làm hỏng 0,80% số vốn đúng. Sau bảo vệ, con số này về 0% trong phép đo. Chuyển sang cột giữa để giải thích giá phải trả. Tỷ lệ số đúng giảm từ 79,42% ở bản thô còn 67,33% khi bật bảo vệ. Số chưa đúng phải được đối chiếu với báo cáo gốc.

### Trang 12 · 9:10–10:00

L1 gồm 59 dòng tiếng Việt và 69 dòng tiếng Anh, có lỗi ngữ pháp nhưng OCR đã đọc đúng. ByT5-base vẫn sửa 15,4% số dòng tính trung bình qua ba lần chạy. Tiêu chí C6 xét cận trên 22,0% so với ngưỡng 5%. Đây là căn cứ để giữ bước duyệt.

### Trang 13 · 10:00–11:20

Người 1 chuẩn bị ứng dụng và chạy thử trước giờ trình bày. Người 2 thao tác trực tiếp.

1. Mở ứng dụng ở http://localhost:3000, chọn tiếng Việt và ByT5-base. Dán dòng `Doanh thu thuan nam 2024 dat 100 ty dong.` vào ô văn bản OCR.
2. Bấm **Chạy so sánh**. Chỉ hai đề xuất “dat” thành “đạt” và “ty dong” thành “tỷ đồng” như ảnh chụp. Chỉ ra “thuan nam” còn thiếu dấu để minh họa giới hạn của mô hình.
3. Thử **Xuất văn bản cuối** khi thay đổi liên quan đến số chưa duyệt. Đọc cảnh báo, duyệt riêng từng thay đổi và xuất lại. Nếu kết quả trên máy khác ảnh, diễn giải đúng những gì đang hiển thị.
4. Nếu quá 15 giây chưa trả kết quả, quay lại ảnh ở trang 13. Nêu rõ đây là ảnh lần chạy thực tế đã lưu. Không chờ tải mô hình trên sân khấu.

### Trang 14 · 11:20–12:00

“Nhóm chọn ByT5-base để đề xuất chỉnh sửa. Mô hình giảm rõ lỗi ký tự khi nhiễu nặng, nhưng vẫn có thể sửa ngoài phạm vi OCR. Bước tiếp theo là bổ sung ví dụ cần giữ nguyên và mở rộng tập scan tiếng Anh.”

## Phân công hỏi đáp

- **Người 1** trả lời về dữ liệu, chống rò rỉ, ngân sách và DSC ở phụ lục 1/2 (trang PDF 15). Khoảng tin cậy chứa 0 nên chưa thể kết luận DSC tốt hơn tích chập tĩnh.
- **Người 2** trả lời về chỉ số, ứng dụng và FinGram ở phụ lục 2/2 (trang PDF 16). Qwen3.5-2B ở đây là mô hình khác với Qwen3.5-0.8B của so sánh OCR chính. FinGram thực tế chấm 390 câu. Điểm tổng hợp đã lưu, nhưng bộ dữ liệu công khai còn thiếu hai tệp điểm token để tái lập kết quả GR-S2S có ngưỡng 0,8.

## Trang 17 · Kết thúc

Sau phần hỏi đáp, người 2 chuyển đến trang cuối và nói “Cảm ơn thầy và các bạn đã lắng nghe!”. Nếu không có câu hỏi, chuyển thẳng từ trang 14 đến trang 17.

## Chuẩn bị và đối chiếu

- Chạy `./demo/start.sh` trên Linux hoặc `.\demo\start.ps1` trên Windows tại gốc dự án sau khi đã cài phụ thuộc. Dùng đúng môi trường và tải trước mô hình. Giữ PDF mở ở trang 13 khi chuyển sang trình duyệt.
- Nguồn cho trang 2–7 gồm `notebooks/demo.ipynb`, `data/v2/ocr_mix_summary.json`, `data/v2/dataset_v2.lock.json`, `docs/eval_protocol_v2.md`, `tests/test_guardrails.py` và chương 3–4 của báo cáo.
- Đối chiếu trang 8–12 và 15–16 trong `results/v2/analysis/` với `main_comparison.csv`, `scan_results.csv`, `diacritics.csv`, `numbers_terms.csv`, `hypothesis_results.csv` và `grammar_fingram.csv`. Số câu FinGram lấy từ hai tệp `data/v2/fingram_test_{vi,en}.jsonl` đã tải.
- Ảnh trang 13 lấy từ ca Playwright chạy ByT5-base thật trong `demo/web/e2e/demo.spec.ts`. Quy tắc duyệt nằm ở `src/review.py` và `demo/api/app.py`.
