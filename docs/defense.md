# Chuẩn bị bảo vệ

Bộ slide: `report/slides.pdf` gồm 14 trang. Thời lượng gợi ý 10–12 phút, cần điều chỉnh theo yêu cầu giảng viên. Đọc bảng trong `results/summary.csv` và `results/extended/` trước khi tập nói; không học thuộc kết luận thiếu mẫu số.

## Mạch trình bày

| Phần | Thời gian gợi ý | Thông điệp |
|---|---:|---|
| Bài toán và liên hệ học phần | 1 phút | Hiệu chỉnh chuỗi sau OCR là bài toán NLP; khác OCR ảnh và khác kiểm toán tài chính. |
| Dữ liệu, model và metric | 2 phút | 18 cấu hình có baseline, hai ngôn ngữ/hai mức nhiễu, cùng giao thức. |
| Bốn kết quả RQ | 4 phút | Light dễ sửa quá tay; heavy có lợi tùy model; số cần đo cả phục hồi và lỗi mới; strict có đánh đổi. |
| Demo | 2 phút | Tải tài liệu, khoanh vùng OCR, bấm đối chiếu một dòng rồi chạy Transformer; replay có nhãn rõ dùng để giải thích lỗi. |
| Giới hạn và kết luận | 1 phút | Kết luận trong phạm vi benchmark; không tuyên bố tự động sửa an toàn mọi số liệu. |

## Phân công nội dung

R1 giải thích dữ liệu, QA và version sau gắn nhãn. R2 giải thích BARTpho, demo và tái chạy. R3 giải thích CoEdIT, biểu đồ và ví dụ. R4 giải thích LLM, prompt, thinking và RQ4. R5 giải thích metric và mẫu số. Tất cả thành viên cần trả lời được sáu câu đầu dưới đây, không chỉ phần mình viết.

## Câu hỏi trọng tâm

**Đề tài có đúng môn NLP và chủ đề chính tả/ngữ pháp/cấu trúc câu không?**

Đầu vào và đầu ra của Transformer là văn bản. Nhóm nghiên cứu dấu, lỗi chữ và ranh giới từ theo ngữ cảnh, đồng thời khảo sát chuyển tác vụ từ checkpoint chính tả/GEC sang OCR. Việc mô hình sửa ngữ pháp hoặc hoàn tất mảnh câu có thể gây lỗi khôi phục nguyên văn. Nhóm không tuyên bố benchmark OCR kiểm tra đầy đủ sửa ngữ pháp/cấu trúc câu tổng quát.

**Không huấn luyện thì đóng góp ở đâu?**

Nguồn dữ liệu có truy vết, giao thức đối chứng hai ngôn ngữ/hai mức nhiễu, bộ đánh giá miền tài chính, so sánh prompt và phân tích điều kiện thất bại. Đây là đánh giá hệ thống; không tự nhận kiến trúc hoặc metric phổ biến là phát minh mới.

**Mô hình thua OCR thì đề tài thất bại?**

Kết quả trả lời câu hỏi có nên áp dụng hiệu chỉnh và trong điều kiện nào. Ví dụ EN light, CoEdIT sửa khớp 4/77 dòng sai nhưng làm hỏng 268/423 dòng đúng; việc giữ baseline là cần thiết để thấy chi phí thực.

**0% SO có nghĩa không mô hình nào sửa được số?**

Không. Đó là exact-line trên dòng có nhãn SO. Ví dụ `10:000 → 10.000` được sửa nhưng thiếu dấu chấm cuối. Qwen basic VI heavy phục hồi tập số ở 11 dòng và làm mất tính đúng ở 5 dòng trước đó đúng.

**Strict có an toàn hơn không?**

Một số điểm ước lượng tốt hơn, một số xấu hơn. VI heavy giảm CER/CleanBad, VI light broken-valid tăng 3→6; EN heavy broken-valid giảm 3→2 nhưng WER/CleanBad tăng. Prompt là ràng buộc mềm.

**NumPres cao có bảo đảm báo cáo tài chính đúng không?**

Không. Metric so tập số regex, bỏ thứ tự, số lần lặp, dấu âm, ngoặc kế toán và quan hệ số–khoản mục. Giữ đúng tập số chưa chứng minh đúng nghĩa tài chính hay phép tính kế toán.

**Vì sao PDF số và nhiễu tổng hợp?**

Có tham chiếu đối chiếu và kiểm soát nhiễu; đổi lại hiệu năng trên scan thật chưa được chứng minh. QA là kiểm tra mẫu, không xác nhận ground truth đúng tuyệt đối.

**Có rò rỉ dev/test không?**

Target trùng chính xác đã được xử lý; few-shot được đối chiếu với dev. Có mẫu câu gần trùng và cùng doanh nghiệp giữa các tập, nên không diễn giải là unseen-company. Không đưa gold/test vào prompt để suy luận.

**Tại sao CER và exact-match kể chuyện khác nhau?**

CER cộng số lỗi ký tự, có trọng số theo độ dài corpus. Nhiều dòng sửa đúng có thể bị ít ca sinh sai rất dài lấn át. Qwen basic VI heavy có 122 exact-line so 98 của Small nhưng CER cao hơn.

**Khoảng bootstrap qua 0 có nghĩa model chắc chắn không tốt hơn?**

Không. Phép phân tích này chưa cho bằng chứng ổn định về dấu của chênh lệch theo mẫu tài liệu. Cần phân biệt thiếu bằng chứng lợi thế với chứng minh hai hệ thống tương đương. Chỉ có 10 cluster và chưa hiệu chỉnh nhiều so sánh.

**Vì sao kappa reject là N/A dù agreement 100%?**

Không có dòng bị loại ở cả hai người nên biến thiên nhãn bằng 0, kappa là 0/0. Agreement vẫn có ý nghĩa mô tả; kappa các nhãn lỗi có biến thiên được báo riêng.

**Bộ lọc thận trọng có phải cải tiến đã được xác nhận?**

Chưa. Ý tưởng xuất hiện sau khi đã xem test nên là post-hoc. Nó không dùng target để quyết định, nhưng cần tập độc lập mới để xác nhận. Chặn đổi số cũng chặn cả sửa số đúng; không quảng cáo broken-valid=0 như bảo đảm an toàn tài chính.

**Ba bài đọc đóng vai trò gì?**

Pham et al. đặt tiền đề phục hồi dấu theo ngữ cảnh bằng SMT, không phải Transformer. Do et al. có nguồn ebook tham chiếu, khác thiết lập không dùng gold khi inference của đồ án. Kanerva et al. gợi động cơ đánh giá hiệu quả phụ thuộc ngôn ngữ và lỗi sinh thừa; đồ án khảo sát miền/ngôn ngữ khác.

## Kịch bản demo

1. Khởi động bằng `demo/start.ps1 -Preload "nrl-ai/vn-spell-correction-small"`; chờ health sẵn sàng. Có GPU 6 GB thì dùng `DEMO_MAX_LOADED_MODELS=1` khi chuyển sang Qwen.
2. Tải ảnh `demo/fixtures/report-vi.png` hoặc PDF hai trang cùng thư mục, nói rõ là fixture tự sinh để kiểm tra luồng. Chọn ngôn ngữ, khoanh đoạn, chạy OCR và bấm một dòng để đối chiếu khung chữ. Chọn Small cho VI hoặc CoEdIT cho EN rồi chạy so sánh. Nếu muốn minh họa sửa dấu rõ hơn, mở ví dụ dev; nói rõ inference hiện tại có thể khác run lịch sử nếu môi trường/revision khác.
3. Mở replay “VI · Khôi phục số nhưng còn lỗi dấu câu”; chỉ rõ nhãn replay và vì sao số đúng nhưng không exact-line.
4. Mở replay “EN · Sửa quá tay trên dòng đã đúng”; liên hệ với baseline/CleanBad.
5. Nếu mạng/GPU có sự cố, mở `demo/artifacts/walkthrough.webm`, nói rõ đó là bản ghi. Không trình bày kết quả lưu sẵn như chạy trực tiếp.

Trước nộp, đối chiếu mẫu bìa, thành viên, giới hạn trang và thời lượng thực tế của môn; các yêu cầu này chưa có trong repository.
