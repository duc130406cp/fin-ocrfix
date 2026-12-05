# Bản nháp Báo cáo Tuần 3 — Phần R3 (Seq2Seq Tiếng Anh & Phân tích)

> **Lưu ý:** Toàn bộ số liệu dưới đây lấy trực tiếp từ `results/summary.csv` (tập test chính thức 10 doanh nghiệp: `vi_test` 1.000 dòng/mức nhiễu, `en_test` 500 dòng/mức nhiễu). Các mục có thẻ `[TODO]` sẽ được điền sau khi R4 push kết quả Qwen3.5 và R1 hoàn tất tổng hợp QA 100 dòng.

---

## 1. Phần Phương pháp (`method.tex`) — Baseline & Seq2Seq Tiếng Anh

### 1.1. Baseline "không sửa" (No-Correction Baseline)
Để thiết lập mốc chuẩn đo lường trực tiếp chất lượng đầu ra OCR gốc trước khi hậu xử lý, chúng tôi xây dựng baseline "không sửa" cho cả hai ngôn ngữ (VI và EN) trên hai mức nhiễu (`light`, `heavy`). Baseline giữ nguyên nguyên văn chuỗi đầu vào `source` sau chuẩn hóa Unicode NFC (`prediction = NFC(source)`), đảm bảo mọi cải thiện hay suy giảm (over-correction) của các mô hình đều được đối chiếu công bằng trên cùng một hệ thước đo.

### 1.2. Mô hình Seq2Seq Tiếng Anh (`CoEdIT-Large`)
- **Kiến trúc & checkpoint:** `grammarly/coedit-large` (dựa trên **Flan-T5-Large**, ~783M tham số), được huấn luyện chuyên biệt cho tác vụ chỉnh sửa văn bản có điều kiện bằng chỉ dẫn (instruction-tuned text editing) trên tập dữ liệu CoEdIT.
- **Định dạng đầu vào & giải mã:** Mỗi dòng OCR tiếng Anh được ghép tiền tố chỉ dẫn cố định `"Fix grammatical errors in this sentence: "` theo đúng chuẩn huấn luyện của mô hình. Quá trình sinh sử dụng **greedy decoding** (`do_sample=False`, `num_beams=1`, `max_new_tokens=256`, `seed=42`) nhằm đảm bảo tính tái lập hoàn toàn và tốc độ suy luận ổn định.
- **Xử lý kỹ thuật cho họ T5:** Trong quá trình thử nghiệm, các mô hình T5/Flan-T5 dễ gặp hiện tượng tràn số (`NaN` logits) khi chạy ở `float16` trên GPU thế hệ cũ (như Tesla T4). Do đó, mã nguồn suy luận (`src/run_seq2seq_en.py`) tự động chọn `bfloat16` trên GPU Ampere/Ada (RTX 4050) và tự động lùi về `float32` trên T4/CPU; đồng thời chuẩn hóa Unicode NFC cho chuỗi đầu ra và ghi nhận các chỉ báo chẩn đoán (`empty`, `prefix_echo`, `truncated`, token `<unk>` của SentencePiece).
- **Hiệu năng suy luận thực tế (RTX 4050 Laptop, `bfloat16`, `batch_size=8`):**
  - `en_test` `light` (500 dòng): **157,50 giây** (~3,17 dòng/giây), VRAM đỉnh ~1,54 GB; `empty=0`, `prefix_echo=0`, `truncated=0`, 4 dòng chứa `<unk>` (chủ yếu ký tự bullet `•`).
  - `en_test` `heavy` (500 dòng): **250,74 giây** (~1,99 dòng/giây); `empty=0`, `prefix_echo=0`, `truncated=0`, 19 dòng chứa `<unk>`.

---

## 2. Phần Kết quả (`results.tex`) — Kết quả EN & So sánh Bước đầu

### 2.1. Bảng kết quả Tiếng Anh (`en_test`, 500 dòng/mức nhiễu)

| Mô hình | Nhiễu | CER (%) | WER (%) | Worse (%) | CleanBad (%) | Bảo toàn số (%) | Số bị hỏng | Bảo toàn thuật ngữ (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (không sửa) | light | **0,26** | **1,71** | 0,00 | 0,00 | **98,55** | 0 | **100,00** |
| CoEdIT-Large | light | 3,84 | 10,10 | 61,00 | 63,36 | **98,55** | 0 | 97,37 |
| `[TODO: Qwen3.5 basic/strict]` | light | — | — | — | — | — | — | — |
| Baseline (không sửa) | heavy | **9,19** | 38,05 | 0,00 | 0,00 | **68,12** | 0 | 65,79 |
| CoEdIT-Large | heavy | 10,71 | **35,24** | 43,00 | 50,00 | **68,12** | 0 | **72,37** |
| `[TODO: Qwen3.5 basic/strict]` | heavy | — | — | — | — | — | — | — |

### 2.2. Nhận xét chính cho Seq2Seq Tiếng Anh (`CoEdIT-Large`)
1. **Bảo toàn số liệu tuyệt đối an toàn (RQ2):** Trên toàn bộ 1.000 dòng kiểm thử tiếng Anh (138 dòng chứa số ở mỗi mức nhiễu), `CoEdIT-Large` đạt tỷ lệ bảo toàn số ngang bằng baseline (`98,55%` ở `light`, `68,12%` ở `heavy`) và **không làm hỏng bất kỳ con số hợp lệ nào (`broken_valid_numbers = 0`)**. Điều này cho thấy mô hình không bị hiện tượng "ảo giác số" (hallucinating digits) — một ưu điểm quan trọng trong miền báo cáo tài chính.
2. **Cải thiện có ý nghĩa ở nhiễu nặng nhưng đánh đổi ở CER (RQ1 & RQ2):** Ở mức `heavy`, `CoEdIT-Large` giảm WER từ `38,05%` xuống `35,24%` (-2,81 điểm %) và tăng tỷ lệ bảo toàn thuật ngữ tài chính từ `65,79%` lên `72,37%` (+6,58 điểm %, từ 50/76 lên 55/76 lượt xuất hiện). Tuy nhiên, CER vẫn tăng nhẹ từ `9,19%` lên `10,71%` do mô hình có xu hướng viết lại hoặc bổ sung dấu câu/mạo từ ở các dòng bị cắt lửng.
3. **Hiện tượng sửa quá tay (over-correction) nghiêm trọng ở nhiễu nhẹ:** Trên tập `en_light`, có tới `423/500` dòng (84,6%) vốn đã sạch hoàn toàn từ đầu (`source == target`, CER gốc chỉ `0,26%`). Vì `CoEdIT-Large` được huấn luyện cho bài toán sửa ngữ pháp câu hoàn chỉnh (GEC) thay vì hậu xử lý từng dòng OCR bị ngắt giữa câu, mô hình đã can thiệp vào **63,36% số dòng sạch (`CleanBad = 63,36%`, `Worse = 61,00%`)**, đẩy CER lên `3,84%` và WER lên `10,10%`. Các kiểu sửa quá tay điển hình gồm:
   - Tự động viết hoa chữ cái đầu dòng của một mảnh câu tiếp nối từ dòng trước;
   - Tự thêm dấu chấm cuối dòng hoặc chèn mạo từ (`"the"`, `"a"`) vào tiêu đề/mục lục kế toán;
   - Chuẩn hóa dấu nháy cong `’` thành dấu nháy thẳng `'` hoặc biến đổi ký tự đặc biệt `•` thành `<unk>`.

### 2.3. Đối chiếu sơ bộ với Seq2Seq Tiếng Việt (BARTpho — từ `results/summary.csv`)
- Cùng gặp hiện tượng over-correction trên `vi_light` ở `vietnamese-correction-v2` (`CleanBad = 72,66%`, `Worse = 61,10%`, CER tăng từ `1,31%` lên `2,54%`), trong khi `vn-spell-correction-small` bảo thủ hơn nhiều (`CleanBad = 9,89%`, giảm được WER từ `5,59%` xuống `4,62%` ở `light` và từ `38,37%` xuống `31,06%` ở `heavy`).
- Điểm khác biệt nổi bật ở RQ2: cả hai checkpoint BARTpho đều xuất hiện số bị hỏng (`broken_valid_numbers`: 2 dòng ở `v2 heavy`; 6 dòng ở `small light` và 4 dòng ở `small heavy`), trong khi `CoEdIT-Large` có `0` số bị hỏng.
- `[TODO: Bổ sung so sánh với Qwen3.5 (RQ1–RQ4) và phân tích tỷ lệ sửa theo 5 loại lỗi DAU/KT/SO/TACH/MAT (RQ3) sau khi R4 & R1 hoàn tất.]`
