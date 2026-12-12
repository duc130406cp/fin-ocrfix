# Báo cáo Tuần 3 (Bản hoàn chỉnh R3) — Seq2Seq Tiếng Anh & Phân tích Tổng hợp

> **Nguồn số liệu:** Toàn bộ bảng và phân tích dưới đây bám sát `results/summary.csv` (18 lượt chấm chính thức của R5 trên tập test 10 doanh nghiệp: `vi_test` 1.000 dòng/mức nhiễu, `en_test` 500 dòng/mức nhiễu), `results/figures/error_types_breakdown.csv` (từ gói QA 100 dòng đã chốt) và các ví dụ thực tế trong `results/figures/typical_examples.md`.

---

## Phần 1 — Phương pháp (`method.tex`): Baseline & Seq2Seq Tiếng Anh

### 1.1. Baseline "không sửa" (No-Correction Baseline)
Để thiết lập mốc chuẩn đo lường trực tiếp chất lượng đầu ra OCR gốc trước khi hậu xử lý, chúng tôi xây dựng baseline "không sửa" cho cả hai ngôn ngữ (VI và EN) trên hai mức nhiễu (`light`, `heavy`). Baseline giữ nguyên nguyên văn chuỗi đầu vào `source` sau chuẩn hóa Unicode NFC (`prediction = NFC(source)`), đảm bảo mọi cải thiện hay suy giảm (over-correction) của các mô hình đều được đối chiếu công bằng trên cùng một hệ thước đo.

### 1.2. Mô hình Seq2Seq Tiếng Anh (`CoEdIT-Large`)
- **Kiến trúc & checkpoint:** `grammarly/coedit-large` (dựa trên **Flan-T5-Large**, ~783M tham số), được huấn luyện chuyên biệt cho tác vụ chỉnh sửa văn bản có điều kiện bằng chỉ dẫn (instruction-tuned text editing) trên tập dữ liệu CoEdIT.
- **Định dạng đầu vào & giải mã:** Mỗi dòng OCR tiếng Anh được ghép tiền tố chỉ dẫn cố định `"Fix grammatical errors in this sentence: "` theo đúng chuẩn huấn luyện của mô hình. Quá trình sinh sử dụng **greedy decoding** (`do_sample=False`, `num_beams=1`, `max_new_tokens=256`, `seed=42`) để giảm ngẫu nhiên; tái lập vẫn phụ thuộc phiên bản, dtype và thiết bị.
- **Xử lý kỹ thuật cho họ T5:** Trong quá trình thử nghiệm, các mô hình T5/Flan-T5 dễ gặp hiện tượng tràn số (`NaN` logits) khi chạy ở `float16` trên GPU thế hệ cũ (như Tesla T4). Do đó, mã nguồn suy luận (`src/run_seq2seq_en.py`) tự động chọn `bfloat16` trên GPU Ampere/Ada (RTX 4050) và tự động lùi về `float32` trên T4/CPU; đồng thời chuẩn hóa Unicode NFC cho chuỗi đầu ra và ghi nhận các chỉ báo chẩn đoán (`empty`, `prefix_echo`, `truncated`, token `<unk>` của SentencePiece).
- **Hiệu năng suy luận thực tế (RTX 4050 Laptop, `bfloat16`, `batch_size=8`):**
  - `en_test` `light` (500 dòng): **157,50 giây** (~3,17 dòng/giây), VRAM đỉnh ~1,54 GB; `empty=0`, `prefix_echo=0`, `truncated=0`, 4 dòng chứa `<unk>` (chủ yếu ký tự bullet `•`).
  - `en_test` `heavy` (500 dòng): **250,74 giây** (~1,99 dòng/giây); `empty=0`, `prefix_echo=0`, `truncated=0`, 19 dòng chứa `<unk>`.

---

## Phần 2 — Kết quả & Phân tích (`results.tex`)

### 2.1. Bảng kết quả đầy đủ Tiếng Anh (`en_test`, 500 dòng/mức nhiễu)

| Mô hình | Nhiễu | CER (%) | WER (%) | Worse (%) | CleanBad (%) | Bảo toàn số (%) | Số bị hỏng | Bảo toàn thuật ngữ (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (không sửa) | light | **0,26** | **1,71** | 0,00 | 0,00 | **98,55** | 0 | **100,00** |
| CoEdIT-Large | light | 3,84 | 10,10 | 61,00 | 63,36 | **98,55** | 0 | 97,37 |
| Qwen3.5-2B (`basic`) | light | 1,37 | 3,17 | 17,00 | 16,55 | 97,83 | 2 | **100,00** |
| Qwen3.5-2B (`strict`) | light | 2,48 | 4,37 | 19,00 | 17,97 | **98,55** | 1 | 97,37 |
| Baseline (không sửa) | heavy | 9,19 | 38,05 | 0,00 | 0,00 | 68,12 | 0 | 65,79 |
| CoEdIT-Large | heavy | 10,71 | 35,24 | 43,00 | 50,00 | 68,12 | 0 | 72,37 |
| Qwen3.5-2B (`basic`) | heavy | **8,42** | **19,95** | **17,60** | **22,22** | **69,57** | 3 | **85,53** |
| Qwen3.5-2B (`strict`) | heavy | 8,59 | 20,43 | 19,00 | 27,78 | **69,57** | 2 | **85,53** |

*(Số dòng sạch hoàn toàn: `423/500` ở `light`, `36/500` ở `heavy`; số dòng chứa số: `138` mỗi mức; số lượt xuất hiện thuật ngữ: `76` mỗi mức.)*

### 2.2. Phân tích RQ1 — Hiệu quả Seq2Seq vs LLM (EN và đối chiếu VI)
- **Trên tiếng Anh (`en_test`):**
  - Ở nhiễu **nặng (`heavy`)**, **`Qwen3.5-2B (basic)` đạt hiệu quả tổng thể tốt nhất**: giảm WER mạnh từ `38,05%` xuống **`19,95%`** (-18,10 điểm %) và là mô hình EN duy nhất cải thiện được CER tổng thể (`9,19% → 8,42%`, tương ứng mức cải thiện tương đối `+8,40%`), theo sát là `Qwen3.5-2B (strict)` (CER `8,59%`, WER `20,43%`, cải thiện `+6,57%`). `CoEdIT-Large` giảm được WER xuống `35,24%` (-2,81 điểm %) nhưng CER tăng nhẹ lên `10,71%` (`-16,48%`) do chèn dấu câu/mạo từ ở các dòng ngắt giữa câu.
  - Ở nhiễu **nhẹ (`light`)**, đầu vào OCR vốn đã rất sạch (CER gốc chỉ `0,26%`, WER `1,71%`, `423/500` dòng sạch hoàn toàn), nên **không mô hình nào vượt qua Baseline**. Tuy vậy, `Qwen3.5-2B` giữ mức độ can thiệp vừa phải hơn nhiều (`CER = 1,37%` với `basic`) so với `CoEdIT-Large` (`CER = 3,84%`, `WER = 10,10%`).
- **Đối chiếu với tiếng Việt (`vi_test`, 1.000 dòng/mức nhiễu):**
  - Điểm khác biệt lớn giữa hai ngôn ngữ nằm ở **sự ổn định CER**: trên `vi_heavy`, `VN-Spell-Small` là mô hình duy nhất giảm được CER tổng thể (`11,51% → 10,91%`, cải thiện `+5,16%`) với tỷ lệ sửa quá tay thấp nhất (`CleanBad = 9,89%` ở `light`, `10,29%` ở `heavy`).
  - Trong khi đó, `Qwen3.5-2B` trên tiếng Việt giảm mạnh WER (`38,37% → 30,38%` ở `strict`) và giảm hơn một nửa lỗi dấu (`14,74% → 6,51%` ở `basic`), nhưng CER tổng thể lại tăng (`11,51% → 16,35%` ở `basic`) do một số dòng nhiễu nặng bị LLM lặp chuỗi hoặc diễn giải dài dòng. `BARTpho-v2` gặp hiện tượng sửa quá tay tương tự `CoEdIT-Large` ở `light` (`CleanBad = 72,66%`, `Worse = 61,10%`).

### 2.3. Phân tích RQ2 — An toàn số liệu, thuật ngữ & hiện tượng sửa quá tay
- **Bảo toàn số liệu (`broken_valid_numbers`):**
  - **`CoEdIT-Large` không có dòng mất giá trị số vốn đúng theo metric hiện hành:** trên `en_test` (138 dòng có số mỗi mức), NumPres bằng baseline (`98,55%` light, `68,12%` heavy), `broken_valid_numbers = 0`. Kết quả này không chứng minh an toàn tuyệt đối: metric chưa kiểm tra dấu âm, thứ tự, số lần lặp, đơn vị hoặc vai trò ngữ nghĩa của số.
  - Qwen nâng NumPres EN heavy từ `68,12%` lên `69,57%`, đồng thời làm mất giá trị số vốn đúng ở một số dòng: EN basic 2 light/3 heavy, strict 1 light/2 heavy; VI basic 3 light/7 heavy, strict 6 light/7 heavy. Đây là **số dòng**, không phải số chữ số hay tổng số token số bị đổi. BARTpho-v2 VI heavy có 2 dòng; Small có 6 light/4 heavy. Không suy ra cơ chế suy luận ngữ nghĩa chỉ từ các điểm số này.
- **Bảo toàn thuật ngữ tài chính (`term_preservation_pct`):**
  - Trên `en_heavy`, `Qwen3.5-2B` (`basic` và `strict`) tăng vọt tỷ lệ bảo toàn thuật ngữ từ `65,79%` lên **`85,53%`** (+19,74 điểm %), vượt xa mức `72,37%` (+6,58 điểm %) của `CoEdIT-Large`. Xu hướng tương tự trên `vi_heavy` khi `Qwen3.5-2B (basic)` tăng từ `51,93%` lên **`64,64%`** (+12,71 điểm %), cao hơn `BARTpho-v2` (`61,88%`) và `VN-Spell-Small` (`56,91%`).
- **Hiện tượng sửa quá tay (`Worse` & `CleanBad`):**
  - `CoEdIT-Large` có tỷ lệ `CleanBad = 63,36%` (`Worse = 61,00%`) trên `en_light` và `50,00%` (`Worse = 43,00%`) trên `en_heavy`. Một giả thuyết phù hợp với các ví dụ là độ lệch miền & độ dài đơn vị văn bản (domain/granularity mismatch): CoEdIT được fine-tune để sửa câu ngữ pháp hoàn chỉnh (GEC), nên khi gặp từng dòng cắt ra từ PDF báo cáo tài chính, mô hình tự động viết hoa đầu dòng đang dở câu, thêm dấu chấm cuối dòng, chèn mạo từ (`"the"`, `"a"`), hoặc đổi `’ → '` và tạo `<unk>` với ký tự bullet `•`.

### 2.4. Phân tích RQ3 — Lỗi dấu tiếng Việt & tỷ lệ sửa đúng tuyệt đối theo 5 loại lỗi (`DAU/KT/SO/TACH/MAT`)

Dựa trên **tỷ lệ sửa đúng tuyệt đối (`prediction == target`, `fix_*_pct`)** từ 100 dòng đã gắn nhãn chéo QA (`results/figures/error_types_breakdown.csv`):

| Ngôn ngữ / Nhiễu | Mô hình tiêu biểu | `DAU` (%) | `KT` (%) | `SO` (%) | `TACH` (%) | `MAT` (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `en heavy` | CoEdIT-Large | — | 0,00 (0/18) | 0,00 (0/3) | 0,00 (0/10) | 0,00 (0/17) |
| `en heavy` | Qwen3.5-2B (`basic`) | — | **22,22** (4/18) | 0,00 (0/3) | **40,00** (4/10) | **23,53** (4/17) |
| `en heavy` | Qwen3.5-2B (`strict`) | — | 16,67 (3/18) | 0,00 (0/3) | 30,00 (3/10) | 17,65 (3/17) |
| `vi heavy` | BARTpho-v2 | 4,55 (1/22) | **3,70** (1/27) | 0,00 (0/9) | **7,69** (1/13) | **4,76** (1/21) |
| `vi heavy` | VN-Spell-Small | 0,00 (0/22) | 0,00 (0/27) | 0,00 (0/9) | 0,00 (0/13) | 0,00 (0/21) |
| `vi heavy` | Qwen3.5-2B (`basic`/`strict`) | **9,09** (2/22) | **3,70** (1/27) | 0,00 (0/9) | **7,69** (1/13) | 0,00 (0/21) |
| `vi light` | VN-Spell-Small | **60,00** (3/5) | 0,00 (0/9) | — | — | 0,00 (0/2) |
| `vi light` | Qwen3.5-2B (`basic`/`strict`) | 40,00 (2/5) | **11,11** (1/9) | — | — | 0,00 (0/2) |

*(Trên `en light` chỉ có 4 dòng nhãn `KT`, tất cả mô hình đều đạt `0,00%` exact-fix.)*

- **`DAU` (dấu tiếng Việt) là nhóm lỗi phục hồi tốt nhất:** Ở `vi_light`, `VN-Spell-Small` đạt `60,00%` và `Qwen3.5-2B` đạt `40,00%` exact-fix. Tính ở mức ký tự trên toàn tập `vi_heavy`, `diacritic_error_rate` giảm hơn một nửa từ `14,74%` (Baseline) xuống **`6,51%`** (`Qwen3.5-2B basic`), `6,79%` (`strict`) và `7,59%` (`VN-Spell-Small`).
- **`TACH`, `MAT`, `KT` trên tiếng Anh (`en_heavy`):** `Qwen3.5-2B (basic)` đạt tỷ lệ sửa khớp nguyên văn cao nhất cho lỗi tách/gộp từ (`TACH`: `40,00%`), mất/thừa ký tự (`MAT`: `23,53%`) và nhầm ký tự (`KT`: `22,22%`). Ngược lại, `CoEdIT-Large` đạt `0,00%` trên mọi nhãn ở thang đo *exact-match* dù có cải thiện một số lỗi từ vựng cục bộ, do vẫn còn lỗi hoặc thay đổi ngoài nguyên văn; chưa có ablation cô lập nguyên nhân.
- **Exact-line trên dòng mang nhãn `SO` là `0/3` EN heavy và `0/9` VI heavy:** Chỉ số yêu cầu khớp toàn dòng, không đo riêng việc sửa từng số. Không thể suy ra mô hình không sửa được số. Trên toàn tập VI heavy, Qwen basic khôi phục tập số ở 11 dòng trước đó sai nhưng làm mất tính đúng ở 5 dòng trước đó đúng; strict tương ứng 10 và 4. Ví dụ `vi_8a5413b452e4c8ed_heavy` được sửa `10:000` thành `10.000` nhưng thiếu dấu chấm cuối nên không exact-line. Kết luận là độ tin cậy khôi phục số còn hạn chế, không phải bất khả thi.

### 2.5. Phân tích RQ4 — Đánh đổi giữa prompt `basic` và `strict` trên `Qwen3.5-2B`
- **Trên tiếng Việt (`vi_test`), prompt `strict` cải thiện một số điểm ước lượng so với `basic`, kèm đánh đổi:**
  - Ở `vi_heavy`, `strict` giảm CER từ `16,35%` xuống `14,97%` (-1,38 điểm %), giảm WER từ `31,56%` xuống `30,38%`, hạ `Worse` (`38,00% → 36,50%`) và đặc biệt giảm `CleanBad` từ `19,12%` xuống `14,71%`, đồng thời giảm ảnh hưởng của một số ca sinh lặp; strict vẫn có output 1.016 ký tự cho target 124 ký tự (như ví dụ `vi_48361ccb53648aaf_heavy` ở mục 2.6).
  - Sự đánh đổi là tỷ lệ bảo toàn thuật ngữ giảm nhẹ ~1,1 điểm % (`64,64% → 63,54%` ở `heavy`; `92,82% → 91,71%` ở `light`) và `broken_valid_numbers` tăng nhẹ ở `vi_light` (`3 → 6`).
- **Trên tiếng Anh (`en_test`), `strict` bảo vệ số liệu tốt hơn nhưng bảo thủ hơn ở sửa văn bản:**
  - `strict` giảm `broken_valid_numbers` ở cả hai mức nhiễu (`3 → 2` ở `heavy`; `2 → 1` ở `light`) và kéo `number_preservation` ở `en_light` từ `97,83%` về lại `98,55%`.
  - Ngược lại, `basic` đạt CER/WER tốt hơn nhẹ trên `en` (`8,42% / 19,95%` so với `8,59% / 20,43%` ở `heavy`; `1,37% / 3,17%` so với `2,48% / 4,37%` ở `light`) và `CleanBad` thấp hơn (`22,22%` so với `27,78%` ở `heavy`).

### 2.6. Ví dụ lỗi điển hình (trích từ `results/figures/typical_examples.md`)
1. **Khôi phục hoàn hảo dòng nhiễu (EN heavy — `en_d4f8ed182332646c_heavy`):**
   - `source` (CER `6,52%`): `Construétion in progress represerits the:coéts of acquiring new assets that have ‘not yet been`
   - `CoEdIT-Large` (CER `3,26%`): vẫn sót `represerits` và đổi `costs` thành `cost`.
   - `Qwen3.5-2B (basic & strict)` (CER `0,00%`): khôi phục chính xác 100% thành `target`.
2. **Ảo giác số liệu ở LLM (EN heavy — `en_dedc5909b96fe418_heavy`):**
   - `target`: `... VND64,309 million (1/1/2024: VND75,580 million) of`
   - `source` giữ đúng 2 con số nhưng sai chữ `cemon`. `Qwen3.5-2B (basic)` tự ý nhân 1.000 lần thành `VND75,580,000 of` (làm hỏng số liệu); `Qwen3.5-2B (strict)` giữ đúng `VND75,580 million`.
3. **Sửa quá tay dòng sạch bởi CoEdIT-Large (EN heavy — `en_c96fd4e49c0d0c62_heavy`):**
   - `source == target` (`Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`): `Qwen3.5-2B` giữ nguyên 100% (CER `0,00%`), còn `CoEdIT-Large` tự chèn `"The"` ở đầu câu và trước `"cost"` (CER `14,61%`).
4. **RQ4 `strict` chặn lỗi lặp chuỗi của `basic` trên tiếng Việt (`vi_48361ccb53648aaf_heavy`):**
   - `Qwen3.5-2B (basic)` bịa lặp cụm `"các khoản đầu tư có thể chuyển đổi thành tiền tệ"` hàng chục lần đẩy CER lên **`787,80%`**, trong khi `Qwen3.5-2B (strict)` giữ CER ở **`18,70%`**.
5. **Giới hạn chung với nhãn `SO` (`vi_03039284335965ca_heavy`):**
   - `target` là `Ngày 17 tháng 6 năm 2024...`, nhưng `source` bị OCR hỏng thành `Ngày 17 tháng ề răm 2024...` → cả `BARTpho-v2` lẫn `Qwen3.5-2B` đều đoán nhầm theo xác suất ngữ cảnh thành `tháng 12 năm 2024` (0% exact-fix).

---

## Phần 3 — Danh mục biểu đồ sẵn sàng cho LaTeX & Slide (`results/figures/`)

Toàn bộ 6 cặp biểu đồ (`.pdf` vector cho LaTeX và `.png` 300 DPI cho slide, dùng font tiếng Việt `DejaVu Sans`) đã được sinh trực tiếp từ `src/analyze.py`:
- **RQ1:** `rq1_cer_wer_comparison.{pdf,png}` — So sánh CER & WER giữa các mô hình trên VI/EN × Light/Heavy.
- **RQ2 (An toàn & bảo toàn):** `rq2_safety_and_preservation.{pdf,png}` — Bảo toàn số liệu, thuật ngữ, tỷ lệ `Worse` và `CleanBad`.
- **RQ2 (Phân tán dòng):** `rq2_cer_scatter_before_after.{pdf,png}` — Scatter CER trước vs sau xử lý (trực quan hóa vùng sửa quá tay phía trên đường chéo $y=x$).
- **RQ3:** `rq3_vi_diacritic_and_error_types.{pdf,png}` — Tỷ lệ lỗi dấu tiếng Việt và hiệu quả sửa theo 5 loại lỗi `DAU/KT/SO/TACH/MAT`.
- **Phân bố lỗi QA:** `error_types_distribution.{pdf,png}` — Phân bố 5 nhãn lỗi OCR trong tập mẫu QA 100 dòng (`error_types_breakdown.csv`).
- **RQ4:** `rq4_basic_vs_strict_tradeoff.{pdf,png}` — Đánh đổi giữa prompt `basic` và `strict` trên `Qwen3.5-2B` (CER/WER vs Bảo toàn số/thuật ngữ/`CleanBad`).
