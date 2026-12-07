# Bản nháp Báo cáo Tuần 3 — Phần R1 (`data.tex`: Dữ liệu & Pipeline OCR)

> **Lưu ý:** Toàn bộ số liệu trong bản nháp này lấy trực tiếp từ `data/sources.csv`, `data/dataset.meta.json`, `data/dataset_stats.json`, `data/validation.json` và `data/dataset.lock.json` (bộ dữ liệu chính thức `r1-week1-days3-7-v1`, `seed = 42`). Các mục đánh dấu `[TODO]` sẽ được điền ngay sau khi đủ 5 thành viên (`R1`–`R5`) hoàn tất chấm chéo 100 dòng và R1 chạy `aggregate-qa` / `apply-labels`.

---

## 1. Nguồn dữ liệu PDF số (10 doanh nghiệp niêm yết năm 2024)

Để đảm bảo có *ground truth* chính xác tuyệt đối đến từng chữ số và dấu thanh phục vụ đo bảo toàn số liệu tài chính (RQ2) và tỷ lệ lỗi dấu tiếng Việt (RQ3), chúng tôi thu thập **20 báo cáo thường niên năm 2024 dạng PDF số** (có lớp văn bản nhúng đọc trực tiếp được bằng PyMuPDF, không dùng bản scan) từ trang Quan hệ cổ đông chính thức của **10 doanh nghiệp niêm yết trên HOSE** thuộc nhiều lĩnh vực khác nhau (ngân hàng, chứng khoán, công nghệ, sản xuất công nghiệp, bán lẻ, đồ uống, dược phẩm, cảng biển/logistics, cơ điện/hạ tầng). Mỗi doanh nghiệp đều có đồng thời bản tiếng Việt (VI) và bản tiếng Anh (EN) của cùng năm tài chính 2024.

Tất cả tệp PDF đều được cố định URL HTTPS trực tiếp, khoảng trang mục tiêu (tập trung vào phần Báo cáo tài chính, Thuyết minh BCTC hợp nhất và Báo cáo quản trị) và mã băm SHA-256 trong `data/sources.csv` kèm script tải xác minh tự động `src/download_sources.py`. Hai tệp BCTC kiểm toán dạng ảnh scan thử nghiệm ban đầu (HPG BCTC riêng/hợp nhất không có lớp text) và các báo cáo khác năm tài chính (2025) đều được loại khỏi manifest chính thức để đảm bảo tính đồng nhất.

| STT | Mã | Doanh nghiệp | Nhóm ngành | Khoảng trang PDF (VI / EN) | Ứng viên hợp lệ (VI / EN) | Bản ghi cuối (VI / EN) |
|---:|---|---|---|---|---:|---:|
| 1 | **DHG** | CTCP Dược Hậu Giang | Dược phẩm | 76–98 / 76–98 | 250 / 235 | 210 / 110 |
| 2 | **FPT** | CTCP FPT | Công nghệ | 143–213 / 143–213 | 366 / 333 | 210 / 108 |
| 3 | **GMD** | CTCP Gemadept | Cảng biển & Logistics | 15–80 / 15–80 | 1.012 / 1.040 | 210 / 110 |
| 4 | **HPG** | CTCP Tập đoàn Hòa Phát | Thép / Sản xuất | 108–156 / 108–156 | 261 / 218 | 216 / 114 |
| 5 | **IMP** | CTCP Dược phẩm Imexpharm | Dược phẩm | 89–111 / 89–111 | 129 / 108 | 210 / 110 |
| 6 | **PNJ** | CTCP Vàng bạc Đá quý Phú Nhuận | Bán lẻ trang sức | 96–117 / 96–117 | 172 / 161 | 210 / 110 |
| 7 | **REE** | CTCP Cơ Điện Lạnh | Hạ tầng & Cơ điện | 104–164 / 104–164 | 730 / 627 | 210 / 110 |
| 8 | **SAB** | Tổng CTCP Bia – Rượu – NGK Sài Gòn | Đồ uống | 77–105 / 77–105 | 140 / 140 | 202 / 108 |
| 9 | **SSI** | CTCP Chứng khoán SSI | Chứng khoán | 80–hết / 80–hết | 628 / 457 | 212 / 110 |
| 10 | **VCB** | Ngân hàng TMCP Ngoại thương Việt Nam | Ngân hàng | 65–106 / 65–106 | 403 / 375 | 210 / 110 |
| | | **Tổng cộng (20 PDF)** | **10 doanh nghiệp** | | **4.091 / 3.694** | **2.100 / 1.100** |

---

## 2. Pipeline trích xuất dòng, tạo nhiễu và OCR (`src/build_dataset.py`)

Pipeline tạo dữ liệu gồm 5 bước xác định hoàn toàn với `seed = 42` (môi trường kiểm chứng: Python `3.12.3`, PyMuPDF `1.28.0`, Pillow `12.2.0`, pytesseract `0.3.13`, **Tesseract OCR `5.3.4`** với gói `vie` và `eng`):

1. **Trích xuất và lọc dòng văn bản (`target`):** Đọc lớp text từng trang bằng `page.get_text("dict")`, nối các `span` theo thứ tự PDF, chuẩn hóa Unicode NFC và gộp khoảng trắng thừa. Lọc giữ các dòng có **5–40 từ**, chứa ít nhất một chữ cái và không có ký tự điều khiển / ký tự lỗi `U+FFFD`. Loại bỏ: trang xoay, trang có ảnh phủ `> 80%` diện tích (tránh lấy lớp OCR ẩn của trang scan), vùng mép trên/dưới `6%` chiều cao trang (header/footer/số trang), dòng không nằm ngang, bảng nhiều cột (nhận diện qua `find_tables(strategy="lines_strict")` kết hợp heuristic phát hiện ô cùng hàng / khoảng trống span bất thường), và các dòng lặp từ 3 lần trở lên trong cùng tài liệu. Các dòng có chứa chữ số được gắn cờ `has_number = true`.
2. **Lấy mẫu phân tầng và tách `dev` / `test`:** Loại trùng `target` xuyên tài liệu trong cùng ngôn ngữ trước khi chia để triệt tiêu rò rỉ giữa `dev` và `test`. Chế độ `--stratified` chọn cân bằng giữa 10 doanh nghiệp trong từng nhóm (có số / không số) với `seed = 42`. Tập `vi_test` ấn định đúng **800 dòng văn bản + 200 dòng chứa số** (tỷ lệ 20% dòng có số); tập `dev` mỗi ngôn ngữ gồm **40 dòng văn bản + 10 dòng chứa số** (50 dòng gốc). Cờ `--protected_dev_dir` bảo toàn 3 `target` của tập `dev` mẫu ban đầu (đã dùng làm ví dụ few-shot cho R4) nằm trong `dev` mới, đảm bảo tuyệt đối không rò rỉ vào tập `test`.
3. **Render ảnh dòng sạch:** Cắt đúng vùng tọa độ `bbox` của từng dòng ở độ phân giải **300 DPI** (RGB, không kênh alpha) và thêm viền trắng `4 px` xung quanh.
4. **Mô phỏng 2 mức nhiễu bản scan:** Từ mỗi ảnh sạch, sinh đồng thời 2 mức nhiễu với seed dẫn xuất riêng theo `(seed, base_id, noise)` để độc lập với thứ tự xử lý và số tiến trình:
   - **Nhiễu nhẹ (`light`):** hạ độ phân giải xuống **150 DPI**, làm mờ Gaussian (`radius = 0.3`), nén JPEG chất lượng **60**.
   - **Nhiễu nặng (`heavy`):** hạ độ phân giải xuống **100 DPI**, xoay ngẫu nhiên trong khoảng **±1°** (mở rộng khung nền trắng để không cắt chữ), làm mờ Gaussian (`radius = 0.6`), thêm **1% nhiễu muối tiêu**, nén JPEG chất lượng **30**.
   - Ảnh sau giải mã JPEG được lưu lại ở định dạng PNG không mất dữ liệu để bảo toàn đúng ma trận điểm ảnh đưa vào OCR.
5. **Nhận dạng OCR (`source`) & giữ nguyên tính trung thực:** Chạy **Tesseract 5.3.4** (`lang="vie"` hoặc `"eng"`, `--psm 7` cho chế độ một dòng văn bản, timeout `30s/ảnh`), chuẩn hóa Unicode NFC. Cả hai mức nhiễu `light`/`heavy` của cùng một dòng gốc luôn nằm chung một `split`. Các dòng OCR đã đúng hoàn toàn (`source == target`) và các dòng OCR trả về chuỗi rỗng đều được giữ nguyên để phản ánh trung thực hiệu năng OCR và phục vụ đo chỉ số làm hỏng dòng đúng (`CleanBad`).

**Kiểm chứng tái lập (`data/validation.json`):** Khi chạy lại toàn bộ pipeline độc lập hai lượt với `seed = 42`, cả 4 tệp JSONL, tệp truy vết `line_manifest.jsonl`, tệp `dataset.meta.json` cùng toàn bộ **4.800 tệp ảnh** (1.600 ảnh sạch + 3.200 ảnh OCR) đều **trùng khớp 100% từng byte**.

---

## 3. Thống kê mô tả bộ dữ liệu chính thức

Bộ dữ liệu gồm **1.600 dòng gốc** tương ứng **3.200 bản ghi** (`light` + `heavy`), phân bổ đồng đều **310–330 bản ghi/doanh nghiệp** trên cả 10 doanh nghiệp. Bảng dưới đây tổng hợp các đặc trưng văn bản và chất lượng OCR gốc (baseline không sửa, tính theo công thức chuẩn C5):

| Ngôn ngữ | Tập | Nhiễu | Số dòng | Dòng có số | Khớp `target` (`Clean`) | Source rỗng | Độ dài TB (từ / ký tự) | Thuật ngữ (lượt) | CER OCR (%) | WER OCR (%) | Lỗi dấu OCR (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VI | `dev` | `light` | 50 | 10 (20,0%) | 29 (58,0%) | 0 | 17,4 / 76,9 | 8 | 1,20 | 5,07 | 1,23 |
| VI | `dev` | `heavy` | 50 | 10 (20,0%) | 2 (4,0%) | 0 | 17,4 / 76,9 | 8 | 10,43 | 35,71 | 14,35 |
| VI | `test` | `light` | 1.000 | 200 (20,0%) | 556 (55,6%) | 0 | 17,2 / 77,0 | 181 | 1,31 | 5,59 | 1,19 |
| VI | `test` | `heavy` | 1.000 | 200 (20,0%) | 68 (6,8%) | 3 | 17,2 / 77,0 | 181 | 11,51 | 38,37 | 14,74 |
| EN | `dev` | `light` | 50 | 10 (20,0%) | 40 (80,0%) | 0 | 14,6 / 91,9 | 7 | 0,28 | 1,79 | — |
| EN | `dev` | `heavy` | 50 | 10 (20,0%) | 1 (2,0%) | 1 | 14,6 / 91,9 | 7 | 10,10 | 39,15 | — |
| EN | `test` | `light` | 500 | 138 (27,6%) | 423 (84,6%) | 0 | 13,0 / 83,4 | 76 | 0,26 | 1,71 | — |
| EN | `test` | `heavy` | 500 | 138 (27,6%) | 36 (7,2%) | 1 | 13,0 / 83,4 | 76 | 9,19 | 38,05 | — |

**Nhận xét đặc trưng dữ liệu đầu vào:**
- **Phân tách rõ hai chế độ nhiễu:** Nhiễu `light` tạo ra bối cảnh OCR chất lượng cao (CER chỉ `1,31%` ở VI và `0,26%` ở EN, với `55,6%`–`84,6%` dòng đã sạch hoàn toàn), đóng vai trò phép thử nhạy cho hiện tượng *sửa quá tay* (`CleanBad`, `Worse`) ở RQ2. Ngược lại, nhiễu `heavy` đẩy CER lên `11,51%` (VI) và `9,19%` (EN), WER xấp xỉ `38%` ở cả hai ngôn ngữ, với 5 trường hợp Tesseract không nhận dạng được (`source` rỗng).
- **Đặc thù tiếng Việt:** Ở mức `heavy`, tỷ lệ lỗi dấu tiếng Việt của Tesseract lên tới **14,74%** (trên 12.942 cặp âm tiết đối chiếu), xác nhận tính cần thiết của phân tích riêng cho lỗi dấu (RQ3).
- **Độ đa dạng kiểu chữ giữa các doanh nghiệp:** Dù dùng chung tham số nhiễu, CER OCR `heavy` dao động đáng kể giữa các doanh nghiệp (từ `2,23%` ở FPT và `4,24%` ở HPG đến `16,57%` ở VCB và `18,20%` ở DHG trên `vi_test`), phản ánh sự đa dạng thực tế về cỡ chữ, font chữ mảnh/đậm và khoảng cách dòng trong báo cáo tài chính.

---

## 4. Kiểm tra chất lượng thủ công và gắn nhãn 100 dòng (B2 & B4)

Để kiểm chứng chất lượng lớp văn bản PDF, độ chính xác vùng cắt ảnh và phân loại đặc trưng lỗi OCR, chúng tôi lấy mẫu phân tầng **100 dòng từ tập `test`** (`seed = 42`, gồm **60 dòng VI + 40 dòng EN**, **50 `light` + 50 `heavy`**, đúng 10 dòng/doanh nghiệp và không trùng dòng gốc giữa hai mức nhiễu). Mỗi dòng được phân công chéo cho **2 thành viên độc lập** trong nhóm 5 người (`R1`–`R5`, mỗi người chấm 40 dòng trên bộ công cụ `data/qa/viewer.html` và `sheet_R*.csv`) theo hai bước:
1. **Kiểm tra chất lượng trích xuất (B2):** Đối chiếu trực quan ảnh cắt sạch 300 DPI với `target` (`text_matches_image`) và kiểm tra tính toàn vẹn của khung cắt (`crop_ok`, đánh dấu `reject = 1` nếu sai lớp text, mất chữ hoặc dính dòng khác; ngưỡng kiểm soát `≤ 10%`).
2. **Gắn nhãn 5 loại lỗi OCR (B4):** Đa nhãn từ tập `{DAU, KT, SO, TACH, MAT}` trên các dòng có lỗi giữa `source` và `target`.

- **Kết quả kiểm tra sơ bộ phần R1 (`sheet_R1.csv`, 40/100 dòng):**
  - `text_matches_image`: **40/40 (100%)** — lớp text PDF khớp nguyên văn ảnh gốc, không gặp lỗi font hay mất dấu.
  - `crop_ok`: **40/40 (100%)**, `reject`: **0/40 (0%)** — không có dòng bị cắt mất chữ hay dính thêm dòng khác (ghi nhận 8/40 dòng có nét chân chữ dòng liền kề chạm nhẹ 1–2 px ở mép viền do khoảng cách dòng hẹp trong PDF gốc).
  - Phân bố lỗi trên 40 dòng R1 chấm: **15 dòng sạch** (`source == target`) và **25 dòng có lỗi OCR**, xuất hiện đầy đủ cả 5 nhóm lỗi (`DAU`: 11, `KT`: 22, `SO`: 4, `TACH`: 9, `MAT`: 15), bao gồm các lỗi số liệu tài chính nghiêm trọng như `4.4 triệu TEUs` → `3⁄4 triệu TEU<` hay `VND3,380,747,760,000` → `YN03,385,747.760'000`.
- **Kết quả tổng hợp toàn nhóm 100 dòng (5 thành viên, 2 người/dòng, `data/qa/qa_summary.json`):**
  - Tỷ lệ dòng bị loại (B2): **0/100 (0,0%)** (`rejected_either = 0`, `rejected_both = 0`, dưới ngưỡng kiểm soát 10%).
  - Độ đồng thuận giữa 2 người gắn nhãn: Exact Match **94,0%**, Jaccard TB **0,9808**, Cohen's $\kappa$ theo từng nhãn: `DAU` **0,9743**, `KT` **1,0000**, `SO` **0,9543**, `TACH` **0,9452**, `MAT` **0,9587** (6 dòng bất đồng đã được chốt đồng thuận trong `data/qa/adjudication.csv`).
  - Tần suất 5 nhãn lỗi sau khi chốt đồng thuận (`apply-labels`, 60 dòng VI + 40 dòng EN): `DAU`: **27**, `KT`: **58**, `SO`: **12**, `TACH`: **23**, `MAT`: **40**.

---

## 5. Giới hạn của bộ dữ liệu (cho `data.tex` / `conclusion.tex`)

1. **Nhiễu mô phỏng từ PDF số thay vì bản scan vật lý:** Đây là đánh đổi có chủ đích nhằm đảm bảo *ground truth* chính xác 100% đến từng chữ số cho metric bảo toàn số liệu; các đặc trưng lỗi OCR thực tế (mất dấu, nhầm `0/O`, `1/l`, tách/gộp từ) được kiểm chứng thông qua quy trình QA thủ công 100 dòng.
2. **Phép chia cấp dòng trong cùng 10 doanh nghiệp:** Tập `dev` và `test` không trùng `target` nhưng có thể chứa các dòng khác nhau từ cùng một doanh nghiệp; do đó không diễn giải kết quả như đánh giá tổng quát hóa sang doanh nghiệp chưa từng gặp.
3. **Đơn vị xử lý là dòng vật lý:** Vì trích xuất theo dòng vật lý trong PDF, nhiều `target` là một mảnh câu bị ngắt giữa chừng — đây là lý do quan trọng dẫn tới hiện tượng các mô hình GEC/chính tả câu hoàn chỉnh (như `CoEdIT-Large` và `vietnamese-correction-v2`) tự thêm dấu câu hoặc viết hoa đầu dòng gây sửa quá tay ở mức `light`.
4. **Phạm vi nội dung:** Pipeline loại trừ có chủ đích các bảng nhiều cột phức tạp để giữ tập trung vào dòng văn bản thuyết minh và dòng số liệu đơn giản theo phạm vi A3.
