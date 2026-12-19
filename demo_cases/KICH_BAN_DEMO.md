# Bộ ca demo FinOCRFix

Mọi kết quả ghi trong file này đã được chạy thử trên máy demo (RTX 4050, ngày 19/12/2026). Ca nào chưa chạy thử thì có ghi rõ.

## 0. Chuẩn bị

1. Chạy `.\demo\start.ps1` từ thư mục gốc repo. Script tự bật cả PaddleOCR worker, và **phải có Paddle**: không có Paddle thì ứng dụng lùi về RapidOCR, kết quả scan kém hơn (ảnh B02 chỉ còn 8/8 thay vì 14/14).
2. **Làm nóng cache** khoảng 30 phút trước buổi: trong Workbench, mở lần lượt `data\v3\pdf\ANV_2024_BCTC_VI.pdf` (trang `7-13`) và `demo_cases\04_anh_scan_ANV_trang11_B02.png`, rồi bấm Phân tích BCTC. Lần đầu mất khoảng 30 giây mỗi trang; các lần sau chỉ khoảng 0,4 giây. Cache nằm ở `demo\.sessions` và chỉ giữ 30 tài liệu gần nhất, nên không tải lên quá nhiều file khác sau bước này.
3. Trong Lab Mode, chạy ByT5 một lần để nạp mô hình.
4. Mở sẵn các tab: Workbench, Lab Mode (`/?mode=lab`) và `results\v3\local\real_trial\ANV_2024_BCTC_VI.html`.

| File | Dùng cho |
|---|---|
| `demo\fixtures\bctc-mini.pdf` | A1: PDF có sẵn chữ, B01 và B02 |
| `data\v3\pdf\ANV_2024_BCTC_VI.pdf` | A2, B5: BCTC scan thật 50 trang (trang 1 là trang số, các trang còn lại là scan) |
| `demo_cases\04_anh_scan_ANV_trang11_B02.png` | A3: ảnh scan đưa vào Workbench |
| `demo_cases\05_file_sai_dinh_dang.pdf` | A4: file lỗi |
| `demo_cases\01_dan_tieng_viet.txt` và `01_dap_an_tieng_viet.txt` | B1: dán văn bản dài tiếng Việt |
| `demo_cases\02_dan_tieng_anh.txt` và `02_dap_an_tieng_anh.txt` | B2: dán văn bản dài tiếng Anh |
| `demo_cases\03_anh_scan_ANV_trang4.png` | B4: ảnh scan đưa vào Lab Mode |
| `demo_cases\06_dan_ocr_that_vi.txt` và `06_dap_an_ocr_that_vi.txt` | 20 dòng OCR thật tiếng Việt, so sánh 3 mô hình (xem XEP_HANG_CA_DEMO.md) |
| `demo_cases\07_dan_ocr_that_en.txt` và `07_dap_an_ocr_that_en.txt` | 10 dòng OCR thật tiếng Anh |
| `demo_cases\08_anh_scan_HPG_trang3.png`, `09_anh_scan_HPG_trang5_kiem_toan.png` | Ảnh scan HPG cho Lab Mode |
| `data\v3\pdf\VJC_2022_BCTC_VI.pdf`, `HPG_2023_BCTC_VI.pdf` | BCTC thật tốt nhất cho Workbench |

---

## A. Workbench (Số hoá & Kiểm tra BCTC)

### A1. PDF có sẵn chữ: đủ các loại lỗi số (khoảng 4 phút, dùng một phần nếu thiếu giờ)

Tải `bctc-mini.pdf`, giữ chế độ **Local bảo mật**, bấm **Phân tích BCTC** → **28/28**, các ô xanh.

Lần lượt sửa các ô dưới đây ở tab **Bảng số liệu** (nhấp đúp, sửa, Enter), rồi xem tab **Kiểm tra & Reasoning**. Sau mỗi ca, bấm áp dụng đề xuất hoặc gõ lại số cũ.

| # | Loại lỗi | Ô và giá trị sửa | Kết quả | Câu nói |
|---|---|---|---|---|
| 1 ⭐ | Nhầm chữ số | Mã 110, Số cuối năm: `1.820.000.000` → `1.320.000.000` | 26/28; lệch +500 triệu và −500 triệu; "chữ số thứ 2 đọc nhầm 8→3", **nghiệm duy nhất** | "Chỉ có một cách sửa làm mọi phương trình khớp, nên hệ thống đề xuất, người dùng quyết định." |
| 2 | Mất ngoặc số âm | Mã 122, cuối năm: `(70.000.000)` → `70.000.000` | 27/28; "mất hoặc thừa dấu ngoặc số âm" | OCR hay làm mất dấu ngoặc của số âm. |
| 3 | Mất nhóm 000 | Mã 111, cuối năm: `820.000.000` → `820.000` | 27/28; "mất một nhóm 000" | |
| 4 | Lệch cân đối | Mã 440, cuối năm: `5.000.000.000` → `6.000.000.000` | Lệch cả `440 = 300 + 400` lẫn `270 = 440` (tài sản ≠ nguồn vốn); đề xuất 6→5 | |
| 5 | Hai lỗi cùng lúc | Mã 110 → `1.320.000.000` **và** mã 220 → `1.350.000.000` | 25/28, 3 phương trình lệch, mỗi lỗi có đề xuất riêng | |
| 6 ⭐ | **Nhập nhằng** | Trang 2 (B02), mã 21, Năm nay: `100.000.000` → `600.000.000` | Nhập nhằng = 1: "có 2 cách sửa một ô… **không tự đề xuất**" | "Khi có nhiều cách sửa, hệ thống không đoán mà để người kiểm tra." |
| 7 | Không có cách sửa | Mã 111, cuối năm: `820.000.000` → `720.000.000` | 27/28; "không có cách sửa một ô nào hợp lệ", cần đối chiếu bản gốc | 8→7 không phải kiểu đọc nhầm điển hình của OCR. |
| 8 | Gõ sai định dạng | Gõ `1.82O.000.000` (chữ O) | Bị từ chối: "không phải số hợp lệ" | |

Cuối cùng bấm **Xuất Excel** (dòng tổng có `=SUM`, ví dụ ô D18 là `=SUM(D14;D16)`), **Báo cáo HTML** và **Báo cáo PDF**.

### A2. PDF scan thật nhiều trang: ANV (khoảng 2 phút, cần làm nóng cache trước)

1. Tải `ANV_2024_BCTC_VI.pdf` (50 trang), ô trang nhập `7-13`, bấm **Phân tích BCTC**. Với cache sẵn thì xong trong khoảng 3 giây.
2. Kết quả: **74/77 đạt, 2 lệch, 1 nhập nhằng**.
   - **Nhập nhằng**: trang 7, `120 = 121 + 122 + 123`, lệch **2 đồng**. Có thể do báo cáo gốc làm tròn số; hệ thống không tự sửa.
   - **Lệch**: trang 10, `421 = 421a + 421b` (lệch 47,5 tỷ) và trang 12, B03 mã 30 năm trước (lệch 438 tỷ). Không có đề xuất, chỉ báo "cần đối chiếu tài liệu gốc". Bấm vào phương trình để xem ô đỏ trên trang scan.
   - Câu nói: "Thay vì soát 820 ô số, kiểm toán viên chỉ cần xem 3 chỗ."
3. **Tạo lỗi trên bảng scan thật**: trang 11 (B02), mã 25 "Chi phí bán hàng", cột Năm nay: `280.323.845.208` → `230.323.845.208` → hệ thống đưa ra **đề xuất duy nhất** khôi phục `280.323.845.208`. Bấm áp dụng để quay về 74/77.
4. Tab **Rà soát chữ**: ByT5 sửa tiêu đề cột `số minh` → `Số minh`. Ô số không đi qua mô hình.
5. Bấm **Xuất Excel** (lượt thử thật có 55 công thức `=SUM`).

### A3. Ảnh scan (PNG) trong Workbench

Tải hoặc dán (Ctrl+V) `04_anh_scan_ANV_trang11_B02.png` → **Phân tích BCTC** → **14/14** (B02). Lần đầu mất khoảng 33 giây, sau khi có cache thì tức thì.

### A4. File lỗi

- `05_file_sai_dinh_dang.pdf` → báo "Tệp không phải PDF hoặc ảnh đọc được." và giao diện không treo.
- File lớn hơn 100 MB (tạo bằng `fsutil file createnew %TEMP%\big.pdf 110000000`) → báo "Tệp lớn hơn 100 MB."

**Hybrid AI**: chưa demo được vì máy không có `OPENAI_API_KEY`. Nếu bị hỏi: chế độ này gọi LLM để gợi ý công thức cho bảng thuyết minh B09 và giải thích bằng lời; phép tính số vẫn do Python làm.

---

## B. Lab Mode (So sánh mô hình)

### B1 ⭐. Dán văn bản dài tiếng Việt: 13 dòng (khoảng 2 phút)

1. Chọn **Tiếng Việt**, mô hình **ByT5-base (lỗi OCR thật)**. Dán `01_dan_tieng_viet.txt` vào ô Văn bản OCR. Mở **Đánh giá với đáp án chuẩn** và dán `01_dap_an_tieng_viet.txt`. Bấm **Chạy so sánh**.
2. Kết quả: **12/13 dòng đúng hoàn toàn so với đáp án**. Có tổng cộng 19 chỉnh sửa:
   - **Dấu và chữ**: quán→quản, vói→với, chinh→chính, quà→quả, nghiẹp→nghiệp, sàn→sản, khoán→khoản, thú→thủ.
   - **Số, phải duyệt**: `2O24`, `4.95O`, `l2%`, `1.2O5`, `31/12/2O24`, `25.84O`, `2O%`.
   - **Đơn vị/viết tắt, phải duyệt riêng**: `ĐÔNG→ĐỒNG`, `dồng→đồng`.
   - **Giữ nguyên**: mã `B09-DN`, chữ viết tắt `TNDN`, và các dòng vốn đã đúng (dòng 7, 10, 12).
   - **Dòng 13 (lỗi OCR thật từ tập dev)**: `trạng nô 20Z&` → mô hình đoán **"trong năm 2025"**, trong khi đáp án là **2024**. Chỉnh sửa này **bị giữ chờ duyệt**.
3. Bấm **Chấp nhận tất cả an toàn**: chỉ các sửa dấu được nhận, số vẫn chờ duyệt.
4. Bấm **Xuất văn bản cuối** → khung đỏ "Các chỉnh sửa số sau đang chặn xuất kết quả".
5. Chấp nhận các sửa số đúng, **Từ chối** `2025`, rồi xuất được file.
6. Câu nói: "Mô hình sửa dấu rất tốt, nhưng ở dòng 13 nó đoán sai năm. Vì vậy mọi thay đổi chạm vào số phải do người duyệt."

### B2. Dán văn bản dài tiếng Anh: 8 dòng

Chọn **Tiếng Anh**, mô hình **ByT5-base**, dán `02_dan_tieng_anh.txt` và đáp án `02_dap_an_tieng_anh.txt` → **8/8 dòng đúng**. Có 10 chỉnh sửa: Managemeut, statemeitts, servlces, prevlous, assockates dre; các số `2O24`, `4,95O`, `l,205`, `25,84O` phải duyệt; mã `B09-DN` giữ nguyên.

### B3. Ví dụ có sẵn từ tập dev (lỗi OCR thật)

Mở **Ví dụ dev và phát lại kết quả** rồi chọn:
- **Lỗi số và dấu**: `20Z&` → mô hình đoán 2025 (sai, đúng là 2024) → chờ duyệt. Cùng thông điệp với dòng 13 ở B1.
- **Lỗi dấu và ký tự**: 7 chỉnh sửa, gần như đúng hết (vôi→với, rùi rộ→rủi ro, đính→định), nhưng **bỏ sót** "bất cận" (đúng phải là "bất cập") → người dùng vẫn cần đọc lại.
- **Dòng đã đúng**: giữ nguyên toàn bộ, kể cả dãy số 1400384433 → mô hình không sửa quá tay.

### B4 ⭐. Ảnh scan thật và so sánh 2 mô hình (khoảng 2 phút)

1. Bấm **Tải ảnh / PDF**, chọn `03_anh_scan_ANV_trang4.png`, bấm **Chạy OCR** → 45 dòng trong khoảng 12 giây.
2. Chọn **2 mô hình**: ByT5-base và ByT5-base (lỗi OCR thật), bấm **Chạy so sánh** (khoảng 15 giây).
3. Những chỗ nên chỉ ra:
   - **ByT5 gốc làm hỏng tên riêng**: `Ông Doãn Tới` → `Doan`, `Ống` → `Ổng`. Bản fine-tune giữ đúng `Doãn`, `Ông`.
   - **ByT5 gốc tự bịa số**: `năm 36` → `năm 2024`, `năm 202` → `năm 2024`. Bản fine-tune **không đụng vào số**.
   - Bản fine-tune có 16 đề xuất: quán→quản, rúi→rủi, Bảo→Báo; `ĐÔNG→ĐỒNG` và `A8C→ABC` phải duyệt riêng.
   - Cột **Độ tin cậy OCR**: ví dụ `Til` có OCR thấp nhất khoảng 35 → mô hình sửa thành "Tiền".
   - Bấm vào một dòng → ảnh khoanh đúng vị trí dòng đó để đối chiếu.
   - **Mô hình cũng sai**: `sai sót trọng` → `trong` (đúng là "trọng yếu", vì chữ "yếu" nằm ở dòng sau). Đây là lý do có bước duyệt.

### B5. PDF scan và khoanh vùng

Tải `ANV_2024_BCTC_VI.pdf`, chuyển đến trang 4, bấm **Khoanh vùng** để chọn một đoạn, rồi **Chạy OCR** → chỉ đọc vùng đã chọn, tọa độ vẫn theo trang. *(Luồng này đã qua kiểm thử e2e "cropped PDF OCR"; tôi chưa thử bằng tay với file ANV.)*

### B6. Dự phòng: tắt backend

**Ví dụ dev và phát lại kết quả** → **Duyệt số trong mẫu phát lại** → "Phát lại kết quả đã lưu · không chạy mô hình". Vẫn chấp nhận/từ chối được. Nói rõ "đây là kết quả đã lưu".

---

## C. Đừng demo, nhưng cần biết để trả lời

| Tình huống | Điều xảy ra | Cách giải thích |
|---|---|---|
| Sửa ô mã 310 trong `bctc-mini.pdf` | Vẫn 28/28, không phát hiện | Mã 310 không nằm trong phương trình nào (trên PDF không có viền). Hệ thống chỉ kiểm tra được ô có trong công thức kế toán. |
| Mã 120 đầu năm `200.000.000` → `700.000.000` | Hệ thống đề xuất sửa **mã 121** (250→750), không phải mã 120 | Đề xuất chỉ dựa trên một phương trình, nên có thể trỏ sai ô; phương trình 100 vẫn lệch là dấu hiệu. Đây là lý do người dùng quyết định. |
| Dán câu mất dấu hoàn toàn "Doanh thu thuan nam…" | Mô hình viết hoa sai thành "Thuan Nam" | Mô hình được huấn luyện cho lỗi OCR, không phải gõ không dấu. |
| Trang 1 của ANV (trang số có chữ ký điện tử) | OCR đọc vùng chữ ký rất rối | Không dùng trang này. |
| Paddle không chạy | Workbench lùi về RapidOCR, kết quả kém hơn | Kiểm tra http://127.0.0.1:8010/health trước buổi. |
| Tốc độ OCR scan | Máy demo mất khoảng 30 giây/trang (Paddle chạy CPU); slide ghi 7–12 giây/trang là đo trên GPU T4 | Vì vậy demo dùng cache hoặc báo cáo đã xuất. |

## E. Thêm ca demo và bảng xếp hạng

Danh sách xếp hạng đầy đủ nằm trong [XEP_HANG_CA_DEMO.md](XEP_HANG_CA_DEMO.md): 9 BCTC thật nên mở cho Workbench (đứng đầu là VJC 2022, đạt 77/77), 14 tình huống sửa ô và 11 ca Lab. Trong đó có ca so sánh 3 mô hình trên 20 dòng OCR thật.

## D. Gợi ý ghép kịch bản

- **3 phút** (theo message): A1 ca 1 → B1 (bước 1–4) → mở Audit Report HTML của ANV.
- **6–8 phút**: A1 ca 1 và 6 → A2 (bước 1–3) → B1 → B4.
- **Đầy đủ khoảng 15 phút**: A1 → A2 → A3 → B1 → B2 → B3 → B4 → B6.
