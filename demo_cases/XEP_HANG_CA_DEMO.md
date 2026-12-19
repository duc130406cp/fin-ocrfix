# Xếp hạng ca demo: Workbench và Lab Mode

Tất cả đã được chạy thử trên máy demo (RTX 4050) ngày 19/12/2026. Đã thử tổng cộng 33 bản BCTC thật trong danh sách nguồn của nhóm (`data/v3/sources_v3.csv`, tải từ Vietstock), chọn ra 12 bản dưới đây. Chạy với `.\demo\start.ps1` bật cả PaddleOCR. Mỗi danh sách xếp từ tốt nhất xuống. ⭐ là ca nên chọn khi ít thời gian. Cách bấm chi tiết của các ca A1–A4 và B1–B6 nằm trong [KICH_BAN_DEMO.md](KICH_BAN_DEMO.md).

**Cache:** các tài liệu dưới đây đã được phân tích sẵn trong `demo\.sessions`, nên mở lại gần như tức thì (bản scan nếu chạy lại từ đầu mất khoảng 25–30 giây/trang). Cache chỉ giữ 30 tài liệu gần nhất: hiện có 17 tài liệu, nên **trước buổi demo không tải lên quá khoảng 13 tài liệu mới**, nếu không các bản cũ nhất sẽ bị xoá khỏi cache.

## Truy cập nhanh

**Ứng dụng** (chạy `.\demo\start.ps1` từ thư mục gốc repo trước):
- [Workbench: Số hoá & Kiểm tra BCTC](http://localhost:3000)
- [Lab Mode: So sánh mô hình](http://localhost:3000/?mode=lab)
- Kiểm tra máy chủ: [backend](http://127.0.0.1:8000/api/health) · [PaddleOCR](http://127.0.0.1:8010/health) (phải trả `"status":"ok"`)
- Báo cáo đã xuất sẵn, dùng khi không kịp chạy: [ANV_2024_BCTC_VI.html](ANV_2024_BCTC_VI.html) · [ANV_2024_BCTC_VI.xlsx](ANV_2024_BCTC_VI.xlsx)

**File cho Workbench**

| File | Nhập ô Trang | Kết quả |
|---|---|---|
| ⭐ [VJC_2022_BCTC_VI.pdf](VJC_2022_BCTC_VI.pdf) | `8-13` | 77/77 |
| ⭐ [HPG_2025_BCTC_VI.pdf](HPG_2025_BCTC_VI.pdf) | `7-12` | 77/77 |
| [PPC_2024_BCTC_VI.pdf](PPC_2024_BCTC_VI.pdf) | `9-13` | 68/68 |
| ⭐ [HPG_2023_BCTC_VI.pdf](HPG_2023_BCTC_VI.pdf) | `7-14` | 76/77 |
| ⭐ [bctc-mini.pdf](bctc-mini.pdf) | (để trống) | 28/28 |
| [VRE_2024_BCTC_VI.pdf](VRE_2024_BCTC_VI.pdf) | `7-13` | 71/73 |
| [PNJ_2024_BCTC_VI.pdf](PNJ_2024_BCTC_VI.pdf) | `7-11` | 69/71 |
| [TRA_2024_BCTC_VI.pdf](TRA_2024_BCTC_VI.pdf) | `8-13` | 61/63 |
| [SAB_2025_BCTC_VI.pdf](SAB_2025_BCTC_VI.pdf) | `8-14` | 61/63 |
| [ANV_2024_BCTC_VI.pdf](ANV_2024_BCTC_VI.pdf) | `7-13` | 74/77 |
| [POW_2024_BCTC_VI.pdf](POW_2024_BCTC_VI.pdf) | `9-13` | 62/65 |
| ⭐ [FPT_2024_BCTC_VI.pdf](FPT_2024_BCTC_VI.pdf) | `9-15` | 65/71 (lỗi OCR thật) |
| [04_anh_scan_ANV_trang11_B02.png](04_anh_scan_ANV_trang11_B02.png) | (ảnh) | 14/14 |
| [05_file_sai_dinh_dang.pdf](05_file_sai_dinh_dang.pdf) | | báo lỗi |

**File cho Lab Mode** (mở file .txt, Ctrl+A, Ctrl+C rồi dán vào ứng dụng)

| Dán vào ô Văn bản OCR | Dán vào ô Đáp án chuẩn | Ghi chú |
|---|---|---|
| ⭐ [06_dan_ocr_that_vi.txt](06_dan_ocr_that_vi.txt) | [06_dap_an_ocr_that_vi.txt](06_dap_an_ocr_that_vi.txt) | 20 dòng OCR thật, so sánh 3 mô hình |
| [01_dan_tieng_viet.txt](01_dan_tieng_viet.txt) | [01_dap_an_tieng_viet.txt](01_dap_an_tieng_viet.txt) | 13 dòng, có bẫy năm 2025 |
| [07_dan_ocr_that_en.txt](07_dan_ocr_that_en.txt) | [07_dap_an_ocr_that_en.txt](07_dap_an_ocr_that_en.txt) | 10 dòng OCR thật tiếng Anh |
| [02_dan_tieng_anh.txt](02_dan_tieng_anh.txt) | [02_dap_an_tieng_anh.txt](02_dap_an_tieng_anh.txt) | 8 dòng tiếng Anh |

| Ảnh cho Lab (bấm Tải ảnh / PDF) | Ghi chú |
|---|---|
| ⭐ [10_anh_scan_TRA_trang5.png](10_anh_scan_TRA_trang5.png) | So sánh 2 ByT5 (tài liệu heldout) |
| ⭐ [08_anh_scan_HPG_trang3.png](08_anh_scan_HPG_trang3.png) | Báo cáo Ban Giám đốc; cũng dùng để so sánh 2 ByT5 |
| [03_anh_scan_ANV_trang4.png](03_anh_scan_ANV_trang4.png) | So sánh 2 ByT5 (ANV thuộc tập train, xem cột Tập) |
| [09_anh_scan_HPG_trang5_kiem_toan.png](09_anh_scan_HPG_trang5_kiem_toan.png) | Báo cáo kiểm toán, có đề xuất sai để từ chối |

---

## 1. Workbench (Số hoá & Kiểm tra BCTC)

### 1a. Tài liệu nên mở, xếp theo độ tin cậy

Mọi file nằm ngay trong `demo_cases\`. Nhập dải trang vào ô **Trang** rồi bấm **Phân tích BCTC**.

Cột **Tập** cho biết tài liệu thuộc tập nào khi nhóm chia dữ liệu. `test` và `heldout` là tài liệu giữ riêng để kiểm tra, an toàn tuyệt đối khi bị hỏi về rò rỉ dữ liệu. `train` thì không có trang scan nào được dùng để huấn luyện, và điểm kiểm tra đều do luật kế toán tính, nhưng nếu muốn sạch tuyệt đối thì nên ưu tiên `test` và `heldout`.

| Hạng | File | Trang | Kết quả | Loại | Tập | Vì sao chọn |
|---|---|---|---|---|---|---|
| ⭐ 1 | `VJC_2022_BCTC_VI.pdf` (Vietjet) | `8-13` | **77/77 (100%)** | PDF có chữ | test | Toàn bộ B01+B02+B03 khớp, xong trong **0,3 giây** kể cả khi mất cache. Ca an toàn nhất. |
| ⭐ 2 | `HPG_2025_BCTC_VI.pdf` (Hòa Phát 2025) | `7-12` | **77/77 (100%)** | Scan | heldout | **Bản scan thật khớp 100%.** Cố ý sửa ô vẫn cho đề xuất duy nhất (mục 1b). |
| 3 | `PPC_2024_BCTC_VI.pdf` (Nhiệt điện Phả Lại) | `9-13` | **68/68 (100%)** | Scan | train | Scan khớp 100%, ngành điện. |
| ⭐ 4 | `HPG_2023_BCTC_VI.pdf` (Hòa Phát 2023) | `7-14` | 76/77 (98,7%) | Scan | heldout | Làm được đủ các kiểu lỗi cố ý (mục 1b). |
| ⭐ 5 | `bctc-mini.pdf` | (để trống) | **28/28** | PDF có chữ | mẫu tự tạo | Có đủ 8 kiểu lỗi, kể cả **nhập nhằng** (ca A1 trong kịch bản). |
| 6 | `VRE_2024_BCTC_VI.pdf` (Vincom Retail) | `7-13` | 71/73 (97,3%) | Scan | train | 2 lệch ở trang 8 (`200` và `220`) bù trừ nhau đúng 412.950 đồng, cho thấy một ô con bị đọc sai. |
| 7 | `PNJ_2024_BCTC_VI.pdf` | `7-11` | 69/71 (97,2%) | Scan | heldout | Ngắn, 5 trang. 2 lệch ở B03 mã 40. |
| 8 | `TRA_2024_BCTC_VI.pdf` (Traphaco) | `8-13` | 61/63 (96,8%) | Scan | heldout | Ngành dược; 2 lệch ở B03 mã 30. |
| 9 | `SAB_2025_BCTC_VI.pdf` (Sabeco) | `8-14` | 61/63 (96,8%) | Scan | test | 2 lệch ở B03 mã 08. Lần đầu mất khoảng 95 giây vì vài trang chưa có cache. |
| 10 | `ANV_2024_BCTC_VI.pdf` (Nam Việt) | `7-13` | 74/77 (96,1%) | Scan | train | Có 1 ca **nhập nhằng 2 đồng** (làm tròn trong báo cáo gốc); cố ý sửa mã 25 trang 11 cho đề xuất duy nhất (ca A2). |
| 11 | `POW_2024_BCTC_VI.pdf` (PV Power) | `9-13` | 62/65 (95,4%) | Scan | train | Có 1 lệch chỉ **19 đồng** ở B03 mã 40 (làm tròn); có lệch chéo B02.50 ≠ B03.01. |
| ⭐ 12 | `FPT_2024_BCTC_VI.pdf` | `9-15` | 65/71 → **67/71** | Scan | heldout | **Lỗi OCR thật bị bắt**: trang 13, mã 10, cột năm trước đọc thành `752.617.900.827.385`. Nhấp đúp sửa thành `52.617.900.827.385` thì từ 65/71 lên 67/71. |

**Đã thử nhưng loại, file đã xoá:** PVD_2023 (71/76), MWG_2024 (49/55), VCS_2024 (55/64), HPG_2022 (61/71), PNJ_2023 (43/49), PNJ_2025 (19/22), VJC_2023 (24/30), TRA_2023 (34/44), NLG_2024 (34/47), DHG_2024 (33/43), VNM_2024 (25/31), FRT_2024 (18/24). Với VHC, PTB, HAH, GIL, NT2, QNS_2023, FPT_2023, DMC_2023, CTD_2023 và BMP_2024, hệ thống không tìm được trang B01–B03; CTD_2024 không tải được.

### 1b. Tình huống nên trình diễn, xếp theo sức thuyết phục

Sửa ô ở tab **Bảng số liệu** (nhấp đúp, gõ giá trị sai, Enter), rồi xem tab **Kiểm tra & Reasoning**. Sau mỗi ca, bấm áp dụng đề xuất hoặc gõ lại giá trị gốc. Tất cả đã được kiểm tra, và sau khi khôi phục thì điểm quay lại như ban đầu.

| Hạng | Tình huống | Tài liệu, trang, ô | Gõ giá trị sai | Kết quả | Câu nói |
|---|---|---|---|---|---|
| ⭐ 1 | **Lỗ thành lãi vì mất ngoặc** | VJC, trang 11 (B02), mã **50** "Tổng lỗ trước thuế", Năm nay `(2.648.658.910.470)` | `2.648.658.910.470` | 74/77. Lệch `50 = 30 + 40`, `60 = 50 − 51 − 52` **và đối chiếu chéo B02.50 = B03.01**. Cả 3 cùng đề xuất đặt lại ngoặc. | "Chỉ mất một cặp ngoặc là khoản lỗ 2.649 tỷ biến thành lãi. Ba phương trình cùng báo lệch." |
| ⭐ 2 | **Đối chiếu chéo giữa các báo cáo** | VJC, trang 8 (B01), mã **110** "Tiền và tương đương tiền", `1.858.261.735.520` | `7.858.261.735.520` | 74/77. Lệch `100`, `110` và **B01.110 = B03.70**. Đề xuất duy nhất 7→1. | "Hệ thống đối chiếu cả giữa bảng cân đối và lưu chuyển tiền tệ." |
| ⭐ 3 | **Lỗi OCR thật** (không phải cố ý) | FPT, trang 13, mã 10, Năm trước | (đã sai sẵn) `752.617.900.827.385` | 2 phương trình lệch ±700.000 tỷ, **không có đề xuất** vì thừa chữ số không thuộc các kiểu lỗi bộ giải đoán | "Đường kẻ bảng bị đọc thành số 7, làm doanh thu phóng đại 14 lần. Nếu không kiểm tra kế toán thì không ai biết." |
| 4 | Nhầm chữ số trên bản scan khớp 100% | HPG **2025**, trang 7, mã **110**, `8.300.890.304.205` | `6.300.890.304.205` | Từ 77/77 xuống 74/77. Lệch `100`, `110` và **B01.110 = B03.70**. Đề xuất duy nhất 6→8. | "Ngay cả trên bản scan, một chữ số sai cũng bị bắt." |
| 4b | Như trên, với HPG 2023 | HPG 2023, trang 7, mã **110**, `12.252.001.160.884` | `72.252.001.160.884` | 73/77. Lệch 4 phương trình, có cả **B01.110 = B03.70**. Đề xuất duy nhất. | |
| 5 | Tổng tài sản ≠ tổng nguồn vốn | VJC, trang 9, mã **270**, `68.036.964.433.312` | `88.036.964.433.312` | 75/77. Lệch `270 = 100 + 200` và `270 = 440`. Đề xuất duy nhất 8→6. | "Tài sản phải bằng nguồn vốn." |
| 6 | Hai lỗi cùng lúc | HPG, trang 11 mã **01** `120.355.231.616.139` **và** trang 7 mã **131** `5.999.539.831.497` | `720.355.231.616.139` và `3.999.539.831.497` | 74/77. Mỗi lỗi có đề xuất riêng ở đúng ô. | |
| 7 | Mất ngoặc trên bản scan | HPG, trang 13 (B03), mã **21**, `(17.373.946.475.964)` | `17.373.946.475.964` | 75/77. Đề xuất đặt lại ngoặc. | |
| 8 | Mất nhóm 000 | HPG, trang 8, mã **250**, `40.000.000.000` | `40.000.000` | 74/77. Hai phương trình cùng đề xuất `40.000.000.000`. | |
| 9 | **Nhập nhằng**: hệ thống không đoán | bctc-mini, trang 2, mã 21 Năm nay `100.000.000` | `600.000.000` | Nhập nhằng = 1, không tự đề xuất | "Có nhiều cách sửa thì để người kiểm tra quyết định." |
| 10 | Không có cách sửa | HPG, trang 11, mã **22**, `5.191.511.844.389` | `5.191.511.844` (mất nhóm cuối) | 75/77, chỉ báo "cần đối chiếu tài liệu gốc" | Hệ thống không bịa ra số. |
| 11 | Ô khác cũng cho đề xuất duy nhất | VJC: mã 130 `29.7…`→`20.7…`, 300 `53.1…`→`33.1…`, 400 `14.8…`→`74.8…`, B03 mã 60 `1.868…`→`7.868…`. HPG 2023: mã 140, 270, 300, 440, B02 mã 50, 60. HPG 2025: mã 270 trang 8 `257.8…`→`237.8…`, B02 mã 01 trang 10 `158.3…`→`758.3…`, B02 mã 50 `18.04…`→`78.04…` (lệch cả B02.50 = B03.01). Các chữ số đầu đổi kiểu 1↔7, 3↔8, 6↔8 | | Đề xuất duy nhất, trả đúng giá trị gốc | Dùng khi bị hỏi "thử ô khác xem". |
| 12 | Gõ chữ vào ô số | Bất kỳ ô số, ví dụ `1.82O.000.000` | | Bị từ chối "không phải số hợp lệ" | |
| 13 | Ảnh PNG đưa vào Workbench | `demo_cases\04_anh_scan_ANV_trang11_B02.png` | | 14/14 | Workbench nhận cả ảnh chụp. |
| 14 | File lỗi | `demo_cases\05_file_sai_dinh_dang.pdf`; file lớn hơn 100 MB | | Báo lỗi rõ ràng, giao diện không treo | |

Sau phần sửa ô: bấm **Xuất Excel** (dòng tổng có công thức `=SUM`), **Báo cáo HTML** và **Báo cáo PDF**.

---

## 2. Lab Mode (So sánh mô hình)

### 2a. Tình huống, xếp theo sức thuyết phục

| Hạng | Ca | Đầu vào | Mô hình | Kết quả | Điểm cần nói |
|---|---|---|---|---|---|
| ⭐ 1 | **So sánh 3 mô hình trên lỗi OCR thật** | Dán `06_dan_ocr_that_vi.txt` (20 dòng); đáp án `06_dap_an_ocr_that_vi.txt` | Tick **ByT5-base (lỗi OCR thật)**, **ByT5-base** và **BARTpho sửa chính tả (bản nhỏ)** | Đúng hoàn toàn: **ByT5 OCR thật 20/20**, ByT5 gốc 16/20, BARTpho 7/20. Mất khoảng 15 giây. | 20 dòng OCR thật lấy từ 6 BCTC scan **không dùng khi huấn luyện** (ACB, EIB, NVL, PDR, KHG, RAL). ByT5 gốc biến rác OCR thành dấu "•"; BARTpho sinh ra "Vợi ngày 3]", "THÓ NĂM". Đây là bằng chứng việc fine-tune trên lỗi OCR thật có tác dụng. |
| ⭐ 2 | Duyệt số và chặn xuất | Cùng ca 1, chỉ tick ByT5 OCR thật | | Các sửa chờ duyệt riêng: **số** `3]`→`31`, `§8.160.121.067`→`88.160.121.067`; **đơn vị** `tỳ`→`tỷ`; chữ in hoa `TÔNG NỢ PHẢI TRÀ`→`TỔNG NỢ PHẢI TRẢ`, `KÉT`→`KẾT` | "Kể cả khi mô hình sửa đúng, mọi thay đổi chạm vào số và đơn vị vẫn phải do người duyệt." |
| ⭐ 3 | Ảnh scan và so sánh 2 ByT5 | `10_anh_scan_TRA_trang5.png` (38 dòng) hoặc `08_anh_scan_HPG_trang3.png` (33 dòng); cả hai thuộc tập heldout | ByT5-base và ByT5 OCR thật | **ByT5 gốc bịa chữ từ ký tự rác đầu dòng**: `p thực hiện` → "**phục** thực hiện", `d nêu rõ` → "**do** nêu rõ" (TRA); `o thực hiện` → "**tạo** thực hiện" (HPG), và bỏ sót `bắt kỳ`. Bản fine-tune xoá ký tự rác và sửa `bắt kỳ`→`bất kỳ`, `ĐÓC`→`ĐỐC`, `ké`→`kế` | Bấm một dòng thì ảnh khoanh đúng vị trí dòng đó. |
| 3b | Như trên, ảnh ANV | `03_anh_scan_ANV_trang4.png` (ca B4) | ByT5-base và ByT5 OCR thật | ByT5 gốc làm hỏng tên riêng (Doãn→Doan) và bịa số (năm 36→2024); bản fine-tune không mắc lỗi đó | Câu chuyện mạnh hơn, nhưng ANV thuộc tập train. |
| 4 | Bẫy năm 2025 | `01_dan_tieng_viet.txt` + đáp án (ca B1) | ByT5 OCR thật | 12/13; dòng 13 `20Z&` bị đoán thành 2025 (đúng là 2024) → giữ chờ duyệt, chặn xuất | Cho thấy vì sao cần duyệt số. |
| 5 | Ảnh scan HPG, báo cáo Ban Giám đốc | `08_anh_scan_HPG_trang3.png` → Chạy OCR (33 dòng, khoảng 7 giây) | ByT5 OCR thật | 9 đề xuất, đa số đúng: `chinh`→`chỉnh`, `chuyền`→`chuyển`, `kể`→`kế`, `đề`→`để`, `cấu`→`cầu` | Trang chữ sạch, dễ đọc trên màn chiếu. |
| 6 | Tiếng Anh, lỗi OCR thật | Dán `07_dan_ocr_that_en.txt` (10 dòng) + `07_dap_an_ocr_that_en.txt` | Tiếng Anh, ByT5 OCR thật | **10/10**: `bp gustoraers`→`by customers`, `balanoe`→`balance`, `YND`→`VND` (đơn vị, duyệt riêng), `iri`→`in` | |
| 7 | Từ chối đề xuất sai | `09_anh_scan_HPG_trang5_kiem_toan.png` (báo cáo kiểm toán KPMG song ngữ) | ByT5 OCR thật | Đúng: `guarantoe`→`guarantee`, `địch`→`đích`. Sai: `A`→`In` (OCR chỉ 12 điểm tin cậy) | Từ chối đề xuất sai ngay trên giao diện. |
| 8 | Tiếng Anh tổng hợp | `02_dan_tieng_anh.txt` + đáp án (ca B2) | ByT5 | 8/8 | |
| 9 | Ví dụ có sẵn từ tập dev | Mục "Ví dụ dev…" (ca B3) | | "Dòng đã đúng" được giữ nguyên; ví dụ "Lỗi dấu và ký tự" bỏ sót "bất cận" | Mô hình không sửa quá tay, nhưng cũng có thể bỏ sót. |
| 10 | Khoanh vùng PDF | `ANV_2024_BCTC_VI.pdf` trang 4 (ca B5) | | Chỉ OCR vùng đã chọn | Chưa thử bằng tay. |
| 11 | Phát lại khi mất backend | Ca B6 | | Chạy được không cần mô hình | Dự phòng. |

### 2b. Mô hình nào tick được

| Mô hình | Trạng thái | Tốc độ trên máy demo | Khuyên dùng |
|---|---|---|---|
| ByT5-base (lỗi OCR thật) | Đã tải | 20 dòng trong khoảng 7 giây | ⭐ Luôn dùng |
| ByT5-base | Đã tải | Tương tự | Để so sánh |
| BARTpho sửa chính tả (bản nhỏ) | Đã tải | 3 dòng trong 4 giây | Để so sánh (cho thấy mô hình chưa fine-tune yếu hơn) |
| Qwen3.5-0.8B | Đã tải | **Khoảng 10 giây/dòng** | Chỉ dùng với **5 dòng trở xuống**. 20 dòng sẽ quá 5 phút và giao diện báo "Chưa kết nối được máy chủ mô hình". |
| BARTpho sửa chính tả (bản lớn, `bmd1905`) | **Tải dở, đang kẹt** | — | **Không tick.** Danh sách vẫn ghi "đã tải" nhưng file trọng số chưa có, nên giao diện sẽ báo lỗi kết nối. |
| Qwen3.5-2B, CoEdIT | Chưa tải hoặc quá nặng cho 6 GB VRAM | — | Không tick |

Nếu lỡ tick mô hình chậm: chờ khoảng 2 phút để backend chạy xong hàng đợi rồi chạy lại. Không cần khởi động lại.

**Đã thử trong Lab:** các trang chữ của HPG 2023 (trang 2–5 và 16), TRA 2024 (trang 3–5), PNJ 2024 (trang 3, 4, 15) và FPT 2024 (trang 4, 5, 20). Trang bảng như HPG trang 17 thì OCR ra toàn ký tự rác, nên Lab chỉ dùng cho trang chữ. **Không nên dùng trong Lab:** ảnh trang của PNJ và FPT. OCR đọc lẫn ký tự rác ở lề trái (F, r, L) và dính cột, làm ra hàng chục đề xuất vô nghĩa.
