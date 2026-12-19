# Ca demo FinOCRFix

**Chuẩn bị:** chạy `.\demo\start.ps1` từ thư mục gốc repo, mở [Workbench](http://localhost:3000) và [Lab Mode](http://localhost:3000/?mode=lab). Kiểm tra [PaddleOCR](http://127.0.0.1:8010/health) trả `"status":"ok"`. Mọi file nằm ngay trong thư mục này. Cách bấm chi tiết: [KICH_BAN_DEMO.md](KICH_BAN_DEMO.md).

## 1. Ca outstanding: hơn bản gốc ở đâu

| # | So với | Làm gì | Bản gốc | Bản của nhóm |
|---|---|---|---|---|
| 1 | Chỉ dùng luật | Chạy [so_sanh_voi_luat.py](so_sanh_voi_luat.py)* với file [06](06_dan_ocr_that_vi.txt), rồi dán file 06 vào Lab | 3/20 dòng đúng, làm hỏng "Rạng Đông" thành "Rộng Đông" | **20/20** |
| 2 | Mô hình chưa tinh chỉnh | Lab: dán [06](06_dan_ocr_that_vi.txt) + [đáp án](06_dap_an_ocr_that_vi.txt), tick 3 mô hình | ByT5 gốc 16/20, BARTpho 7/20 | **20/20** |
| 3 | Mô hình chưa tinh chỉnh | Lab: tải [ảnh TRA](10_anh_scan_TRA_trang5.png), tick 2 ByT5 | Bịa chữ: "**phục** thực hiện", "**do** nêu rõ" | Không bịa, sửa `bắt kỳ` → `bất kỳ` |
| 4 | Bản cũ v2 | Workbench: [VJC](VJC_2022_BCTC_VI.pdf) trang `8-13`, trang 11 mã 50, xoá ngoặc của `(2.648.658.910.470)` | Lỗ 2.649 tỷ thành lãi, không phát hiện | Lệch 3 phương trình, đề xuất đặt lại ngoặc |
| 5 | Bản cũ v2 | Workbench: [FPT](FPT_2024_BCTC_VI.pdf) trang `9-15`, xem trang 13 mã 10 | Để lọt lỗi OCR thật `752.617…` (doanh thu phóng đại 14 lần) | Báo 2 phương trình lệch (`10 = 01 − 02` và `20 = 10 − 11`); ô mã 10 có mặt ở cả hai nên dễ khoanh ra. Sửa tay thì 65/71 lên 67/71 |
| 6 | Bản cũ v2 | Workbench: [HPG 2025](HPG_2025_BCTC_VI.pdf) trang `7-12` | Không dựng được bảng | Scan **77/77**; xuất Excel có công thức `=SUM` (đã kiểm tra file xuất của ANV và bctc-mini) |

\* Lệnh: `.venv\Scripts\python.exe demo_cases\so_sanh_voi_luat.py demo_cases\06_dan_ocr_that_vi.txt demo_cases\06_dap_an_ocr_that_vi.txt vi`. Số chính thức trên tập test B (tiếng Việt, nhiễu nặng): lỗi ký tự 12,4% → luật 10,4%, ByT5-base v2 6,4% (con số của bản ByT5 trước khi tinh chỉnh thêm trên lỗi OCR thật).

## 2. Workbench: file nên mở

| File | Trang | Kết quả | Tập |
|---|---|---|---|
| ⭐ [VJC_2022](VJC_2022_BCTC_VI.pdf) | `8-13` | 77/77, PDF có chữ, 0,3 giây | test |
| ⭐ [HPG_2025](HPG_2025_BCTC_VI.pdf) | `7-12` | 77/77, scan | heldout |
| [HPG_2023](HPG_2023_BCTC_VI.pdf) | `7-14` | 76/77, scan | heldout |
| [bctc-mini](bctc-mini.pdf) | để trống | 28/28, có đủ 8 kiểu lỗi (ca A1) | mẫu |
| [FPT_2024](FPT_2024_BCTC_VI.pdf) | `9-15` | 65/71, có lỗi OCR thật | heldout |
| Dự phòng | | [PPC_2024](PPC_2024_BCTC_VI.pdf) `9-13` 68/68 · [PNJ_2024](PNJ_2024_BCTC_VI.pdf) `7-11` 69/71 · [TRA_2024](TRA_2024_BCTC_VI.pdf) `8-13` 61/63 · [SAB_2025](SAB_2025_BCTC_VI.pdf) `8-14` 61/63 · [VRE_2024](VRE_2024_BCTC_VI.pdf) `7-13` 71/73 · [ANV_2024](ANV_2024_BCTC_VI.pdf) `7-13` 74/77 · [POW_2024](POW_2024_BCTC_VI.pdf) `9-13` 62/65 | |

Báo cáo xuất sẵn khi không kịp chạy: [ANV_2024_BCTC_VI.html](ANV_2024_BCTC_VI.html), [ANV_2024_BCTC_VI.xlsx](ANV_2024_BCTC_VI.xlsx).

## 3. Workbench: sửa ô để thử

Nhấp đúp vào ô ở tab **Bảng số liệu**, gõ giá trị sai, Enter, rồi xem tab **Kiểm tra & Reasoning**. Làm xong thì bấm áp dụng đề xuất, hoặc gõ lại giá trị cũ nếu không có đề xuất.

| Tình huống | Ô | Gõ | Kết quả |
|---|---|---|---|
| Lỗ thành lãi | VJC trang 11, mã 50 | `2.648.658.910.470` | 3 phương trình lệch, đề xuất đặt lại ngoặc |
| Đối chiếu chéo B01 với B03 | VJC trang 8, mã 110 | `7.858.261.735.520` | Lệch cả B01.110 = B03.70, đề xuất duy nhất |
| Nhầm chữ số trên bản scan | HPG 2025 trang 7, mã 110 | `6.300.890.304.205` | 77/77 xuống 74/77, đề xuất duy nhất |
| Tài sản ≠ nguồn vốn | VJC trang 9, mã 270 | `88.036.964.433.312` | Lệch 270 = 440 |
| Mất nhóm 000 | HPG 2023 trang 8, mã 250 | `40.000.000` | Đề xuất `40.000.000.000` |
| Nhập nhằng, không đoán | bctc-mini trang 2, mã 21 Năm nay | `600.000.000` | Không tự đề xuất, để người kiểm tra |
| Không có cách sửa | HPG 2023 trang 11, mã 22 | `5.191.511.844` | Chỉ báo "cần đối chiếu", không bịa số |

## 4. Lab Mode

| Ca | Đầu vào | Kết quả |
|---|---|---|
| ⭐ So sánh 3 mô hình | Dán [06](06_dan_ocr_that_vi.txt) + [đáp án](06_dap_an_ocr_that_vi.txt) | 20/20, 16/20, 7/20, khoảng 15 giây |
| ⭐ Duyệt số, chặn xuất | Cùng file 06 | `3]`→`31`, `§8`→`88`, `tỳ`→`tỷ` phải chờ duyệt riêng |
| ⭐ Ảnh scan | [TRA trang 5](10_anh_scan_TRA_trang5.png) hoặc [HPG trang 3](08_anh_scan_HPG_trang3.png) | Xem ca outstanding 3 |
| Bẫy năm | Dán [01](01_dan_tieng_viet.txt) + [đáp án](01_dap_an_tieng_viet.txt) | Mô hình đoán sai 2025 → bị giữ chờ duyệt |
| Tiếng Anh | Dán [07](07_dan_ocr_that_en.txt) + [đáp án](07_dap_an_ocr_that_en.txt) | 10/10, `YND` → `VND` |
| Từ chối đề xuất sai | [Ảnh HPG trang 5](09_anh_scan_HPG_trang5_kiem_toan.png) | `A` → `In` là đề xuất sai, bấm Từ chối |

Ảnh dự phòng: [ANV trang 4](03_anh_scan_ANV_trang4.png) (ByT5 gốc đổi "Doãn" thành "Doan"), [8 dòng tiếng Anh](02_dan_tieng_anh.txt) + [đáp án](02_dap_an_tieng_anh.txt). Workbench nhận cả ảnh ([B02](04_anh_scan_ANV_trang11_B02.png), 14/14) và báo lỗi khi gặp [file sai định dạng](05_file_sai_dinh_dang.pdf).

## Lưu ý

- **Mô hình trong Lab:** chỉ tick ByT5-base (lỗi OCR thật), ByT5-base và BARTpho (bản nhỏ). Qwen 0.8B chỉ dùng khi có 5 dòng trở xuống. **Không tick** BARTpho bản lớn, Qwen 2B, CoEdIT, vì sẽ báo lỗi kết nối.
- **Cache:** cache giữ 30 tài liệu, hiện có 17. Đừng tải thêm quá khoảng 13 tài liệu mới trước buổi. Máy khác thì lần đầu chạy bản scan mất khoảng 30 giây mỗi trang.
- **Khi bị hỏi:** 20/20 là ví dụ minh hoạ được chọn; con số chính thức nằm trong báo cáo. Dữ liệu demo nằm ngoài dữ liệu huấn luyện (cột Tập). Workbench chỉ đọc được mẫu TT200/202.
- **Không demo:** ảnh trang của PNJ và FPT trong Lab (OCR lẫn ký tự rác ở lề), và trang bảng trong Lab.
