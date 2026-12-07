# Danh sách ví dụ lỗi điển hình phục vụ Báo cáo (`results.tex`) & Slide

> Sinh tự động bởi `src/analyze.py` từ tập predictions và ground truth.

## 1. Khôi phục hoàn toàn dòng nhiễu OCR (`prediction == target`)

### Ví dụ 1 — `en_cf0ae2d0e9ee9f3e_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `years from 2024 to 2026 and allocated based on the respective allocation ratio of each year. According to Article 1,`
- **OCR gốc (`source`, CER=0.86%):** `years from 2024 to 2026 and allocated based on the respective allocation ratio of each’ year. According to Article 1,`
- **CoEdIT-Large (CER=0.0%):** `years from 2024 to 2026 and allocated based on the respective allocation ratio of each year. According to Article 1,`

### Ví dụ 2 — `en_d2574251d0123778_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `billion) of site clearance costs related to the Northern National Highway 5 Project as presented in Note 10.`
- **OCR gốc (`source`, CER=2.78%):** `billion).of site clearance costs related tothe Northern National Highway 5 Project as presented iin Note 10.`
- **CoEdIT-Large (CER=0.0%):** `billion) of site clearance costs related to the Northern National Highway 5 Project as presented in Note 10.`

### Ví dụ 3 — `en_4f0ca454eb0016ee_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `31. REVENUE FROM SALES OF GOODS AND PROVISION OF SERVICES`
- **OCR gốc (`source`, CER=5.26%):** `31. REVENUE FROM SALES OF GOODS. AND PROVISION oF SERVIGES`
- **CoEdIT-Large (CER=0.0%):** `31. REVENUE FROM SALES OF GOODS AND PROVISION OF SERVICES`

### Ví dụ 4 — `en_8f27d4baa0aa51cd_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Deferred CIT arising from provision for impairment`
- **OCR gốc (`source`, CER=2.0%):** `Deferted CIT arising from provision for impairment`
- **CoEdIT-Large (CER=0.0%):** `Deferred CIT arising from provision for impairment`

### Ví dụ 5 — `en_3887453a2fd73425_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Specific provision for loans to customers`
- **OCR gốc (`source`, CER=2.44%):** `Specific provision fos loans to customers`
- **CoEdIT-Large (CER=0.0%):** `Specific provision for loans to customers`

## 2. Sửa quá tay làm hỏng số liệu tài chính (RQ2)

### Ví dụ 1 — `vi_1752e7335843b442_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: VN-Spell-Small
- **Ground truth (`target`):** `Báo cáo kiểm toán số: 24-01-00593-25-1`
- **OCR gốc (`source`, CER=28.95%):** `Đo tz84 wìhtoán số: 24-01-00593-25-1`
- **BARTpho-v2 (CER=34.21%):** `Đo: TS84, ình toán số: 24-01-00593-25-1.`
- **VN-Spell-Small (CER=34.21%):** `Đoạt 84 thì toán số: 24-01-005-25-1`

### Ví dụ 2 — `vi_35cb79f2803ab1c7_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: VN-Spell-Small
- **Ground truth (`target`):** `Việt Nam. Ngoài ra, Công ty còn có ba mươi bốn (34) chi nhánh phân phối và hai (2) nhà máy toạ lạc tại các tỉnh/thành`
- **OCR gốc (`source`, CER=23.08%):** `Việt Non. Ngoòi +a, Công ty;ôn có bạ mươi bốn (34) chị nfhỏnh pphên phối vẻ Hơi (21nhò máy tỏa lợc tới cóc tĩnh/Vhành;`
- **BARTpho-v2 (CER=26.5%):** `Việt Non. Ngòi:, Công ty; ôn có bạ mươi bốn (34) chị nhỏnh lên phối vẻ; Hơi (21 nhò máy tỏa lợc tới cóc tĩnh/hành;.`
- **VN-Spell-Small (CER=25.64%):** `Việt Nam.Ngòi +a, Công ty; ông có ba mươi bốn Rate chị nhỏnh phiền phối vẻ Hơi (21 nhò máy tỏa lợc tới cóc tĩnh/Vành;`

### Ví dụ 3 — `vi_66f505ac3a3ca2bd_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: BARTpho-v2
- **Ground truth (`target`):** `• 2770 Main St, #108, Frisco, Texas 75033, USA`
- **OCR gốc (`source`, CER=8.7%):** `* 2770 Main St, #108, Fiiscó, Texas'75033, USA`
- **BARTpho-v2 (CER=17.39%):** `: 2770 Main St, #108, Fiss có, Texas, 875033, USA.`
- **VN-Spell-Small (CER=10.87%):** `* 2770 Main St, #108, Fiis có, Texas'75033, USA`

### Ví dụ 4 — `vi_7e45624b72ef284a_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: VN-Spell-Small
- **Ground truth (`target`):** `020/2020/QĐ.HĐQT ngày 14 tháng 7 năm 2020, dự kiến thực hiện sau khi công ty hoàn thành Giai đoạn 1 và Uỷ`
- **OCR gốc (`source`, CER=22.86%):** `920/202(/Q)HĐQƑ ngy Ì4 thông 7 ôm 2040, dự liến thúc hiện sou khi công tý hoàrrthònh Giel đoøn 1 V Uý`
- **BARTpho-v2 (CER=22.86%):** `920/202 (/Q)HĐQ ngày 4 thông 7 ôm 2040, dự kiến thúc hiện sau khi công tý ho thònh Giel đoung 1 V. Uý.`
- **VN-Spell-Small (CER=37.14%):** `920/202(/QHĐQ)QH14 miệt 2040, dự kiến thúc hiện sau khi công ty hộthòng Giel đoái IV Uý`

### Ví dụ 5 — `vi_4e05977bc319f1af_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: BARTpho-v2, VN-Spell-Small
- **Ground truth (`target`):** `II. TOÀN CẢNH HOẠT ĐỘNG GEMADEPT 2024 (Tiếp theo)`
- **OCR gốc (`source`, CER=12.24%):** `IÍ. TĐẦN CẢNH HOẠT ĐỘNG GEMADEPT 2024 :(7iếp treo)`
- **BARTpho-v2 (CER=18.37%):** `I.Í. TĐẦM CẢNH HOẠT ĐỘNG GEMADEPT 20247 (tiếp treo).`
- **VN-Spell-Small (CER=18.37%):** `Ít.TẦN CẢNH HOẠT ĐỘNG GEMADEPT 20247 tiếp treo)`

## 3. Làm hỏng dòng OCR vốn đã đúng (`source == target`)

### Ví dụ 1 — `en_cb318c37cac1e902_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `of fair value of subsidiaries`
- **OCR gốc (`source`, CER=0.0%):** `of fair value of subsidiaries`
- **CoEdIT-Large (CER=3.45%):** `Of fair value of subsidiaries`

### Ví dụ 2 — `en_758135ecbf6d79e7_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `Members of Board of Directors`
- **OCR gốc (`source`, CER=0.0%):** `Members of Board of Directors`
- **CoEdIT-Large (CER=13.79%):** `Members of the Board of Directors`

### Ví dụ 3 — `en_2e49ede30af718ec_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `26. CHANGES IN OWNERS’ EQUITY`
- **OCR gốc (`source`, CER=0.0%):** `26. CHANGES IN OWNERS’ EQUITY`
- **CoEdIT-Large (CER=3.45%):** `26. CHANGES IN OWNERS' EQUITY`

### Ví dụ 4 — `en_c96fd4e49c0d0c62_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`
- **OCR gốc (`source`, CER=0.0%):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`
- **CoEdIT-Large (CER=14.61%):** `The cost of goods sold and the cost of services rendered are the cost of finished goods, merchandise,`

### Ví dụ 5 — `en_ea9294f0713aeb99_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `Losses on trading of foreign currencies`
- **OCR gốc (`source`, CER=0.0%):** `Losses on trading of foreign currencies`
- **CoEdIT-Large (CER=10.26%):** `Losses on the trading of foreign currencies`

## 4. Đối chứng RQ4: Prompt `strict` bảo toàn số liệu tốt hơn `basic`

_Chưa có mẫu phù hợp trong tập dữ liệu hiện tại._

## 5. Tiếng Anh: So sánh Seq2Seq (`CoEdIT-Large`) và LLM

_Chưa có mẫu phù hợp trong tập dữ liệu hiện tại._

## 6. Ví dụ minh hoạ theo 5 nhãn lỗi OCR (`DAU`, `KT`, `SO`, `TACH`, `MAT`)

### Ví dụ 1 — `en_ad54a7b62cd44841_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`KT`**)
- **Ground truth (`target`):** `(b) Other shipping lines are not left out of the "Game":`
- **OCR gốc (`source`, CER=8.93%):** `{b) Other shinpirig lines are not left out of the "Game".`
- **CoEdIT-Large (CER=12.5%):** `b) Other Shinpirig lines are not left out of the "Game."`

### Ví dụ 2 — `en_3421e21599be98c1_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`KT`**)
- **Ground truth (`target`):** `etc.), Asia (Japan, China, India,`
- **OCR gốc (`source`, CER=15.15%):** `ete.), Asia Gapan, China. india,`
- **CoEdIT-Large (CER=15.15%):** `ete.), Asia: Gapan, China. India,`

### Ví dụ 3 — `en_f8371602175580ca_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`SO`**)
- **Ground truth (`target`):** `No. 229, Bui Thi Xuan Street, Le Thanh Nghi Ward,`
- **OCR gốc (`source`, CER=26.53%):** `No. 228:ui Thi xuse Street. Le Thanh Ngfii Wied.`
- **CoEdIT-Large (CER=22.45%):** `No. 228, ui Thi xuse Street. Le Thanh Ngfii Wied.`

### Ví dụ 4 — `en_9a5d46cb031f12db_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,SO,MAT` | Nhãn tiêu điểm: **`SO`**)
- **Ground truth (`target`):** `On 3 January 2025, the Company acquired additional 37,814,900 shares of Saigon Binh Tay Beer Group Joint Stock`
- **OCR gốc (`source`, CER=11.82%):** `08 3 January 2035, the Compariy ‘acquired additional 37,814,900: shares of Soigon Binh Tay Beer Group. ot Steck`
- **CoEdIT-Large (CER=12.73%):** `08 3 January 2035, the Compariy acquired an additional 37,814,900 shares of Soigon Binh Tay Beer Group. ot Steck`

### Ví dụ 5 — `en_d67e6cf0f757dc3c_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`MAT`**)
- **Ground truth (`target`):** `consolidated and separate statement of financial position of Vietcombank in order to maximize`
- **OCR gốc (`source`, CER=18.28%):** `consolidated ahd ieparate staternent of financiel pasition of Vietcariibank ia order to rraxinnize |`
- **CoEdIT-Large (CER=19.35%):** `Consolidated ahd ieparate staternent of financial Pasition of Vietcariibank ia order to rraxinnize |`

### Ví dụ 6 — `en_8b4edaf765a346f8_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `potential dilutive ordinary shares are converted into ordinary shares. Potential dilutive ordinary shares are assumed to be`
- **OCR gốc (`source`, CER=17.89%):** `Potenkict dilutive ‘ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`
- **CoEdIT-Large (CER=17.89%):** `Potenkict dilutive 'ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`

### Ví dụ 7 — `en_2c9263bf2941b4b6_heavy` (EN, nhiễu `heavy` | Nhãn: `MAT` | Nhãn tiêu điểm: **`MAT`**)
- **Ground truth (`target`):** `3.13 Trade and other payables`
- **OCR gốc (`source`, CER=3.45%):** `3.13 “Trade and other payables`
- **CoEdIT-Large (CER=3.45%):** `3.13 "Trade and other payables`

### Ví dụ 8 — `en_ac5f3d995ac92e8c_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `the presentation of diluted earnings per share is not applicable.`
- **OCR gốc (`source`, CER=1.54%):** `the presentation of diluted earnings per share is:not applicable.`
- **CoEdIT-Large (CER=1.54%):** `The presentation of diluted earnings per share is not applicable.`

### Ví dụ 9 — `vi_11ccb3dce23200ef_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `hợp lý, tại bất kỳ thời điểm nào và cũng đảm bảo rằng các sổ sách`
- **OCR gốc (`source`, CER=13.85%):** `hợp È/, tại bất ký thời điểm nào và*c0rg tầm bảo rằng các sổ sách:`
- **BARTpho-v2 (CER=12.31%):** `hợp lệ/, tại bất kỳ thời điểm nào và/c0g tầm bảo rằng các sổ sách:`
- **VN-Spell-Small (CER=12.31%):** `hợp Ép/, tại bất kỳ thời điểm nào và*công tầm bảo rằng các sổ sách:`

### Ví dụ 10 — `vi_6413ac4ba3994434_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `và phải thu khác, sau khi cấn trừ các khoản dự phòng được lập cho các khoản phải thu khó đòi.`
- **OCR gốc (`source`, CER=18.28%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếibót dự phòng được lập cho cóc khoản phải thụ khó đột`
- **BARTpho-v2 (CER=19.35%):** `vẻ phải thù khóc. Sau khi cấp trữ, các kế biót dự phòng được lập cho cóc khoản phải thụ khó đột.`
- **VN-Spell-Small (CER=19.35%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếi bót dự phòng được lập cho cóc khoản phải thụ khó đột`

