# Danh sách ví dụ lỗi điển hình phục vụ Báo cáo (`results.tex`) & Slide

> Sinh tự động bởi `src/analyze.py` từ tập predictions và ground truth.

## 1. Khôi phục hoàn toàn dòng nhiễu OCR (`prediction == target`)

### Ví dụ 1 — `en_d4f8ed182332646c_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Construction in progress represents the costs of acquiring new assets that have not yet been`
- **OCR gốc (`source`, CER=6.52%):** `Construétion in progress represerits the:coéts of acquiring new assets that have ‘not yet been`
- **CoEdIT-Large (CER=3.26%):** `Construction in progress represerits the cost of acquiring new assets that have not yet been`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Construction in progress represents the costs of acquiring new assets that have not yet been`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Construction in progress represents the costs of acquiring new assets that have not yet been`

### Ví dụ 2 — `en_b671e3ea7af14c93_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Provision is made, when necessary, for obsolete, slow-moving and defective inventory`
- **OCR gốc (`source`, CER=1.19%):** `Provision.is made, when necessary, for obsolete, slow-moving and defective inventory`
- **CoEdIT-Large (CER=7.14%):** `Provisions are made, when necessary, for obsolete, slow-moving, and defective inventory.`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Provision is made, when necessary, for obsolete, slow-moving and defective inventory`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Provision is made, when necessary, for obsolete, slow-moving and defective inventory`

### Ví dụ 3 — `en_864f3452a7d4e7fe_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `12. Capital contributions, long-term investments`
- **OCR gốc (`source`, CER=4.17%):** `12. Capital. contributions,.long-term investments`
- **CoEdIT-Large (CER=10.42%):** `12. Capital. contributions, and long-term investments`
- **Qwen3.5-2B (basic) (CER=2.08%):** `12. Capital. contributions, long-term investments`
- **Qwen3.5-2B (strict) (CER=0.0%):** `12. Capital contributions, long-term investments`

### Ví dụ 4 — `en_ef01d257dc958c2d_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `are included as an integral part of the current year financial statements and are intended to be read only in relation to the amounts and other disclosures`
- **OCR gốc (`source`, CER=3.87%):** `are included. as an‘intéegral part of the current year financial statements and are intended to, be read: only in relation.to the amounts and other disclosures`
- **CoEdIT-Large (CER=1.94%):** `are included. as an'intéegral part of the current year financial statements and are intended to be read only in relation to the amounts and other disclosures`
- **Qwen3.5-2B (basic) (CER=0.0%):** `are included as an integral part of the current year financial statements and are intended to be read only in relation to the amounts and other disclosures`
- **Qwen3.5-2B (strict) (CER=0.0%):** `are included as an integral part of the current year financial statements and are intended to be read only in relation to the amounts and other disclosures`

### Ví dụ 5 — `en_16adb3c7fff41bab_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `The current tax payable is based on taxable profit for the year. The taxable profit of the Group for the year differs`
- **OCR gốc (`source`, CER=4.27%):** `The cuirent tax payable is based.on taxable profit for thé year. The taxable profit of the Grotip for the year differs`
- **CoEdIT-Large (CER=3.42%):** `The cuirent tax payable is based on taxable profit for the year. The taxable profit of the Grotip for the year differs.`
- **Qwen3.5-2B (basic) (CER=0.0%):** `The current tax payable is based on taxable profit for the year. The taxable profit of the Group for the year differs`
- **Qwen3.5-2B (strict) (CER=0.0%):** `The current tax payable is based on taxable profit for the year. The taxable profit of the Group for the year differs`

## 2. Sửa quá tay làm hỏng số liệu tài chính (RQ2)

### Ví dụ 1 — `en_dedc5909b96fe418_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic)
- **Ground truth (`target`):** `Included in inventories as at 31 December 2024 was VND64,309 million (1/1/2024: VND75,580 million) of`
- **OCR gốc (`source`, CER=12.87%):** `ingluded ia inventories 98 at 31 December 2024 was VND64,309 milion (1/1/2024: VND75,580 cemon of.`
- **CoEdIT-Large (CER=19.8%):** `Involved ia inventories 98 at 31 December 2024 was VND64,309 milion (1/1/2024) and VND75,580 cemon of.`
- **Qwen3.5-2B (basic) (CER=11.88%):** `Included in inventories at 31 December 2024 was VND64,309 million (1/1/2024: VND75,580,000 of`
- **Qwen3.5-2B (strict) (CER=4.95%):** `Included in inventories at 31 December 2024 was VND64,309 million (1/1/2024: VND75,580 million of.`

### Ví dụ 2 — `en_ed7521422cb65db8_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `was performed by representatives of the Ministry of Industry and Trade and the Ministry of Finance on 30 April 2008, who issued the report on`
- **OCR gốc (`source`, CER=30.5%):** `We nertormed bysépfenantonivos 6th Ministiy of industry ahd cde and tho Minisry of Frianew én'30 Aprii908, whe iss the reset on`
- **CoEdIT-Large (CER=31.21%):** `We nertormed bysépfenantonivos 6th Ministiy of industry ahd cde and tho Ministry of Frianew én'30 Aprii908, where iss the reset on`
- **Qwen3.5-2B (basic) (CER=43.97%):** `We notified the Ministry of Industry and Commerce and the Ministry of Foreign Affairs in 2008, which is the reset on`
- **Qwen3.5-2B (strict) (CER=47.52%):** `We notified the Ministry of Industry and Commerce and the Ministry of Foreign Affairs in 2010 on April 2010, which is the reset on`

### Ví dụ 3 — `en_3bbda7dd20e67e4e_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `10. ALLOWANCE FOR DOUBTFUL DEBTS`
- **OCR gốc (`source`, CER=3.12%):** `10. ALLOWANCE FOR DOUBTFUL pEBTS`
- **CoEdIT-Large (CER=12.5%):** `10. ALLOWANCE FOR DOUBTFUL PEPETTS`
- **Qwen3.5-2B (basic) (CER=40.62%):** `ALLOWANCE FOR DOUBTFUL PROVISIONS`
- **Qwen3.5-2B (strict) (CER=31.25%):** `ALLOWANCE FOR DOUBTFUL PROBLEMS`

### Ví dụ 4 — `en_5cbc132fa7a791c0_light` (EN, nhiễu `light`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic)
- **Ground truth (`target`):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`
- **OCR gốc (`source`, CER=0.0%):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`
- **CoEdIT-Large (CER=0.0%):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`
- **Qwen3.5-2B (basic) (CER=0.93%):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2023.`
- **Qwen3.5-2B (strict) (CER=0.0%):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`

### Ví dụ 5 — `en_93f1e812c3f5bb5b_light` (EN, nhiễu `light`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `in Document No. 1488/UBND-KT1 dated 14 July 2016 (“Document No. 1488”).`
- **OCR gốc (`source`, CER=0.0%):** `in Document No. 1488/UBND-KT1 dated 14 July 2016 (“Document No. 1488”).`
- **CoEdIT-Large (CER=0.0%):** `in Document No. 1488/UBND-KT1 dated 14 July 2016 (“Document No. 1488”).`
- **Qwen3.5-2B (basic) (CER=4.23%):** `in Document No. 1488/UBND-KT dated 14 July 2016 ("Document No. 1488").`
- **Qwen3.5-2B (strict) (CER=4.23%):** `in Document No. 1488/UBND-KT dated 14 July 2016 ("Document No. 1488").`

## 3. Làm hỏng dòng OCR vốn đã đúng (`source == target`)

### Ví dụ 1 — `en_cb318c37cac1e902_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `of fair value of subsidiaries`
- **OCR gốc (`source`, CER=0.0%):** `of fair value of subsidiaries`
- **CoEdIT-Large (CER=3.45%):** `Of fair value of subsidiaries`
- **Qwen3.5-2B (basic) (CER=0.0%):** `of fair value of subsidiaries`
- **Qwen3.5-2B (strict) (CER=0.0%):** `of fair value of subsidiaries`

### Ví dụ 2 — `en_758135ecbf6d79e7_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large, Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `Members of Board of Directors`
- **OCR gốc (`source`, CER=0.0%):** `Members of Board of Directors`
- **CoEdIT-Large (CER=13.79%):** `Members of the Board of Directors`
- **Qwen3.5-2B (basic) (CER=13.79%):** `Members of the Board of Directors`
- **Qwen3.5-2B (strict) (CER=13.79%):** `Members of the Board of Directors`

### Ví dụ 3 — `en_2e49ede30af718ec_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large, Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `26. CHANGES IN OWNERS’ EQUITY`
- **OCR gốc (`source`, CER=0.0%):** `26. CHANGES IN OWNERS’ EQUITY`
- **CoEdIT-Large (CER=3.45%):** `26. CHANGES IN OWNERS' EQUITY`
- **Qwen3.5-2B (basic) (CER=3.45%):** `26. CHANGES IN OWNERS' EQUITY`
- **Qwen3.5-2B (strict) (CER=3.45%):** `26. CHANGES IN OWNERS' EQUITY`

### Ví dụ 4 — `en_c96fd4e49c0d0c62_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`
- **OCR gốc (`source`, CER=0.0%):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`
- **CoEdIT-Large (CER=14.61%):** `The cost of goods sold and the cost of services rendered are the cost of finished goods, merchandise,`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Cost of goods sold and cost of services rendered are cost of finished goods, merchandise,`

### Ví dụ 5 — `en_ea9294f0713aeb99_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: CoEdIT-Large
- **Ground truth (`target`):** `Losses on trading of foreign currencies`
- **OCR gốc (`source`, CER=0.0%):** `Losses on trading of foreign currencies`
- **CoEdIT-Large (CER=10.26%):** `Losses on the trading of foreign currencies`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Losses on trading of foreign currencies`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Losses on trading of foreign currencies`

## 4. Đối chứng RQ4: Prompt `strict` bảo toàn số liệu tốt hơn `basic`

### Ví dụ 1 — `en_61d0d08d88485b43_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `Cash payments for acquisition of brokerage securities`
- **OCR gốc (`source`, CER=7.55%):** `Cash payments for.dqquisition of brokerage securities:`
- **CoEdIT-Large (CER=5.66%):** `Cash payments for .dqquisition of brokerage securities`
- **Qwen3.5-2B (basic) (CER=9.43%):** `Cash payments for the acquisition of brokerage securities:`
- **Qwen3.5-2B (strict) (CER=1.89%):** `Cash payments for acquisition of brokerage securities:`

### Ví dụ 2 — `en_551e308037e9add9_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `Tel: +966 54 766 1425`
- **OCR gốc (`source`, CER=9.52%):** `Tel: #96654 766 1425`
- **CoEdIT-Large (CER=9.52%):** `Tel: #96654 766 1425`
- **Qwen3.5-2B (basic) (CER=9.52%):** `Tel: #96654 766 1425`
- **Qwen3.5-2B (strict) (CER=4.76%):** `Tel: +96654 766 1425`

### Ví dụ 3 — `en_f8371602175580ca_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,SO,TACH,MAT`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `No. 229, Bui Thi Xuan Street, Le Thanh Nghi Ward,`
- **OCR gốc (`source`, CER=26.53%):** `No. 228:ui Thi xuse Street. Le Thanh Ngfii Wied.`
- **CoEdIT-Large (CER=22.45%):** `No. 228, ui Thi xuse Street. Le Thanh Ngfii Wied.`
- **Qwen3.5-2B (basic) (CER=65.31%):** `No. 228: Unit 101, 101 Le Thanh Nguyen Street, Le Thanh Nguyen`
- **Qwen3.5-2B (strict) (CER=28.57%):** `No. 228:Ui Thi xuse Street. Le Thanh Ngfii Wied.`

### Ví dụ 4 — `en_cb4f39c522aec41d_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `December 2023: VND3,990,000,000,000) was pledged as collateral assets for short-term borrowings from commercial`
- **OCR gốc (`source`, CER=18.92%):** `Detemlyer 2923: VND, 830,000,000,000).was pledged as Colateralibgets for sh term borrowings trom commerciat`
- **CoEdIT-Large (CER=19.82%):** `Detemlyer 2923: VND, 830,000,000,000), was pledged as Colateralibgets for sh term borrowings trom commerciat.`
- **Qwen3.5-2B (basic) (CER=18.02%):** `Detemlyer 2923: VND, 830,000,000,000). was pledged as collateral for sh term borrowings from commercial`
- **Qwen3.5-2B (strict) (CER=14.41%):** `Detemlyer 2923: VND, 830,000,000,000). was pledged as collateral bets for sh term borrowings from commercial`

### Ví dụ 5 — `en_cde800a8d293ce73_heavy` (EN, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `The transactions with non-controlling interests have the following effects:`
- **OCR gốc (`source`, CER=5.33%):** `The transactions with hon- controlling interests have the-fallowing effects:`
- **CoEdIT-Large (CER=2.67%):** `The transactions with hon- controlling interests have the following effects:`
- **Qwen3.5-2B (basic) (CER=8.0%):** `The transactions with wholly controlling interests have the following effects:`
- **Qwen3.5-2B (strict) (CER=5.33%):** `The transactions with controlling interests have the following effects:`

## 5. Tiếng Anh: So sánh Seq2Seq (`CoEdIT-Large`) và LLM

### Ví dụ 1 — `en_61d0d08d88485b43_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Cash payments for acquisition of brokerage securities`
- **OCR gốc (`source`, CER=7.55%):** `Cash payments for.dqquisition of brokerage securities:`
- **CoEdIT-Large (CER=5.66%):** `Cash payments for .dqquisition of brokerage securities`
- **Qwen3.5-2B (basic) (CER=9.43%):** `Cash payments for the acquisition of brokerage securities:`
- **Qwen3.5-2B (strict) (CER=1.89%):** `Cash payments for acquisition of brokerage securities:`

### Ví dụ 2 — `en_6764212c208fd481_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `termination. Provision for severance allowance has been provided based on employees’ years of service`
- **OCR gốc (`source`, CER=0.99%):** `termination. Provision for severance allowance has beén provided based on employees’ years of service`
- **CoEdIT-Large (CER=2.97%):** `Termination. Provision for severance allowance has been provided based on employees' years of service.`
- **Qwen3.5-2B (basic) (CER=0.99%):** `termination. Provision for severance allowance has been provided based on employees' years of service`
- **Qwen3.5-2B (strict) (CER=0.99%):** `termination. Provision for severance allowance has been provided based on employees' years of service`

### Ví dụ 3 — `en_d4f8ed182332646c_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `Construction in progress represents the costs of acquiring new assets that have not yet been`
- **OCR gốc (`source`, CER=6.52%):** `Construétion in progress represerits the:coéts of acquiring new assets that have ‘not yet been`
- **CoEdIT-Large (CER=3.26%):** `Construction in progress represerits the cost of acquiring new assets that have not yet been`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Construction in progress represents the costs of acquiring new assets that have not yet been`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Construction in progress represents the costs of acquiring new assets that have not yet been`

### Ví dụ 4 — `en_ad54a7b62cd44841_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT`)
- **Ground truth (`target`):** `(b) Other shipping lines are not left out of the "Game":`
- **OCR gốc (`source`, CER=8.93%):** `{b) Other shinpirig lines are not left out of the "Game".`
- **CoEdIT-Large (CER=12.5%):** `b) Other Shinpirig lines are not left out of the "Game."`
- **Qwen3.5-2B (basic) (CER=12.5%):** `(b) Other similar lines are not left out of the "Game".`
- **Qwen3.5-2B (strict) (CER=12.5%):** `(b) Other similar lines are not left out of the "Game".`

### Ví dụ 5 — `en_5cbc132fa7a791c0_heavy` (EN, nhiễu `heavy`)
- **Ground truth (`target`):** `31, 2023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`
- **OCR gốc (`source`, CER=11.21%):** `Ene 4023, mainly due to‘an increase ih long-term debt ‘The'Debt-to-Equityratio was 0:3 at the end ot 2024.`
- **CoEdIT-Large (CER=11.21%):** `Ene 4023, mainly due to'an increase in ih long-term debt.' The'Debt-to-Equityratio was 0:3 at the end of 2024.`
- **Qwen3.5-2B (basic) (CER=3.74%):** `Ene 4023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`
- **Qwen3.5-2B (strict) (CER=3.74%):** `Ene 4023, mainly due to an increase in long-term debt. The Debt-to-Equity ratio was 0.3 at the end of 2024.`

## 6. Ví dụ minh hoạ theo 5 nhãn lỗi OCR (`DAU`, `KT`, `SO`, `TACH`, `MAT`)

### Ví dụ 1 — `en_ad54a7b62cd44841_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`KT`**)
- **Ground truth (`target`):** `(b) Other shipping lines are not left out of the "Game":`
- **OCR gốc (`source`, CER=8.93%):** `{b) Other shinpirig lines are not left out of the "Game".`
- **CoEdIT-Large (CER=12.5%):** `b) Other Shinpirig lines are not left out of the "Game."`
- **Qwen3.5-2B (basic) (CER=12.5%):** `(b) Other similar lines are not left out of the "Game".`
- **Qwen3.5-2B (strict) (CER=12.5%):** `(b) Other similar lines are not left out of the "Game".`

### Ví dụ 2 — `en_3421e21599be98c1_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`KT`**)
- **Ground truth (`target`):** `etc.), Asia (Japan, China, India,`
- **OCR gốc (`source`, CER=15.15%):** `ete.), Asia Gapan, China. india,`
- **CoEdIT-Large (CER=15.15%):** `ete.), Asia: Gapan, China. India,`
- **Qwen3.5-2B (basic) (CER=9.09%):** `et.), Asia Gapan, China, India,`
- **Qwen3.5-2B (strict) (CER=9.09%):** `et.), Asia Gapan, China, India,`

### Ví dụ 3 — `en_f8371602175580ca_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`SO`**)
- **Ground truth (`target`):** `No. 229, Bui Thi Xuan Street, Le Thanh Nghi Ward,`
- **OCR gốc (`source`, CER=26.53%):** `No. 228:ui Thi xuse Street. Le Thanh Ngfii Wied.`
- **CoEdIT-Large (CER=22.45%):** `No. 228, ui Thi xuse Street. Le Thanh Ngfii Wied.`
- **Qwen3.5-2B (basic) (CER=65.31%):** `No. 228: Unit 101, 101 Le Thanh Nguyen Street, Le Thanh Nguyen`
- **Qwen3.5-2B (strict) (CER=28.57%):** `No. 228:Ui Thi xuse Street. Le Thanh Ngfii Wied.`

### Ví dụ 4 — `en_9a5d46cb031f12db_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,SO,MAT` | Nhãn tiêu điểm: **`SO`**)
- **Ground truth (`target`):** `On 3 January 2025, the Company acquired additional 37,814,900 shares of Saigon Binh Tay Beer Group Joint Stock`
- **OCR gốc (`source`, CER=11.82%):** `08 3 January 2035, the Compariy ‘acquired additional 37,814,900: shares of Soigon Binh Tay Beer Group. ot Steck`
- **CoEdIT-Large (CER=12.73%):** `08 3 January 2035, the Compariy acquired an additional 37,814,900 shares of Soigon Binh Tay Beer Group. ot Steck`
- **Qwen3.5-2B (basic) (CER=8.18%):** `08 3 January 2035, the Company acquired additional 37,814,900 shares of Saigon Binh Tay Beer Group. of Steck`
- **Qwen3.5-2B (strict) (CER=8.18%):** `08 3 January 2035, the Company acquired additional 37,814,900 shares of Saigon Binh Tay Beer Group. of Steck`

### Ví dụ 5 — `en_d67e6cf0f757dc3c_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`MAT`**)
- **Ground truth (`target`):** `consolidated and separate statement of financial position of Vietcombank in order to maximize`
- **OCR gốc (`source`, CER=18.28%):** `consolidated ahd ieparate staternent of financiel pasition of Vietcariibank ia order to rraxinnize |`
- **CoEdIT-Large (CER=19.35%):** `Consolidated ahd ieparate staternent of financial Pasition of Vietcariibank ia order to rraxinnize |`
- **Qwen3.5-2B (basic) (CER=12.9%):** `Consolidated and separate statement of financial position of Vietcariibank in order to reduce`
- **Qwen3.5-2B (strict) (CER=12.9%):** `Consolidated and separate statement of financial position of Vietcariibank in order to reduce`

### Ví dụ 6 — `en_8b4edaf765a346f8_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `potential dilutive ordinary shares are converted into ordinary shares. Potential dilutive ordinary shares are assumed to be`
- **OCR gốc (`source`, CER=17.89%):** `Potenkict dilutive ‘ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`
- **CoEdIT-Large (CER=17.89%):** `Potenkict dilutive 'ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`
- **Qwen3.5-2B (basic) (CER=42.28%):** `Potentially dilutive ordinary shares of ordinary shares potentially convertible into ordinary shares. Potential dilutive cirdiary shares of ordinary shares assumed to be`
- **Qwen3.5-2B (strict) (CER=42.28%):** `Potentially dilutive ordinary shares of ordinary shares potentially convertible into ordinary shares. Potential dilutive cirdiary shares of ordinary shares assumed to be`

### Ví dụ 7 — `en_2c9263bf2941b4b6_heavy` (EN, nhiễu `heavy` | Nhãn: `MAT` | Nhãn tiêu điểm: **`MAT`**)
- **Ground truth (`target`):** `3.13 Trade and other payables`
- **OCR gốc (`source`, CER=3.45%):** `3.13 “Trade and other payables`
- **CoEdIT-Large (CER=3.45%):** `3.13 "Trade and other payables`
- **Qwen3.5-2B (basic) (CER=3.45%):** `3.13 "Trade and other payables`
- **Qwen3.5-2B (strict) (CER=3.45%):** `3.13 "Trade and other payables`

### Ví dụ 8 — `en_ac5f3d995ac92e8c_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `the presentation of diluted earnings per share is not applicable.`
- **OCR gốc (`source`, CER=1.54%):** `the presentation of diluted earnings per share is:not applicable.`
- **CoEdIT-Large (CER=1.54%):** `The presentation of diluted earnings per share is not applicable.`
- **Qwen3.5-2B (basic) (CER=0.0%):** `the presentation of diluted earnings per share is not applicable.`
- **Qwen3.5-2B (strict) (CER=0.0%):** `the presentation of diluted earnings per share is not applicable.`

### Ví dụ 9 — `vi_11ccb3dce23200ef_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `hợp lý, tại bất kỳ thời điểm nào và cũng đảm bảo rằng các sổ sách`
- **OCR gốc (`source`, CER=13.85%):** `hợp È/, tại bất ký thời điểm nào và*c0rg tầm bảo rằng các sổ sách:`
- **BARTpho-v2 (CER=12.31%):** `hợp lệ/, tại bất kỳ thời điểm nào và/c0g tầm bảo rằng các sổ sách:`
- **VN-Spell-Small (CER=12.31%):** `hợp Ép/, tại bất kỳ thời điểm nào và*công tầm bảo rằng các sổ sách:`
- **Qwen3.5-2B (basic) (CER=10.77%):** `hợp lệ, tại bất kỳ thời điểm nào và có tầm bảo rằng các sổ sách:`
- **Qwen3.5-2B (strict) (CER=10.77%):** `hợp lệ, tại bất kỳ thời điểm nào và có tầm bảo rằng các sổ sách:`

### Ví dụ 10 — `vi_6413ac4ba3994434_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `và phải thu khác, sau khi cấn trừ các khoản dự phòng được lập cho các khoản phải thu khó đòi.`
- **OCR gốc (`source`, CER=18.28%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếibót dự phòng được lập cho cóc khoản phải thụ khó đột`
- **BARTpho-v2 (CER=19.35%):** `vẻ phải thù khóc. Sau khi cấp trữ, các kế biót dự phòng được lập cho cóc khoản phải thụ khó đột.`
- **VN-Spell-Small (CER=19.35%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếi bót dự phòng được lập cho cóc khoản phải thụ khó đột`
- **Qwen3.5-2B (basic) (CER=16.13%):** `Vẻ phải thù khóc. Sau khi cấp trữ các kế toán dự phòng được lập cho các khoản phải thu khó đột`
- **Qwen3.5-2B (strict) (CER=13.98%):** `vẻ phải thù khóc. sau khi cấp trữ các kế toán dự phòng được lập cho các khoản phải thu khó đột`

