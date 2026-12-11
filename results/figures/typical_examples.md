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

### Ví dụ 4 — `vi_b30d12114d767ca9_heavy` (VI, nhiễu `heavy`)
- **Ground truth (`target`):** `Biến động của quỹ đầu tư phát triển trong năm như sau:`
- **OCR gốc (`source`, CER=12.96%):** `Biến động củo quỹ đều tư,pét triển trong.nẽm như sau:`
- **BARTpho-v2 (CER=3.7%):** `Biến động của quỹ đầu tư, phát triển trong.năm như sau:`
- **VN-Spell-Small (CER=11.11%):** `Biến động của quỹ đều tư,pét triển trong.nẽm như sau:`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Biến động của quỹ đầu tư phát triển trong năm như sau:`
- **Qwen3.5-2B (strict) (CER=1.85%):** `Biến động của quỹ đầu tư, phát triển trong năm như sau:`

### Ví dụ 5 — `vi_90488ebcffd05741_heavy` (VI, nhiễu `heavy`)
- **Ground truth (`target`):** `Công ty không có cổ phiếu có tác động suy giảm giá trị tiềm năng.`
- **OCR gốc (`source`, CER=4.62%):** `Công ty không có cổ phiếu có tác:động suy giám giá trị tiềm,năng.`
- **BARTpho-v2 (CER=4.62%):** `Công ty không có cổ phiếu có tác: động suy giám giá trị tiềm, năng.`
- **VN-Spell-Small (CER=3.08%):** `Công ty không có cổ phiếu có tác:động suy giảm giá trị tiềm,năng.`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Công ty không có cổ phiếu có tác động suy giảm giá trị tiềm năng.`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Công ty không có cổ phiếu có tác động suy giảm giá trị tiềm năng.`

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

### Ví dụ 4 — `vi_1752e7335843b442_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: VN-Spell-Small
- **Ground truth (`target`):** `Báo cáo kiểm toán số: 24-01-00593-25-1`
- **OCR gốc (`source`, CER=28.95%):** `Đo tz84 wìhtoán số: 24-01-00593-25-1`
- **BARTpho-v2 (CER=34.21%):** `Đo: TS84, ình toán số: 24-01-00593-25-1.`
- **VN-Spell-Small (CER=34.21%):** `Đoạt 84 thì toán số: 24-01-005-25-1`
- **Qwen3.5-2B (basic) (CER=42.11%):** `Đo số: 24-01-00593-25-1`
- **Qwen3.5-2B (strict) (CER=42.11%):** `Đo số: 24-01-00593-25-1`

### Ví dụ 5 — `vi_7eb7439c54e7dc78_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Làm hỏng số liệu đúng ở OCR bởi: Qwen3.5-2B (basic), Qwen3.5-2B (strict)
- **Ground truth (`target`):** `Tiền gửi có kỳ hạn còn lại dưới 1 năm`
- **OCR gốc (`source`, CER=13.51%):** `Tiền gửi có ký hạn còn lợi đưới 1 nêm.`
- **BARTpho-v2 (CER=13.51%):** `Tiền gửi có ký hạn còn lợi đưới 1 nêm.`
- **VN-Spell-Small (CER=10.81%):** `Tiền gửi có ký hạn còn lợi dưới 1 nềm.`
- **Qwen3.5-2B (basic) (CER=16.22%):** `Tiền gửi có ký hạn còn lãi dưới 1%`
- **Qwen3.5-2B (strict) (CER=16.22%):** `Tiền gửi có ký hạn còn lãi dưới 1%`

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

### Ví dụ 4 — `vi_a77c5b0e81d1d371_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: BARTpho-v2
- **Ground truth (`target`):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình`
- **OCR gốc (`source`, CER=0.0%):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình`
- **BARTpho-v2 (CER=1.14%):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình.`
- **VN-Spell-Small (CER=0.0%):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình`
- **Qwen3.5-2B (basic) (CER=0.0%):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình`
- **Qwen3.5-2B (strict) (CER=0.0%):** `Kế toán Doanh nghiệp Việt Nam và các quy định pháp lý có liên quan đến việc lập và trình`

### Ví dụ 5 — `vi_81f0840608ae8e76_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Sửa sai dòng vốn đã đúng bởi: BARTpho-v2
- **Ground truth (`target`):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN`
- **OCR gốc (`source`, CER=0.0%):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN`
- **BARTpho-v2 (CER=4.0%):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN.`
- **VN-Spell-Small (CER=0.0%):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN`
- **Qwen3.5-2B (basic) (CER=0.0%):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN`
- **Qwen3.5-2B (strict) (CER=0.0%):** `28. QUỸ ĐẦU TƯ PHÁT TRIỂN`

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

### Ví dụ 4 — `vi_b44ee6579d3a377b_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `trực tiếp đến việc đưa tài sản đến điều kiện cần thiết để tài sản có thể hoạt động theo cách thức đã dự`
- **OCR gốc (`source`, CER=8.74%):** `trực Miếp đến việc đưỡ tài sồn đến điều kiện cần thiết để tỏi sỗn có thể hoạt độnig [heo cách thức đỡ-dự`
- **BARTpho-v2 (CER=7.77%):** `trực tiếp đến việc đưa tài sồn đến điều kiện cần thiết để tỏi sỗn có thể hoạt động (theo cách thức đỡ-dự).`
- **VN-Spell-Small (CER=6.8%):** `trực Tiếp đến việc đưa tài sản đến điều kiện cần thiết để tỏi sống có thể hoạt động [heo cách thức đỡ-dự`
- **Qwen3.5-2B (basic) (CER=22.33%):** `Trực tiếp đến việc điều chỉnh tài sản đến điều kiện cần thiết để tồn sở hữu có thể hoạt động theo cách thức duy trì`
- **Qwen3.5-2B (strict) (CER=16.5%):** `trực tiếp đến việc điều tra tài sản đến điều kiện cần thiết để tồn sở hữu thể hoạt động theo cách thức đó`

### Ví dụ 5 — `vi_48361ccb53648aaf_heavy` (VI, nhiễu `heavy`)
- **Nhận xét:** Qwen3.5-2B (strict) bảo toàn số/chính xác hơn Qwen3.5-2B (basic)
- **Ground truth (`target`):** `Giá trị phân bổ của các tài sản tài chính HTM được xác định bằng giá trị ghi nhận ban đầu của tài sản tài chính trừ (-) các`
- **OCR gốc (`source`, CER=17.07%):** `Gió trị phôn bổ co các tôi sản.tôi chính-HTM được xóc định bông giá trị ghỉ nhộn bạn đổu củo tôi san tới chính trừ (:] các.`
- **BARTpho-v2 (CER=16.26%):** `Giá trị phôn bổ co các tôi sản.tôi chính-HTM được xóc định bông giá trị phôn nhộn bạn đổu của tôi san tới chính trừ (:) các.`
- **VN-Spell-Small (CER=17.07%):** `Có trị phôn bổ có các tôi sản.tôi chính-HTM được xóc định bông giá trị ghi nhộn bạn đổu của tôi sẵn tới chính trừ (:] các.`
- **Qwen3.5-2B (basic) (CER=787.8%):** `Giá trị phi thuế thu nhập doanh nghiệp được xác định bằng giá trị ghi nhận của tài sản, tài sản cố định, tài sản hữu hình và tài sản vô hình, bao gồm các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu tư có thể chuyển đổi thành tiền tệ, các khoản đầu`
- **Qwen3.5-2B (strict) (CER=18.7%):** `Góc trị phần bổ sung các tiêu sản. Tôi chính HTM được xác định bông giá trị ghi nhộn bạn đổu củ o tôi sản tới chính trừ (:) các.`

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

### Ví dụ 2 — `en_3421e21599be98c1_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,MAT` | Nhãn tiêu điểm: **`MAT`**)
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

### Ví dụ 4 — `en_8b4edaf765a346f8_heavy` (EN, nhiễu `heavy` | Nhãn: `KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `potential dilutive ordinary shares are converted into ordinary shares. Potential dilutive ordinary shares are assumed to be`
- **OCR gốc (`source`, CER=17.89%):** `Potenkict dilutive ‘ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`
- **CoEdIT-Large (CER=17.89%):** `Potenkict dilutive 'ordinary shores ord converted into ordinary shores. Potential dilstive cidiriary shared ofe aizumed'té be.`
- **Qwen3.5-2B (basic) (CER=42.28%):** `Potentially dilutive ordinary shares of ordinary shares potentially convertible into ordinary shares. Potential dilutive cirdiary shares of ordinary shares assumed to be`
- **Qwen3.5-2B (strict) (CER=42.28%):** `Potentially dilutive ordinary shares of ordinary shares potentially convertible into ordinary shares. Potential dilutive cirdiary shares of ordinary shares assumed to be`

### Ví dụ 5 — `vi_11ccb3dce23200ef_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `hợp lý, tại bất kỳ thời điểm nào và cũng đảm bảo rằng các sổ sách`
- **OCR gốc (`source`, CER=13.85%):** `hợp È/, tại bất ký thời điểm nào và*c0rg tầm bảo rằng các sổ sách:`
- **BARTpho-v2 (CER=12.31%):** `hợp lệ/, tại bất kỳ thời điểm nào và/c0g tầm bảo rằng các sổ sách:`
- **VN-Spell-Small (CER=12.31%):** `hợp Ép/, tại bất kỳ thời điểm nào và*công tầm bảo rằng các sổ sách:`
- **Qwen3.5-2B (basic) (CER=10.77%):** `hợp lệ, tại bất kỳ thời điểm nào và có tầm bảo rằng các sổ sách:`
- **Qwen3.5-2B (strict) (CER=10.77%):** `hợp lệ, tại bất kỳ thời điểm nào và có tầm bảo rằng các sổ sách:`

### Ví dụ 6 — `vi_6413ac4ba3994434_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,MAT` | Nhãn tiêu điểm: **`DAU`**)
- **Ground truth (`target`):** `và phải thu khác, sau khi cấn trừ các khoản dự phòng được lập cho các khoản phải thu khó đòi.`
- **OCR gốc (`source`, CER=18.28%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếibót dự phòng được lập cho cóc khoản phải thụ khó đột`
- **BARTpho-v2 (CER=19.35%):** `vẻ phải thù khóc. Sau khi cấp trữ, các kế biót dự phòng được lập cho cóc khoản phải thụ khó đột.`
- **VN-Spell-Small (CER=19.35%):** `vẻ phải thù khóc. sọu khi cấp trữ các kếi bót dự phòng được lập cho cóc khoản phải thụ khó đột`
- **Qwen3.5-2B (basic) (CER=16.13%):** `Vẻ phải thù khóc. Sau khi cấp trữ các kế toán dự phòng được lập cho các khoản phải thu khó đột`
- **Qwen3.5-2B (strict) (CER=13.98%):** `vẻ phải thù khóc. sau khi cấp trữ các kế toán dự phòng được lập cho các khoản phải thu khó đột`

### Ví dụ 7 — `vi_8bdf8ebaa80ae317_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,SO` | Nhãn tiêu điểm: **`KT`**)
- **Ground truth (`target`):** `Thay đổi chính sách kế toán này được áp dụng phi hồi tố từ ngày 1 tháng 1 năm 2021 do`
- **OCR gốc (`source`, CER=7.06%):** `Thay đổi Chính sách kế toán nắy được áp dụng phí Nồi tố từ ngãy 1 tháng Í năm 2021 do`
- **BARTpho-v2 (CER=8.24%):** `Thay đổi chính sách kế toán này được áp dụng phí hồi tố từ ngãy 1 tháng ít năm 2021 đó.`
- **VN-Spell-Small (CER=7.06%):** `Thay đổi Chính sách kế toán nắm được áp dụng phí Nồi tố từ ngày 1 tháng Í năm 2021 do`
- **Qwen3.5-2B (basic) (CER=10.59%):** `Thay đổi Chính sách kế toán được áp dụng phí Nợ tố từ ngày 1 tháng 1 năm 2021 do`
- **Qwen3.5-2B (strict) (CER=10.59%):** `Thay đổi Chính sách kế toán được áp dụng phí Nợ tố từ ngày 1 tháng 1 năm 2021 do`

### Ví dụ 8 — `vi_03039284335965ca_heavy` (VI, nhiễu `heavy` | Nhãn: `KT,SO,MAT` | Nhãn tiêu điểm: **`SO`**)
- **Ground truth (`target`):** `Ngày 17 tháng 6 năm 2024, Sở Giao dịch Chứng khoán Thành phố Hồ Chí Minh đã chấp thuận cho Công ty được thay đổi niêm yết liên quan đến việc phát hành`
- **OCR gốc (`source`, CER=4.0%):** `Ngày 17 tháng ề răm 2024; Sở Giao: dịch Chứng khoán Thành phế Hồ Chí Minh đã chấp thuận cho Cũng ty được thay đổi niêm yết liên quan đến việc phát hành`
- **BARTpho-v2 (CER=3.33%):** `Ngày 17 tháng 12 năm 2024; Sở Giao: dịch Chứng khoán Thành phố Hồ Chí Minh đã chấp thuận cho Công ty được thay đổi niêm yết liên quan đến việc phát hành.`
- **VN-Spell-Small (CER=5.33%):** `Ngày 17 tháng rề rắm 2024; Sở Giao: dịch Chứng khoán Thành phế Hồ Chí Minh đã chấp thuận cho Cũng ty được thay đổi niêm yết liên quan đến việc phát hành`
- **Qwen3.5-2B (basic) (CER=15.33%):** `Ngày 17 tháng 12 năm 2024; Sở Giao dịch Chứng khoán Thành phố Hồ Chí Minh đã chấp thuận cho Công ty Cổ phần Tập đoàn đã được thay đổi niêm yết liên quan đến việc phát hành`
- **Qwen3.5-2B (strict) (CER=2.0%):** `Ngày 17 tháng 12 năm 2024; Sở Giao dịch Chứng khoán Thành phố Hồ Chí Minh đã chấp thuận cho Công ty được thay đổi niêm yết liên quan đến việc phát hành`

### Ví dụ 9 — `vi_b6290c96f687deaa_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,TACH,MAT` | Nhãn tiêu điểm: **`TACH`**)
- **Ground truth (`target`):** `ghi giảm giá trị của bất động sản đầu tư nắm giữ chờ tăng giá được ghi nhận vào giá vốn hàng bán.`
- **OCR gốc (`source`, CER=11.34%):** `ghi giöm giá trị của bốt độag sản đầu tư hắm giữ chờ tăng giớ được ghỉ nhộn:vèo gió vốn hòng bán.`
- **BARTpho-v2 (CER=12.37%):** `ghi giom giá trị của bốt độa sản đầu tư hắm giữ chờ tăng giớ được ghỉ nhộn: vèo gió vốn hòng bán.`
- **VN-Spell-Small (CER=16.49%):** `ghi giọng nền giá trị của bốt đảo sản đầu tư nắm giữ chờ tăng giờ được ghi nhận:vèo gió vốn hòng bán.`
- **Qwen3.5-2B (basic) (CER=13.4%):** `ghi giá trị của bút độag sản đầu tư hắm giữ chờ tăng giá được ghi nhận vào vốn hòng bán.`
- **Qwen3.5-2B (strict) (CER=13.4%):** `ghi giá trị của bút độag sản đầu tư hắm giữ chờ tăng giá được ghi nhận vào vốn hòng bán.`

### Ví dụ 10 — `vi_0f5b2e50830cf0ef_heavy` (VI, nhiễu `heavy` | Nhãn: `DAU,KT,SO,TACH,MAT` | Nhãn tiêu điểm: **`MAT`**)
- **Ground truth (`target`):** `công ty này. Do đó, việc sở hữu quá 50% phần vốn góp của các công ty này không đồng nghĩa với việc Ngân hàng có quyền kiểm soát đối với các công ty này. Do vậy,`
- **OCR gốc (`source`, CER=15.62%):** `công ty nửy Do đó, việc 3# hữu quả S0 phẩn vốn góp trúa các công tự này kiêng đồng nghịa với việc Ngàn háng cô quyền kiến soát đốt với cặc công ty này (0 vậy,`
- **BARTpho-v2 (CER=11.25%):** `công ty nửy. Do đó, việc 3# hữu quả S0 phần vốn góp của các công ty này kiêng đồng nghịa với việc Ngàn hàng cô quyền kiến soát đốt với các công ty này (0 vậy,.`
- **VN-Spell-Small (CER=12.5%):** `công ty nứt Do đó, việc 3# hữu quả 50 phần vốn góp trúa các công tự này kiêng đồng nghĩa với việc Ngàn hàng có quyền kiến soát đốt với các công ty này (0 vậy,`
- **Qwen3.5-2B (basic) (CER=16.88%):** `Công ty nữ Do đó, việc 3# hữu quả S0 phẩn vốn góp trúa các công tự này kiêng đồng nghịa với việc Ngàn háng cô quyền kiến soát đốt với cặc công ty này (0 vậy,`
- **Qwen3.5-2B (strict) (CER=15.62%):** `công ty nữy Do đó, việc 3# hữu quả S0 phẩn vốn góp trúa các công tự này kiêng đồng nghịa với việc Ngàn háng cô quyền kiến soát đốt với cặc công ty này (0 vậy,`

