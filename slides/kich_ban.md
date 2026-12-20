# FinOCRFix · Kịch bản thuyết trình ba người

Thời lượng dự kiến **15 phút**, chưa tính hỏi đáp. Dùng số trang ở góc dưới bên phải của [main.pdf](main.pdf). Số ở góc trên bên trái là số mục và có thể lặp lại. Phần *in nghiêng* là hướng dẫn thao tác.

| Người trình bày | Trang PDF | Thời gian | Nội dung |
|---|---|---|---|
| Người 1 | 1–9 | 0:00–6:40 | Từ một dòng báo cáo bị đọc sai đến kết quả so sánh ByT5, Qwen và luật |
| Người 2 | 10–15 | 6:40–11:20 | Lỗi dấu, số liệu, thử nghiệm DSC và ngữ pháp, demo ứng dụng |
| Người 3 | 16–20 | 11:20–15:00 | Số hoá và kiểm tra BCTC, phương trình kế toán so với LLM, kết luận |

**Trước giờ trình bày** — Người 1 mở PDF toàn màn hình. Người 2 chạy `./demo/start.sh` trên Linux hoặc `.\demo\start.ps1` trên Windows từ thư mục gốc, mở [ứng dụng](http://localhost:3000) và thử trước các bước ở trang 15. Giữ sẵn cửa sổ ứng dụng để chuyển sang khi demo.

## Người 1 · Từ lỗi OCR đến kết quả so sánh

### Trang 1 · 0:00–0:20 · Mở đầu

Em chào thầy và các bạn. Nhóm em là nhóm 09. Hôm nay, nhóm em xin trình bày cách sửa lỗi khi máy đọc báo cáo tài chính tiếng Việt và tiếng Anh. Để thấy vì sao việc này khó, em mời thầy và các bạn xem một dòng trong báo cáo.

### Trang 2 · 0:20–1:05 · Đặt vấn đề và mục tiêu

*Chỉ vào năm 4023 ở dòng OCR, rồi đối chiếu với năm 2023 và số tiền ở bản gốc.*

Ở đây, báo cáo ghi ngày 31 tháng 12 năm 2023. Qua OCR, tức là bước nhận dạng chữ từ ảnh, năm 2023 lại thành 4023. Ngay bên cạnh, số tiền 3.990 tỷ đồng cũng bị ngắt thành nhiều đoạn.

Đọc đến năm 4023, có lẽ chúng ta sẽ nhận ra ngay có gì đó bất thường. Nhưng nếu máy chỉ đọc nhầm một chữ số ở giữa khoản tiền này thì rất khó phát hiện.

Vậy giữa ByT5 và Qwen, mô hình nào sửa được nhiều lỗi hơn mà vẫn giữ nguyên những con số và thuật ngữ máy đã đọc đúng?

### Trang 3 · 1:05–1:55 · Dữ liệu và cách chia theo doanh nghiệp

*Chỉ hai hàng kiểm tra trong bảng. Không cần đọc hết số liệu từng dòng.*

Để biết máy đọc sai ở đâu, nhóm em cần có bản gốc để đối chiếu. Từ một tệp PDF có sẵn văn bản, nhóm lấy từng dòng làm đáp án, sau đó tạo ảnh, thêm nhiễu nhẹ hoặc nặng rồi cho Tesseract đọc lại.

Các báo cáo của cùng một công ty thường lặp lại mẫu trình bày qua nhiều năm. Nếu chia ngẫu nhiên từng dòng, mô hình có thể gặp lại mẫu đã học khi làm bài kiểm tra. Vì vậy, nhóm tách theo mã chứng khoán, xét cả quan hệ sở hữu và loại các dòng trùng.

Hai tập kiểm tra cộng lại có 5.100 dòng từ 23 doanh nghiệp. Nhóm còn kiểm tra riêng 299 dòng từ các bản quét thực tế.

### Trang 4 · 1:55–2:40 · Mô hình và cấu hình huấn luyện

*Chỉ hai mô hình bên trái, sau đó chỉ hàng số lượt mẫu ở bảng bên phải.*

Cùng nhận một dòng bị lỗi nhưng hai mô hình xử lý theo hai cách khác nhau. ByT5-base đọc cả dòng bằng bộ mã hóa, rồi dùng bộ giải mã để viết lại dòng đã sửa. Mô hình đọc từng byte, nên các chữ như “a”, “á” và “ạ” có cách biểu diễn khác nhau.

Qwen3.5-0.8B chỉ có bộ giải mã. Nhóm đưa cho mô hình một yêu cầu sửa lỗi ngắn kèm theo dòng OCR.

Để so sánh, nhóm tinh chỉnh toàn bộ trọng số của cả hai mô hình trên cùng dữ liệu. Mỗi mô hình chạy ba lần với ba seed khác nhau. Mỗi lần có 240 nghìn lượt mẫu, tính cả những mẫu lặp lại.

### Trang 5 · 2:40–3:25 · Lớp bảo vệ số liệu

*Lần lượt chỉ 2O24, B09-DN và 1,250 trong bảng.*

Trong ví dụ đầu tiên, ký tự đứng sau số 2 là chữ O. Đổi chữ O thành số 0 thì ta có năm 2024. Bộ lọc cho phép cách sửa này vì kết quả phù hợp với định dạng số.

Nhưng với B09-DN, chữ B là một phần của mã biểu mẫu. Nếu cứ thấy chữ giống số là thay, mã này sẽ thành một mã khác. Tương tự, đổi dấu phẩy thành dấu chấm có thể làm người đọc hiểu sai số tiền.

Bảng này minh họa cách lọc đề xuất khi đánh giá mô hình. Khi đưa vào ứng dụng, nhóm còn yêu cầu người dùng xác nhận từng thay đổi liên quan đến số liệu.

### Trang 6 · 3:25–4:10 · Thước đo và quy trình đánh giá

Giả sử bản gốc có 100 ký tự và cần thêm, xóa hoặc thay tổng cộng ít nhất 5 ký tự để đưa kết quả về đúng bản gốc. Khi đó, tỷ lệ lỗi ký tự, gọi tắt là CER, bằng 5%. Chỉ số này càng thấp càng tốt.

Tuy nhiên, nhầm một chữ số trong khoản tiền và thiếu một dấu tiếng Việt đều có thể chỉ tính là một lỗi. Vì thế, nhóm đo riêng lỗi dấu, độ chính xác của số liệu, khả năng khôi phục thuật ngữ và cả số dòng vốn đúng mà mô hình lại sửa sai.

Nhóm chọn cấu hình trên tập xác thực. Khi kiểm định, các dòng trong cùng một báo cáo được xét cùng nhau vì chúng thường có chung bố cục.

### Trang 7 · 4:10–5:05 · Kết quả chính

*Chỉ biểu đồ bên trái. Cột xám là OCR ban đầu, xanh là ByT5 và cam là Qwen. Ba biểu đồ có thang đo khác nhau.*

Ở nhóm ảnh nhiễu nặng, ta thấy rõ nhất sự khác biệt. Với tiếng Việt, tỷ lệ lỗi ban đầu là 11,92%. Sau khi dùng ByT5-base và bộ lọc, tỷ lệ này còn 5,88%. Với tiếng Anh, con số tương ứng giảm từ 8,97% xuống 4,53%. Như vậy, ở cả hai ngôn ngữ, tỷ lệ lỗi đều giảm khoảng một nửa.

Ở biểu đồ giữa, ảnh ít nhiễu hơn nên OCR vốn đã đọc khá tốt. Lúc này, điều cần chú ý là mô hình có gây thêm lỗi hay không.

Sang biểu đồ bên phải, với bản quét tiếng Việt, ByT5 vẫn giảm tỷ lệ lỗi từ 2,59% xuống 1,39%. Tuy nhiên, số tài liệu quét còn ít, đặc biệt là ở tiếng Anh.

### Trang 8 · 5:05–5:50 · So với hậu xử lý bằng luật

*Chỉ hàng VI nặng, rồi chỉ dòng kết luận ở cuối trang.*

Câu hỏi đặt ra là nếu chỉ dùng luật thì có đủ không. Nhóm em làm một hệ thống thuần luật: chuẩn hoá Unicode, sửa chữ O thành số 0 trong số, và thay từ theo từ điển học từ chính dữ liệu huấn luyện. Ở tiếng Việt nhiễu nặng, luật giảm lỗi ký tự khoảng 2 điểm, ByT5 giảm khoảng 6 điểm, tức gấp khoảng ba lần. Ở tiếng Anh nhiễu nhẹ, luật còn làm lỗi tăng lên.

Nhóm em kiểm định ghép cặp theo từng tài liệu, giống cách làm với các giả thuyết chính. Lấy trung bình ba seed, ByT5 thấp hơn luật ở mọi tài liệu kiểm tra, giá trị p sau hiệu chỉnh Holm không quá 6,1 nhân 10 mũ âm 5. Đây là câu trả lời cho câu hỏi mô hình có đóng góp thật so với luật hay không.

### Trang 9 · 5:50–6:40 · Kiểm định và mô hình chưa tinh chỉnh

*Chỉ hàng H5, H6 bên trái rồi chuyển sang cột tiếng Việt nhiễu nhẹ bên phải.*

Nếu bỏ bộ lọc thì ByT5 còn lợi thế không? Ở hàng H5, H6, nhóm so sánh trực tiếp đầu ra của hai mô hình trên ảnh nhiễu nặng. Tính trung bình theo báo cáo, CER của ByT5 vẫn thấp hơn Qwen 2,69 điểm phần trăm ở tiếng Việt và 2,36 điểm ở tiếng Anh.

Bên phải là kết quả của các mô hình có sẵn. Nhóm dùng một tập nhỏ hơn nên tỷ lệ lỗi ban đầu khác trang trước. Với tiếng Việt nhiễu nhẹ, Qwen bản 2B chưa tinh chỉnh làm tỷ lệ lỗi tăng từ 1,31% lên 3,01%.

**Chuyển lời** — Vậy ByT5 sửa tốt những lỗi nào? Liệu có thể giao hẳn việc sửa số tiền cho mô hình? Em xin mời bạn cùng nhóm trình bày tiếp.

## Người 2 · Những lỗi sửa được và những chỗ cần người duyệt

### Trang 10 · 6:40–7:25 · Khôi phục dấu tiếng Việt

*Chỉ biểu đồ cột trước, sau đó chuyển sang đường màu xanh bên phải.*

Em xin bắt đầu với dấu tiếng Việt. Chẳng hạn, chỉ cần thiếu dấu nặng, “lợi nhuận” sẽ thành “lợi nhuân”. Với ảnh nhiễu nặng, ByT5-base đưa tỷ lệ âm tiết sai dấu từ 11,60% xuống 2,57%.

Có một điểm khá thú vị ở Qwen. Trước khi lọc, tỷ lệ sai dấu chỉ là 1,67%. Nhưng Qwen thường viết lại nhiều chỗ trong cùng một câu. Khi bộ lọc chặn cả đề xuất, những dấu được sửa đúng cũng bị bỏ theo. Vì thế tỷ lệ sai dấu sau lọc tăng lên 8,54%.


### Trang 11 · 7:25–8:15 · Bảo toàn số liệu và thuật ngữ

*Chỉ cột VI nặng. Đọc nhóm hàng “Hỏng số” trước, rồi quay lên NumAcc.*

Ở đây có hai con số dễ khiến mình thắc mắc. Nếu tỷ lệ làm hỏng số là 0%, vì sao tỷ lệ số đúng chỉ đạt 67,33%?

Hai chỉ số này trả lời hai câu hỏi khác nhau. Với những số OCR đã đọc đúng, ByT5 sau khi lọc không làm sai thêm số nào trên tập này. Nhưng nếu OCR đã đọc sai ngay từ đầu, bộ lọc có thể giữ lại cả lỗi đó. Chẳng hạn, năm 4023 ở đầu bài vẫn là một dãy chữ số hợp lệ.

Trước khi lọc, tỷ lệ số đúng đạt 79,42%, nhưng mô hình cũng sửa sai 0,80% số vốn đúng. Đó là lý do nhóm vẫn để người dùng đối chiếu số liệu. Còn với thuật ngữ tài chính, tỷ lệ khôi phục đúng tăng từ 46,78% lên 79,44%.

### Trang 12 · 8:15–8:45 · Tích chập động ngắn

*Chỉ hai cột tích chập tĩnh và DSC trong nhóm tiếng Việt.*

Nhiều lỗi OCR chỉ nằm ở vài ký tự cạnh nhau. Nhóm muốn biết nếu bộ lọc thay đổi theo từng đoạn văn bản thì mô hình có nhận ra những lỗi này tốt hơn không.

Nhóm thử trên ByT5-small. Hai cột cần so sánh ở đây là tích chập tĩnh và tích chập động, gọi tắt là DSC. Với tiếng Việt nhiễu nặng, chênh lệch trung bình chỉ khoảng 0,07 điểm phần trăm. Giá trị p là 0,35 nên nhóm chưa có đủ bằng chứng để kết luận DSC tốt hơn tích chập tĩnh.

### Trang 13 · 8:45–9:20 · Sửa lỗi ngữ pháp

*Biểu đồ tiếng Anh ở bên trái, tiếng Việt ở bên phải. Điểm F0.5 càng cao càng tốt.*

Nếu bản gốc đã sai ngữ pháp và máy đọc đúng từng chữ, ta có nên sửa câu đó không? Câu trả lời còn tùy người dùng muốn chép lại tài liệu hay muốn biên tập câu văn. Vì thế nhóm đánh giá riêng khả năng sửa ngữ pháp trên FinGram.

Nhóm chấm được 390 câu, gồm 200 câu tiếng Việt và 190 câu tiếng Anh. Ở tiếng Anh, ByT5-base đã tinh chỉnh đạt khoảng 0,59 điểm F0.5. Ở tiếng Việt, Qwen bản 2B đứng đầu với gần 0,50 điểm, nhưng lại sửa nhầm 14% số câu vốn đúng. Rủi ro này ảnh hưởng trực tiếp đến cách nhóm thiết kế ứng dụng.

### Trang 14 · 9:20–10:00 · Tiêu chí triển khai

*Chỉ hàng C6 và hai tỷ lệ 15,4% và 28,9%.*

Để kiểm tra mô hình có sửa quá tay hay không, nhóm dùng 128 dòng mà máy đã đọc đúng, nhưng trong bản gốc có lỗi ngữ pháp. Nếu người dùng chỉ yêu cầu sửa OCR thì cả 128 dòng này đều nên được giữ nguyên.

ByT5 vẫn thay đổi trung bình 15,4% số dòng, còn Qwen thay đổi 28,9%. Cả hai đều vượt ngưỡng 5%. Đây là tiêu chí duy nhất trong bảy tiêu chí mà ByT5 chưa đạt.

Vì vậy, nhóm tách phần sửa ngữ pháp khỏi phần sửa OCR. Với số liệu, đơn vị và từ viết tắt, ứng dụng cũng dành quyền quyết định cho người dùng. Em xin minh họa ngay trên màn hình.

### Trang 15 · 10:00–11:20 · Demo ứng dụng web

*Trước buổi bảo vệ chạy `python tools/setup.py` (phải in dòng “Sẵn sàng chạy demo.”), rồi mở ứng dụng bằng `demo/start.ps1`.*

**9:45–10:05** — *Chuyển sang ứng dụng. Tải ảnh `demo/fixtures/report-vi.png`. Ở thanh bên trái chọn Tiếng Việt, bộ OCR “Tự động”, mô hình “ByT5-base (fine-tune)”, rồi bấm “Phân tích BCTC”.*

Ứng dụng nhận ảnh hoặc PDF. Ở bước OCR, PP-OCRv5 tìm dòng và đọc số, VietOCR đọc lại chữ tiếng Việt. Dòng ghi trên đầu bảng cho biết bộ OCR và mô hình đã dùng.

**10:05–10:35** — *Mở tab “Rà soát chữ”. Chỉ một dòng, đọc chữ trước và sau khi sửa, bấm A để xác nhận.*

Dòng mô hình đã sửa đứng đầu danh sách; ký tự mô hình thêm tô tím, ký tự OCR đọc sai gạch đỏ. Bấm vào dòng thì trang gốc cuộn tới đúng chỗ đó, và trên ảnh trang các chỗ mô hình sửa có khung tím. Mô hình chỉ sửa dòng có độ tin cậy OCR thấp hoặc dòng tiếng Việt mất hết dấu; ô chỉ chứa số không đi qua mô hình.

**10:35–11:10** — *Đổi mô hình sửa chữ sang “Không sửa”, bấm “Phân tích BCTC” lại để so với kết quả có ByT5.*

Với “Không sửa”, mô hình không chạy, ta thấy đúng chữ OCR đọc ra và khung tím biến mất. OCR đã lưu nên đổi mô hình chỉ mất vài giây. Dù chọn mô hình nào, các con số 2024, 100 và 15 vẫn giữ nguyên.

**Dự phòng** — *Nếu ứng dụng không mở được hoặc chờ quá 15 giây, dùng ảnh ở trang 15.*

## Người 3 · Số hoá và kiểm tra BCTC

### Trang 16 · 11:20–12:00 · Quy trình số hoá

*Chỉ lần lượt năm bước bên trái, rồi chỉ ô đỏ và nút đề xuất trong ảnh bên phải.*

Sửa từng dòng chữ vẫn chưa trả lời câu hỏi người dùng cần nhất: các con số sau OCR có đúng không. Vì vậy nhóm em làm thêm một quy trình đầy đủ cho báo cáo scan. Máy đọc trang, dựng lại bảng theo mã chỉ tiêu, ByT5 chỉ sửa dòng chữ, còn số liệu được kiểm tra bằng các phương trình kế toán, ví dụ tổng tài sản phải bằng tài sản ngắn hạn cộng dài hạn.

Khi một phương trình lệch, ô liên quan được tô đỏ. Nếu chỉ có đúng một cách sửa làm mọi phương trình khớp lại, ứng dụng đề xuất cách sửa đó để người dùng bấm áp dụng.

### Trang 17 · 12:00–12:50 · Phát hiện số đọc sai

*Chỉ dòng "Kiểm tra ký hiệu" ở bảng trái, rồi chỉ dòng "Luật" ở bảng phải.*

Ở phần chữ, luật thua ByT5. Với số liệu thì ngược lại, luật kế toán lại là lựa chọn tốt nhất. Trên bảng lấy từ PDF số của 38 báo cáo chưa dùng để huấn luyện, nhóm em làm sai một hoặc hai ô số. Bộ kiểm tra phương trình bắt được 99,2% ca lỗi và không báo nhầm bảng đúng nào. Con số 89,4% là khi biết trước ô nào máy đọc kém tin cậy, nên đó là cận trên. Với ảnh nhiễu nặng, OCR đọc mất nhiều ô hơn nên tỷ lệ bắt được còn 59,6%.

Với bảng thuyết minh không có mã chỉ tiêu, nhóm em so luật với gpt-4.1-mini. Luật sửa đúng nhiều nhất và không tốn tiền; gpt-4.1-mini vừa tốn tiền vừa đề xuất sai tới 86%. Vì vậy ứng dụng để Transformer sửa chữ và để luật kế toán kiểm tra số.

### Trang 18 · 12:50–13:40 · Fine-tune theo bộ OCR triển khai và thử 8 BCTC

*Chỉ dòng "Dòng bị làm xấu" bên trái, rồi chỉ "529 khớp" bên phải.*

ByT5 ban đầu học trên lỗi giả lập, nên với lỗi của bộ OCR dùng trong ứng dụng nó làm xấu 12,5% số dòng. Nhóm em cho mô hình đã fine-tune học tiếp trên lỗi của PP-OCRv5 + VietOCR, đọc từ ảnh trang có thêm nhiễu, tỷ lệ này giảm còn 3,75% mà kết quả cũ gần như giữ nguyên.

Chạy thử trên 8 báo cáo scan thật thuộc tập huấn luyện, lượt đầu còn nhiều phương trình lệch. Nhóm em xem từng trang và thấy lỗi chính nằm ở bước dựng bảng, khi nhãn bị xuống dòng thì số bị bỏ. Sau khi sửa, 529 trên 574 phương trình khớp, tức 92,2%.

### Trang 19 · 13:40–14:40 · Kết luận, hạn chế và hướng phát triển

Quay lại ví dụ đầu bài, nếu OCR đọc năm 2023 thành 4023, ta vẫn cần bản gốc để xác nhận. Một dòng riêng lẻ đôi khi không đủ thông tin để mô hình sửa đúng.

Nhóm em chọn ByT5-base vì khi ảnh nhiễu nặng, mô hình giảm khoảng một nửa tỷ lệ lỗi ký tự ở cả hai ngôn ngữ. Với số liệu, phương trình kế toán giúp người dùng biết ô nào cần đối chiếu, thay vì phải soát lại toàn bộ báo cáo.

Tiếp theo, nhóm muốn thử thêm nhiều bản quét, tận dụng thông tin từ các ô bên cạnh trong bảng và bổ sung ví dụ để mô hình học khi nào nên giữ nguyên câu.

### Trang 20 · 14:40–15:00 · Kết thúc

Cảm ơn thầy và các bạn đã lắng nghe! Nhóm em xin nhận câu hỏi và góp ý của thầy cùng các bạn.

---

## Ghi chú khi hỏi đáp

*Phần này để tra cứu, không đọc trong 15 phút trình bày.*

| Câu hỏi | Gợi ý trả lời |
|---|---|
| Vì sao lấy 11,92 trừ 5,88 lại khác 6,02 ở H1? | Trang 7 tính CER gộp theo ký tự. H1 ở trang 9 lấy trung bình chênh lệch theo từng tài liệu. Báo cáo dài có trọng số khác nhau trong hai cách tính. |
| “0 số bị đổi sai” ở trang 11 nghĩa là gì? | Trên tập kiểm tra, ByT5 sau lọc không đổi sai số nào OCR đã đọc đúng. Độ chính xác của toàn bộ số còn phụ thuộc lỗi OCR ban đầu. Trên 80 dòng OCR thật của tập phát triển có 1 dòng đổi giá trị; trong ứng dụng, ô số không đi qua mô hình. |
| ByT5 hơn luật có ý nghĩa thống kê không? | Có. Kiểm định đổi dấu ghép cặp theo tài liệu, như các giả thuyết H1-H9, trên năm phép so (CER VI/EN nặng và nhẹ, lỗi dấu VI nặng). Mọi phép so đều bác bỏ H0, p sau Holm không quá 6,1·10⁻⁵. Đây là phân tích bổ sung, không thuộc chín giả thuyết ghi trước. |
| DSC được so với mô hình nào? | Kiểm định D1 so sánh DSC với tích chập tĩnh trên ByT5-small qua 6 cặp chạy. Khoảng tin cậy 95% từ −0,43 đến +0,31 điểm phần trăm, bao gồm 0. |
| Vì sao dùng F0.5 cho ngữ pháp? | Thước đo này ưu tiên độ chính xác của các đề xuất. Trong báo cáo tài chính, sửa nhầm câu đúng có thể làm thay đổi ý của tác giả. |
| C6 xét tỷ lệ trung bình hay cận trên? | Bảng hiển thị tỷ lệ trung bình. Quyết định đạt yêu cầu xét cận trên so với ngưỡng 5%. Cận trên của ByT5 là 22,0% và của Qwen là 38,5%. |
| Ứng dụng dùng bộ OCR nào? | Mặc định PP-OCRv5 tìm dòng và đọc số, VietOCR đọc chữ tiếng Việt; thiếu PaddleOCR thì dùng RapidOCR kết hợp VietOCR và hiện cảnh báo. Người dùng chọn được bộ OCR khác trên thanh bên trái. Tesseract chỉ dùng để tạo dữ liệu thí nghiệm. |
| Vì sao không chỉ dùng luật? | Trang 8: với chữ, luật học từ cùng dữ liệu chỉ giảm khoảng một phần ba mức ByT5 giảm. Trang 17: với số, nhóm dùng chính luật kế toán vì nó tốt hơn LLM. Hai phần bổ sung cho nhau. |
| Vì sao chọn PP-OCRv5 + VietOCR khi RapidOCR + VietOCR có CER thấp hơn? | Bộ OCR được chốt trên tập phát triển ở chế độ cắt dòng, nơi PP-OCRv5 + VietOCR đọc đúng số 90,5% so với 76,2%. Trên tập xác nhận 4 công ty, khác biệt CER không có ý nghĩa (p = 0,375) và PP-OCRv5 + VietOCR có lỗi dấu thấp nhất. |
| 89,4% sửa đúng có dùng được ngay không? | Không. Đó là cận trên khi giả định ô sai có độ tin cậy thấp. Không dùng độ tin cậy, tỷ lệ là 58,6%; các ca còn lại ứng dụng để người dùng chọn. |
| Tập chọn checkpoint fine-tune có độc lập với heldout không? | Dữ liệu huấn luyện không có công ty heldout hay kiểm tra. Tập xác thực cũ dùng để chọn checkpoint có 4 công ty thuộc heldout mới; kết quả kiểm tra kế toán trên heldout không dùng ByT5 nên không bị ảnh hưởng. |

## Tệp đối chiếu trong dự án

- Trang 2–6 dùng [nguồn slide](main.tex), [quy trình đánh giá](../docs/eval_protocol_v2.md) và [quy tắc bảo vệ](../src/guardrails.py).
- Trang 7–10 dùng [kết quả chính](../results/v2/analysis/main_comparison.csv), [bản quét](../results/v2/analysis/scan_results.csv), [lỗi dấu](../results/v2/analysis/diacritics.csv), [đường học](../results/v2/analysis/rq3b_learning_curve.csv) và [số liệu, thuật ngữ](../results/v2/analysis/numbers_terms.csv).
- Trang 8 và 11–13 dùng [kiểm định](../results/v2/analysis/hypothesis_results.csv), [FinGram](../results/v2/analysis/grammar_fingram.csv) và tập kiểm tra [tiếng Việt](../data/v2/fingram_test_vi.jsonl), [tiếng Anh](../data/v2/fingram_test_en.jsonl).
- Trang 14 dùng [sửa lỗi chọn lọc](../src/fin2/postocr.py), [chọn bộ OCR](../src/fin2/service.py) và [kiểm thử giao diện](../demo/web/e2e/workbench.spec.ts).
- Trang 15–18 dùng [đường cơ sở luật](../results/v3/rule_baseline), [kiểm tra B01-B03](../results/v3/fintable_check_A.json), [bảng thuyết minh](../results/v3/fintable_notes_test.json), [so sánh OCR](../results/v3/ocr_compare_scan_eval_vi.json) và [kết quả fine-tune](../results/v3/finetune_byt5_result.json).
