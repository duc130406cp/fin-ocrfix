# Phản biện dự án fin-ocrfix — 12/12/2026

Đây là bản phản biện trước cải thiện, được giữ để truy vết quyết định. Trạng thái
sau triển khai và các kiểm chứng thực tế nằm trong `docs/validation.md`; báo cáo
tích hợp nằm trong `report/`. Các mục P0/P1 dưới đây không còn mặc nhiên là việc
chưa làm ở phiên bản hiện tại.

Phạm vi: đánh giá repository tại commit `31d6e51`, đối chiếu `references/Plan4project.pdf`, mã nguồn, dữ liệu QA, predictions, bảng kết quả, bản nháp báo cáo và demo Next.js/FastAPI. Đây là phản biện kỹ thuật/học thuật, không phải điểm chấm chính thức. Chưa kiểm tra được nội dung Overleaf, slide ngoài repo hoặc toàn bộ inference GPU qua trình duyệt.

Không sửa source/target, prompt, predictions, metric chính thức hoặc bảng kết quả. Các phép phân tích bổ sung chỉ đọc đầu ra đã có. Số liệu hỗ trợ nằm ở [reviewer_audit_2026-12-12.json](review/reviewer_audit_2026-12-12.json).

## 1. Nhận định của reviewer

Dự án có nền tảng tốt để đạt điểm cao: bài toán rõ, miền tài chính tạo ra yêu cầu đánh giá cụ thể, dữ liệu hai ngôn ngữ có truy vết, ma trận đối chứng đầy đủ, có baseline không sửa, có gắn nhãn chéo và bộ kiểm thử đáng kể. Chuyển frontend sang Next.js đã được thực hiện, backend Python dùng lại các hàm inference hiện có.

Điểm nghẽn lớn nhất hiện nay là **độ chính xác của diễn giải kết quả và sự nhất quán giữa các đầu ra**. Có chỗ bảng đúng nhưng câu kết luận sai; demo, báo cáo và metadata chưa diễn đạt cùng một khái niệm. Đây là các vấn đề có thể bị hỏi sâu khi bảo vệ.

Để đạt mức xuất sắc, cần biến dự án thành một nghiên cứu đánh giá có thể kiểm tra lại: kết luận gắn với bằng chứng, nhận diện rõ trường hợp mô hình có ích/có hại, báo cáo sai số và giới hạn, cung cấp quy trình tái chạy cùng demo đáng tin cậy. Kết quả mô hình thấp không tự động làm đồ án thấp điểm; diễn giải quá mức và thiếu kiểm chứng mới làm suy yếu đóng góp.

## 2. Bằng chứng đã xác minh

| Hạng mục | Kết quả kiểm tra |
|---|---|
| Dữ liệu | 20 PDF nguồn, 10 doanh nghiệp, 1.600 dòng gốc; 3.200 bản ghi light/heavy gồm dev và test |
| Ma trận | Đủ 18 file predictions; không thiếu/trùng ID, không lệch source so với gold |
| Chấm lại | Tính lại toàn bộ 18 cấu hình bằng evaluator hiện tại, mọi ô trong summary khớp |
| QA | 5 phiếu × 40 lượt chấm; 100 dòng, 2 người/dòng; 6 bất đồng đã có quyết định; nhãn cuối khớp hai file test |
| Phân tích | Đã có RQ1–RQ4, bảng theo loại lỗi và ví dụ định tính |
| Kiểm thử | 127 test Python, 10 subtest; 21 test frontend đạt |
| Frontend | Lint, TypeScript, production build Next.js đều đạt |
| Giới hạn kiểm chứng | Các test API hiện dùng baseline; kết quả trên chưa chứng minh toàn bộ model GPU chạy ổn xuyên suốt qua trình duyệt |

Các kết quả kiểm thử trên được thực hiện trong lượt rà soát hiện tại của cuộc hội thoại. Chưa chạy lại toàn bộ pipeline tạo ảnh/OCR và inference mô hình.

## 3. P0 — Sửa kết luận về lỗi số trước khi nộp

`docs/r3_report_draft.md` suy từ `fix_SO = 0%` sang kết luận mô hình ngôn ngữ thuần văn bản không thể khôi phục chính xác số OCR sai. Suy luận này không hợp lệ vì:

1. `fix_SO` yêu cầu **prediction khớp toàn bộ target** trên dòng có nhãn SO. Mô hình sửa được số nhưng còn sai một dấu câu vẫn bị tính là không sửa đúng dòng.
2. Tập theo nhãn SO chỉ có 9 dòng VI heavy và 3 dòng EN heavy. Nhãn đa loại chồng lấn; đây không phải tỷ lệ sửa từng sự kiện số độc lập.
3. Có phản ví dụ ngay trong predictions đầy đủ. Trên VI heavy, Qwen basic đưa tập số từ sai về đúng ở **11/200 dòng có số**, nhưng cũng đưa **5 dòng vốn có tập số đúng thành sai**. Strict có 10 dòng phục hồi và 4 dòng mất tính đúng. Các con số này dùng đúng định nghĩa so tập số hiện hành, không chứng minh đúng dấu âm, đơn vị, thứ tự hay vai trò ngữ nghĩa.

Ví dụ `vi_8a5413b452e4c8ed_heavy`:

- OCR: `Mệnh giá cổ phiếu: 10:000 đồng trên một cổ phiếu:`
- Target: `Mệnh giá cổ phiếu: 10.000 đồng trên một cổ phiếu.`
- Qwen basic: `Mệnh giá cổ phiếu: 10.000 đồng trên một cổ phiếu`

Số được phục hồi, nhưng toàn dòng chưa khớp vì thiếu dấu chấm cuối. Ví dụ này không thuộc mẫu QA SO; nó minh họa trực tiếp vì sao không thể dùng exact-fix của mẫu QA để kết luận toàn bộ mô hình không sửa được số.

Trên EN heavy, Qwen basic phục hồi tập số ở 3 dòng và làm mất tính đúng của tập số ở 1 dòng trước đó đúng.

**Cách viết thay thế:** “Không mô hình nào khôi phục nguyên văn toàn dòng trên 12 dòng QA heavy mang nhãn SO. Trên toàn bộ tập có số, một số lỗi số được sửa đúng, nhưng mô hình cũng tạo lỗi mới; chưa có cơ sở coi hậu xử lý thuần văn bản là cơ chế khôi phục số liệu đáng tin cậy.”

Lưu ý: số dòng mất tính đúng toàn bộ tập số khác `broken_valid_numbers`. Chỉ số thứ hai còn bắt được trường hợp làm mất một số đúng ở dòng vốn đã có một số khác sai.

## 4. P0 — Thống nhất khái niệm số liệu giữa demo và báo cáo

Hiện có ba cách xét:

| Nơi | Quy tắc |
|---|---|
| `metrics.number_preservation` | So **set** chuỗi số prediction với target; bỏ qua thứ tự và số lần lặp |
| `demo.line_stats` | So **list** số theo thứ tự; `numbers_wrong` chỉ bật khi số thay đổi so với source và chưa khớp target |
| `demo/web/lib/diff.ts` | Dùng đếm số lần xuất hiện để đánh dấu số mới sai; đây là thuật toán trực quan hóa, không phải cùng metric offline |

Vì vậy “cùng regex” không đồng nghĩa “cùng định nghĩa”. Có trường hợp thực: `vi_ed140d192f08c269_light` bị Qwen lặp ngày `01/3/2024` hai lần. Metric set vẫn cho bảo toàn; demo gắn `numbers_wrong=True`.

Ngoài ra, `numbers_wrong` hiện có thể gán “làm sai số liệu” cho một dòng mà mô hình **sửa được một phần lỗi số có sẵn**, nhưng còn một lỗi khác. Nhãn này không đủ để chứng minh mô hình làm hỏng số vốn đúng.

**Cải thiện:** dùng tên và trường riêng cho “số thay đổi so với OCR”, “tập số khớp đáp án”, “còn lỗi số”, “làm mất số vốn đúng”, “thứ tự/số lần lặp không khớp”. Nếu hiển thị chỉ số trong báo cáo thì gọi đúng hàm R5. Vòng tô màu vẫn có thể dùng căn chỉnh riêng, nhưng tài liệu cần nói rõ mục đích khác nhau.

Thêm kiểm thử hợp đồng Python/frontend bằng các trường hợp có ý nghĩa: lặp ngày, đảo hai năm, sửa một số nhưng còn số khác sai, mất một số đúng, số sai được giữ nguyên. Đây là kiểm thử cần thiết vì đã có sai khác thực, không phải viết test cho đủ số lượng.

## 5. P0 — Trường hợp suy biến của Cohen’s kappa

`cohen_kappa` trong `src/r1_qa_and_stats.py` trả 1.0 nếu hai người chấm cùng gán một lớp duy nhất. Với `reject`, toàn bộ nhãn đều 0 nên xác suất đồng thuận kỳ vọng và quan sát đều bằng 1:

`kappa = (po - pe) / (1 - pe) = 0 / 0`.

Nên báo **agreement = 100%; kappa = N/A do không có biến thiên nhãn**, thay vì diễn giải kappa=1 như bằng chứng vượt mức đồng thuận ngẫu nhiên. Các kappa theo DAU/KT/SO/TACH/MAT có biến thiên nhãn là câu chuyện riêng.

Docstring của hàm hiện đã nói trả None khi mẫu suy biến, nhưng nhánh xử lý lại trả 1.0. Cần sửa cách báo cáo và kiểm thử nhánh này. Nếu giữ một quy ước riêng thì phải ghi rõ đó là quy ước, không dùng để suy luận chất lượng QA. Tham khảo [định nghĩa Cohen’s kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).

## 6. Thiết kế dữ liệu: tốt trong phạm vi, cần giới hạn tuyên bố

### 6.1. Không đồng nhất với đánh giá trên doanh nghiệp mới

Dev/test chia theo dòng; cùng doanh nghiệp có thể xuất hiện ở hai tập. Không có fine-tune nên đây không phải rò rỉ train/test theo nghĩa thông thường, nhưng vẫn hạn chế tuyên bố về chuyển miền/doanh nghiệp chưa gặp. Các dòng kế toán còn có mẫu câu lặp.

Kiểm tra bổ sung bằng `rapidfuzz.fuzz.ratio >= 90` giữa target của 50 dòng gốc dev và target test tìm được **4 target dev VI có ít nhất một target test gần giống**; EN không có trường hợp vượt ngưỡng này. Ví dụ một cặp đạt khoảng 96%:

- Dev: `Biến động của dự phòng giảm giá hàng tồn kho trong năm như sau:`
- Test: `Biến động về dự phòng giảm giá hàng tồn kho trong năm như sau:`

Đây là dấu hiệu văn bản khuôn mẫu, **không tự động chứng minh rò rỉ few-shot hay làm vô hiệu tập test**. Không xóa các dòng này khỏi tập đã chốt. Có thể bổ sung sensitivity analysis trên phần ít trùng mẫu, giữ bảng toàn tập làm kết quả chính và công bố tiêu chí trước khi diễn giải.

### 6.2. 3.200 bản ghi không phải 3.200 đơn vị độc lập

Light/heavy dùng cùng dòng gốc, phải luôn đi cùng nhau khi resampling/chia dữ liệu cho phép so sánh gộp. Khi báo quy mô cần ghi cả 1.600 dòng gốc và 3.200 bản ghi OCR; test là 1.000 VI + 500 EN dòng gốc, không nhân đôi số mẫu độc lập.

### 6.3. PDF số và QA không chứng minh ground truth tuyệt đối

Lớp text PDF là nguồn tham chiếu thuận tiện, vẫn có thể có glyph sai, thứ tự sai, nội dung tác giả đánh máy sai hoặc crop dính dòng. QA 100 dòng với 0 dòng bị loại là bằng chứng trong mẫu đó, không chứng nhận toàn bộ dữ liệu đúng 100%. Nên thay “ground truth chính xác tuyệt đối” bằng “tham chiếu từ lớp text PDF, đã kiểm tra trên mẫu QA”.

Một vài target có lặp từ hoặc là mảnh câu; nhiệm vụ là khôi phục nguyên văn, nên sửa ngữ pháp gốc có thể bị tính sai. Phải tuyên bố điều này từ đầu báo cáo.

### 6.4. Nhiễu mô phỏng và scan thật

Không được suy từ benchmark mô phỏng ra hiệu năng trên mọi bản scan. Tính thực tế có thể tăng bằng một mẫu kiểm tra ngoài gồm vài chục dòng scan thật, người chép đối chiếu, đánh giá riêng; đây là mở rộng tùy chọn. Không cần dựng lại benchmark chính và không cần xử lý bảng phức tạp ngoài phạm vi.

## 7. So sánh mô hình: tránh suy luận nguyên nhân từ ma trận đối chứng

Đồ án so sánh **các checkpoint/cấu hình cụ thể**, không cô lập hiệu ứng nhân quả của kiến trúc:

- Hai seq2seq VI và CoEdIT EN khác nhau về kích thước, dữ liệu và tác vụ huấn luyện.
- Qwen nhận chỉ dẫn khôi phục nguyên văn và few-shot; CoEdIT nhận chỉ dẫn sửa ngữ pháp.
- Các dòng vật lý chưa hoàn chỉnh gây lệch so với nhiệm vụ GEC.
- VI/EN không phải một tập câu dịch song song được khớp hoàn toàn; baseline EN light tốt hơn VI light đáng kể. Không dùng CER/WER thô để kết luận “mô hình hiểu tiếng Anh tốt hơn tiếng Việt” mà thiếu kiểm soát mức khó.

Nên viết “trong cấu hình và dữ liệu khảo sát” thay cho “LLM tốt hơn seq2seq” nói chung. Cần bảng model gồm base, số tham số, dữ liệu/tác vụ huấn luyện đã công bố, prefix/prompt, max input/output, decoding, dtype, môi trường.

CoEdIT là một hệ thống biên tập văn bản theo chỉ dẫn; việc nó thiên về sửa câu là phù hợp thiết kế của mô hình. Có thể nêu đây là giả thuyết giải thích, rồi đếm lỗi viết hoa/dấu câu/viết lại để hỗ trợ, thay vì gọi là nguyên nhân đã chứng minh. Xem [bài báo CoEdIT](https://aclanthology.org/2023.findings-emnlp.350/).

Thêm một phân tích phụ CER/WER không phân biệt hoa thường/bỏ dấu câu có thể giúp đo phần mất điểm do định dạng; vẫn giữ chuẩn nguyên văn làm kết quả chính vì đó là mục tiêu ban đầu. Không thay metric chính sau khi đã thấy kết quả.

## 8. Độ bất định: các chênh lệch nhỏ chưa đủ để xếp hạng tuyệt đối

Phân tích bổ sung: **paired cluster bootstrap theo doc_id**, 10 tài liệu/ngôn ngữ, 10.000 lượt, seed 42; ở mỗi lượt lấy 10 cluster có hoàn lại, dùng cùng trọng số cho hai hệ thống. CER/WER tính lại bằng tổng edit distance / tổng độ dài tham chiếu, không lấy trung bình tỷ lệ từng dòng.

Đây là kiểm tra thăm dò trên 10 cluster đã quan sát, không phải chứng minh tổng quát hóa sang doanh nghiệp mới. Khoảng percentile 95% dưới đây chưa hiệu chỉnh cho nhiều phép so sánh; số cluster nhỏ nên cần diễn giải thận trọng. Paired bootstrap trong đánh giá NLP có nền tảng từ [Koehn, 2004](https://aclanthology.org/W04-3250/); lựa chọn cluster theo tài liệu là điều chỉnh cho cấu trúc dữ liệu hiện tại.

Delta = model trừ baseline, đơn vị **điểm phần trăm**; số âm là tốt hơn.

| So sánh | Delta CER | Khoảng bootstrap 95% | Diễn giải |
|---|---:|---|---|
| VN-Spell-Small VI heavy | -0,594 | [-0,976; -0,239] | Tín hiệu cải thiện ổn định hơn; tốt hơn baseline trên 9/10 tài liệu |
| Qwen basic EN heavy | -0,772 | [-1,718; +0,152] | CER thấp hơn ở điểm ước lượng, nhưng khoảng còn qua 0 |
| Qwen strict EN heavy | -0,604 | [-1,595; +0,620] | Cũng chưa đủ để khẳng định lợi thế CER ổn định theo tài liệu |

Qwen basic EN heavy có **Delta WER = -18,103**, khoảng [-20,752; -15,246]. Vì vậy phải tách kết luận: bằng chứng giảm WER rõ hơn lợi thế CER.

Với strict so basic trên VI heavy, Delta CER = -1,377, khoảng [-4,896; +1,420]. Không nên viết strict vượt trội chắc chắn. Trên EN light, strict tăng CER so basic khoảng +1,112 điểm %, khoảng [+0,338; +1,848]. Kết quả RQ4 là đánh đổi theo tập/metric, không có một prompt thắng mọi mặt.

Không cần chạy mô hình lại để bổ sung các khoảng này. Có thể bổ sung phân tích theo doanh nghiệp, khoảng tin cậy cho CleanBad và bảng tử số/mẫu số để người đọc tự đánh giá độ lớn hiệu ứng.

## 9. Phân tích lợi ích và tác hại: thông tin nên đưa vào báo cáo chính

Chỉ nhìn CER hoặc tỷ lệ sửa đúng không giải thích đủ hành vi. Tách dòng source đúng và source sai:

| Cấu hình | Khôi phục nguyên văn trong nhóm OCR sai | Làm hỏng trong nhóm OCR đúng |
|---|---:|---:|
| VN-Spell-Small VI light | 81/444 | 55/556 |
| BARTpho-v2 VI light | 16/444 | 404/556 |
| Qwen basic VI light | 106/444 | 148/556 |
| CoEdIT EN light | 4/77 | 268/423 |
| Qwen basic EN light | 13/77 | 70/423 |
| VN-Spell-Small VI heavy | 37/932 | 7/68 |
| Qwen basic VI heavy | 67/932 | 13/68 |

Không trừ hai tỷ lệ có mẫu số khác nhau. Có thể tính thêm số dòng khớp toàn bộ sau xử lý để báo tác động ròng theo exact match. Ví dụ VI light, VN-Spell-Small làm số dòng khớp tăng từ 556 lên 582, dù CER tăng. Trên VI heavy, Qwen basic có 122 dòng khớp, cao hơn 98 của Small, nhưng CER lại tệ hơn nhiều. Điều này cho thấy nhiều dòng sửa tốt có thể bị lấn át bởi ít lần sinh sai nặng.

### 9.1. Outlier và lỗi sinh dài

Qwen basic VI heavy có một output dài **1.063 ký tự cho target 123 ký tự**; strict vẫn có output 1.016/124 ký tự. Không thể nói strict đã loại bỏ hiện tượng lặp.

Với Qwen basic VI heavy, 10 dòng có phần tăng edit distance lớn nhất đóng góp **50,64% tổng edit distance tăng thêm ở các dòng bị làm tệ**. Mẫu số ở đây là `sum(max(error_pred - error_source, 0))`, không phải tổng lỗi mô hình hay mức CER tăng ròng.

Nên bổ sung phân bố tỷ lệ độ dài, số output dài bất thường, số dòng chạm trần token, thống kê median/p95 lỗi, các ví dụ xấu có ID. Giữ nguyên outlier trong kết quả chính; nếu có phân tích loại nhóm thì công bố như sensitivity analysis.

### 9.2. Source rỗng và sao chép few-shot

Tập test có 3 source rỗng VI và 1 EN. Ở dòng EN rỗng `en_719aad1bd3c80fe2_heavy`, cả Qwen basic và strict trả lại một câu `Cash comprises ...` từ ví dụ few-shot, khác target. Ở VI rỗng có output chép chỉ dẫn hoặc nhãn prompt.

Đây là bằng chứng lỗi sinh khi thiếu thông tin đầu vào, cần giữ trong bảng chính và minh họa riêng. Một nhánh sản phẩm có thể từ chối hiệu chỉnh đầu vào rỗng/không đủ thông tin; phải tách rõ khỏi kết quả inference gốc.

### 9.3. Lỗi định dạng khác lỗi nội dung

Log Qwen VI heavy có format_error 32/1.000 basic và 30/1.000 strict; VI light 31 và 25/1.000. Output một dòng nhưng lặp nội dung vẫn có thể không bị cờ format_error bắt. Do đó format_error thấp không chứng minh không hallucination. Nên lưu raw output, token count và lý do dừng cho các lượt chạy mới; đầu ra cũ không có raw thì công bố giới hạn.

## 10. Metric miền tài chính: giữ chuẩn chính, bổ sung phép kiểm tra nhạy hơn

`docs/r5_report_draft.md` đã viết khá tốt các giới hạn của metric; nên giữ phần này và đồng bộ sang phần kết quả của R3.

| Metric hiện tại | Giới hạn | Bổ sung có ích |
|---|---|---|
| NumPres theo set | Không bắt mất/lặp/đảo số, dấu âm, ngoặc kế toán; số đúng bị gán nhầm khoản mục vẫn có thể qua | Ordered/multiset number match; ví dụ lỗi dấu/đơn vị; bảng số đúng ban đầu bị hỏng và số sai được phục hồi |
| Chỉ xét has_number | Có thể bỏ qua số do mô hình chèn vào dòng target không có số | Tỷ lệ chèn giá trị số mới trên toàn tập |
| TermPres | Gần với recall thuật ngữ; không phạt chèn thêm và không kiểm tra vai trò ngữ nghĩa | Báo số lượt và số thuật ngữ duy nhất; đếm thuật ngữ bị mất/thêm trong phân tích phụ |
| DER | Chỉ xét âm tiết căn được cùng chữ gốc; mẫu số thay đổi giữa model | Báo n_pairs/coverage cùng CER/WER, không gọi DER thấp là mọi lỗi dấu đã được sửa |
| Fix theo nhãn | Yêu cầu toàn dòng đúng, nhãn chồng lấn và mẫu rất nhỏ | Tên rõ “exact-line fix on lines bearing label”; n/N; phân tích sự kiện lỗi trên mẫu riêng nếu còn thời gian |
| WER VI | Thực chất token theo khoảng trắng, gần âm tiết; dấu câu cũng bị tính | Ghi quy tắc tokenization, tránh so trực tiếp với WER theo từ của bài khác |

Theo phép kiểm tra phụ so multiset/ordered số, mỗi cấu hình có nhiều nhất một dòng chuyển từ pass theo set thành fail theo quy tắc chặt hơn. Mức ảnh hưởng lên thứ hạng có thể nhỏ, nhưng ví dụ ngày bị lặp chứng minh khái niệm “an toàn tài chính” rộng hơn NumPres hiện hành.

Trên VI heavy, mỗi bản Qwen có 6 dòng target không có số nhưng prediction xuất hiện giá trị số không có trong source. Ví dụ `... phát sinh trong năm gồm:` thành `... phát sinh trong năm 2024:`. Không dùng số lượng prediction chứa số trên dòng không số để quy hết là số mới do mô hình tạo: một phần có thể do OCR đã có số sai. Phép kiểm tra 6 dòng ở đây đã trừ các giá trị có trong source.

Không thay định nghĩa metric C5 hoặc ghi đè summary hiện có. Tất cả phép đo mở rộng cần tên, phiên bản và bảng riêng. Nếu có thay đổi metric chính, phải coi là giao thức mới và giải thích đầy đủ.

## 11. Tái lập và provenance: cần chốt trước khi bàn giao

### 11.1. Checksum cũ có nguyên nhân xác định

Đã kiểm tra lịch sử Git: checksum trong `dataset.lock.json` khớp snapshot ở commit `f08e437`. So với hiện tại, VI test chỉ thay `error_types` ở 42 dòng, EN test ở 23 dòng; source, target, ID và số dòng giữ nguyên. Các mẫu QA sạch có nhãn rỗng nên không làm thay đổi giá trị trường.

Trên checkout Windows, CRLF cũng làm hash byte khác LF. Khi chuẩn hóa LF, các file khác trong lock và script build đều khớp; hai test vẫn khác do cập nhật nhãn như trên.

Vì vậy đây là **thiếu cập nhật phiên bản metadata/provenance**, không phải bằng chứng tập test đã bị thay nội dung. Cần giữ lock gốc của dữ liệu sinh và thêm manifest sau QA, hoặc ghi version mới chỉ dành cho nhãn. Không dựng lại dữ liệu để “làm cho checksum khớp”. Có thể quy định LF bằng `.gitattributes` và ghi rõ hash áp dụng cho artifact nào.

### 11.2. Môi trường và checkpoint

R1 có file phiên bản riêng, frontend có package-lock; đây là điểm tốt. Tuy nhiên `requirements.txt` còn khoảng phiên bản rộng, ba nhóm model chạy trên các tổ hợp torch/transformers khác nhau. `from_pretrained` chưa pin revision checkpoint/tokenizer.

Cần manifest của từng run gồm commit code, hash input/prompt, model/tokenizer revision, thư viện, thiết bị/dtype, batch/input/output limit và generation config thực tế. Không backfill revision bằng bản mới nhất rồi coi như đó là revision đã chạy; trường nào không khôi phục được phải ghi “không được ghi nhận”.

Không so tốc độ BARTpho RTX 2060 với Qwen T4 và CoEdIT RTX 4050 như một benchmark công bằng. Nếu không đo lại cùng máy, chỉ báo thời gian vận hành tham khảo, kèm thiết bị và batch.

### 11.3. Resume có thể trộn cấu hình

Các runner hiện lấy output cũ theo ID. Với Qwen, không có kiểm tra fingerprint của prompt/model revision/generation config trước resume; đổi prompt nhưng giữ tên có thể khiến predictions cũ được tái sử dụng. Evaluator kiểm tra ID/source nhưng không thể phát hiện đổi prompt.

Đây là rủi ro thiết kế, chưa có bằng chứng các kết quả hiện tại bị trộn. Cải thiện bằng run fingerprint và từ chối resume khi cấu hình khác. Qwen cũng ghi thống kê format_error theo `processed_this_run`; chạy resume đã xong có thể ghi 0 và làm mất thống kê lượt trước. Cần lưu lịch sử từng lượt hoặc cộng dồn có kiểm tra fingerprint.

### 11.4. Greedy không tự đảm bảo tái lập từng byte trên mọi môi trường

Seed và greedy là cần thiết để giảm ngẫu nhiên, không đủ để bảo đảm output giống trên mọi GPU/thư viện/dtype. Nên ghi “tái lập trong cấu hình đã kiểm chứng”. Qwen nên đặt/log `num_beams=1` tường minh như hai seq2seq, thay vì chỉ suy từ `do_sample=False` và generation config mặc định.

## 12. Demo Next.js: hạng mục giúp tăng điểm nếu gắn với RQ

Kiến trúc Next.js → FastAPI → lõi Python phù hợp với việc tái sử dụng code nghiên cứu. Build đạt là một cột mốc kỹ thuật; điểm trình diễn đến từ khả năng giải thích kết quả và vận hành ổn định.

Ưu tiên:

1. Sửa/đặt tên rõ các nhãn số liệu như mục 4; không có target thì chỉ báo “thay đổi, cần kiểm”, không khẳng định đúng/sai.
2. Chạy xuyên suốt với model thật: VI/EN, dán OCR/tải ảnh, có/không target, light/heavy và model tải chậm. Test baseline hiện có chưa thay thế được việc này.
3. Chọn một bộ trình diễn từ dev hoặc dữ liệu ngoài test có nguồn rõ: ca sửa tốt, ca làm hỏng dòng đúng, ca số, ca basic/strict đánh đổi. Nếu replay một ca test cho mục đích giải thích kết quả, ghi rõ đó là replay test và không dùng để thiết kế prompt.
4. Ghi rõ input snapshot của mỗi lần chạy. Đổi ngôn ngữ, chọn ví dụ hoặc tải ảnh trong khi request đang chạy hiện có thể khiến form và kết quả không còn cùng trạng thái; cần khóa thao tác liên quan hoặc hiển thị snapshot rõ.
5. Có cách thử kết nối lại sau lỗi API, phản hồi khi vượt 20 dòng/600 ký tự, không âm thầm bỏ đáp án khi số dòng lệch mà người xem không hiểu.
6. Phân biệt thời gian nạp model và inference; “seconds” hiện gồm cả nạp nếu cache chưa có.
7. Hiển thị ảnh nguồn đã chọn, có thao tác sao chép/xuất kết quả nếu dễ làm. Xem trên laptop/máy chiếu; kiểm tra bảng so sánh không tràn ngang khó đọc.
8. Chuẩn bị chế độ replay kết quả đã lưu và video ngắn. Replay cần được gắn nhãn, không trình bày như inference trực tiếp.

Tesseract benchmark dùng `--psm 7` trên crop một dòng; demo dùng `--psm 6` trên đoạn. Khác biệt hợp lý theo đầu vào, nhưng output OCR demo không nhất thiết trùng benchmark. Không dùng một ca demo để chứng minh lại toàn bộ kết quả nghiên cứu.

Không cần thêm tài khoản, cơ sở dữ liệu, dashboard quản trị hoặc hệ thống xử lý toàn bộ PDF để đạt mục tiêu BTL. Các phần đó làm tăng phạm vi mà ít củng cố câu hỏi nghiên cứu.

## 13. Mở rộng có giá trị nếu đủ thời gian

**Ưu tiên cao nhất:** phân tích hiện có theo doanh nghiệp, clean/dirty, tử số/mẫu số, outlier và khoảng bất định. Không cần GPU, ít phá vỡ mốc chốt.

**Một mở rộng kỹ thuật phù hợp:** nhánh hiệu chỉnh có quyền từ chối/giữ nguyên khi đầu vào rỗng, output lặp/dài bất thường hoặc thay số không có cơ sở. Báo cả tỷ lệ chấp nhận sửa (coverage), tỷ lệ sửa đúng và số lỗi mới. Giữ bản model gốc làm đối chứng; không quảng cáo heuristic là bảo đảm an toàn.

Quy tắc/threshold không được chọn bằng target của tập test hoặc tối ưu đến khi bảng test đẹp. Vì kết quả test hiện đã được xem, một cải tiến nảy sinh từ lần review này cần được ghi là **post-hoc/exploratory**; xác nhận mạnh hơn cần một tập giữ lại độc lập mới. Có thể thiết kế trên dev và báo current test như đánh giá thăm dò, công khai quy trình. Mọi cơ chế dựa trên target chỉ là oracle phân tích, không phải phương án triển khai.

**Mở rộng học thuật tùy chọn:** đối chứng một dòng với ngữ cảnh lân cận trên tập riêng, hoặc mẫu scan thật. Kiểm tra cùng model, cùng cách chấm, chỉ thay một yếu tố. Ngữ cảnh đầu vào chỉ lấy OCR khả dụng, không đưa gold của dòng bên cạnh. Không ghép lại câu test dựa vào target để làm đầu vào.

Chạy thêm Qwen 4B hoặc fine-tune không phải ưu tiên: tăng chi phí và câu hỏi kiểm soát, trong khi các lỗi diễn giải hiện tại vẫn tồn tại. Fine-tune còn nằm ngoài phạm vi ban đầu.

## 14. Tổ chức báo cáo và slide để thể hiện đóng góp

Giới thiệu cần đặt vấn đề rõ: mục tiêu khôi phục nguyên văn sau OCR, chi phí sửa sai số tài chính cao, mô hình sửa câu có sẵn có chuyển sang nhiệm vụ này được không. Liên hệ với CD-09 qua hiệu chỉnh chính tả/văn bản theo ngữ cảnh; phân biệt với OCR ảnh và kiểm toán tính đúng của con số kinh doanh.

Bốn đóng góp có thể bảo vệ bằng hiện vật:

1. Bộ benchmark VI/EN có nguồn, hai mức nhiễu, chia tập và truy vết cố định.
2. Giao thức so sánh checkpoint sẵn có + baseline không sửa, bao gồm prompt basic/strict.
3. Đánh giá nhiều chiều: edit distance, sửa quá tay, số, thuật ngữ, dấu, loại lỗi QA.
4. Phân tích điều kiện có ích/có hại và demo minh họa có thể kiểm tra.

Không gọi một công thức metric phổ biến là phát minh mới. Giá trị nằm ở chọn, kết hợp, triển khai và kiểm chứng bộ thước đo phù hợp miền.

Khung báo cáo nên gồm: vấn đề/RQ → nghiên cứu liên quan → dữ liệu/QA → model/giao thức/metric → kết quả theo RQ → phân tích lỗi/độ bất định → demo → giới hạn/kết luận. Các bảng có mẫu số; các claim có nguồn tương ứng; hình có chú giải, trục/đơn vị và đường baseline. Không để 18 cấu hình khiến bảng chính quá khó đọc: tách VI/EN và light/heavy, để bảng đầy đủ ở phụ lục.

Nghiên cứu liên quan nên chỉ ra cụ thể dự án kế thừa/khác gì: [phục hồi dấu bằng SMT](https://aclanthology.org/Y13-1044/), [CoEdIT](https://aclanthology.org/2023.findings-emnlp.350/), [No Free Lunches](https://arxiv.org/abs/2502.01205). Bài No Free Lunches khảo sát dữ liệu lịch sử Anh/Phần Lan và cho kết quả phụ thuộc ngôn ngữ; đồ án này bổ sung khảo sát VI/EN trong miền tài chính, không được tự nhận kiểm chứng mọi kết luận của bài trên miền mới.

Slide nên dẫn người nghe qua 4 phát hiện thay vì giới thiệu từng file code: light dễ sửa quá tay; heavy có lợi ích tùy model; bảo toàn số cần đọc cả sửa đúng và lỗi mới; strict có đánh đổi. Sau đó dùng 2–3 ca cụ thể để chứng minh, rồi giới hạn và ứng dụng. Chuẩn bị thêm slide phụ công thức metric, QA, môi trường và checksum.

## 15. Kế hoạch cải thiện theo tác động/công sức

Thời gian dưới đây là ước lượng để phân công, không phải cam kết. Có thể chia cho 5 thành viên; việc tích hợp và soát lại cuối cần một người chịu trách nhiệm.

| Mức | Việc | Phụ trách gợi ý | Đầu ra/tiêu chí xong | Công sức dự kiến |
|---|---|---|---|---|
| P0 | Sửa kết luận SO, strict và các khẳng định tuyệt đối | R3 + R4, R5 soát | Mọi claim khớp đúng metric, mẫu số, phạm vi | 2–4 giờ |
| P0 | Sửa định nghĩa/nhãn số giữa demo và báo cáo | R2 + R5 | Trường API rõ; test các ca ngày lặp/sửa một phần/mất số đúng | 4–8 giờ |
| P0 | Sửa kappa suy biến, trạng thái QA/metadata | R1 | Agreement đúng, kappa N/A; manifest sau QA; tài liệu đồng bộ | 2–4 giờ |
| P1 | Bảng clean/dirty, numeric transitions, per-company, CI, outlier | R3 + R5 | Bảng/hình tái lập từ predictions, tách khỏi summary chính | 0,5–1,5 ngày |
| P1 | Manifest môi trường/model/prompt; hướng dẫn tái chạy | R2 + R4 | Người khác chạy được evaluator và demo từ checkout sạch | 0,5–1 ngày |
| P1 | Kiểm thử demo model thật + chuẩn bị replay/video | R2, cả nhóm thử | Bộ kịch bản đạt, dữ liệu ví dụ có provenance | 0,5–1 ngày tùy máy |
| P1 | Ghép LaTeX, bibliography, soát số liệu và slide | Cả nhóm | PDF build không lỗi; mọi bảng truy vết; tập bảo vệ | 1–2 ngày |
| P2 | Một nhánh có quyền từ chối hoặc mẫu ngoài benchmark | Người còn thời gian | Giao thức mới rõ ràng, không tối ưu trên test đã xem | Tùy lựa chọn |

Nếu chỉ còn một ngày: hoàn tất P0, thêm bảng clean/dirty đã tính được, bảo đảm demo/replay và soát báo cáo. Nếu có 3 ngày: bổ sung P1. Nếu có gần một tuần: cân nhắc một mở rộng P2 sau khi bản nộp chính đã hoàn chỉnh.

## 16. Câu hỏi bảo vệ và hướng trả lời

| Câu hỏi | Hướng trả lời có thể bảo vệ |
|---|---|
| Chỉ chạy model sẵn có thì đóng góp ở đâu? | Benchmark có truy vết, giao thức đối chứng, bộ đánh giá miền tài chính, ablation prompt và phân tích điều kiện thất bại; không tự nhận đề xuất kiến trúc |
| Nhiều model thua OCR gốc thì đề tài có thất bại? | Đây là kết quả đánh giá về chi phí sửa quá tay; nêu rõ tập nào/cấu hình nào có lợi, tránh chỉ chọn ca đẹp |
| Vì sao dùng PDF số/nhiễu tổng hợp? | Có tham chiếu đối chiếu, kiểm soát hai mức nhiễu; đổi lại chưa chứng minh trên scan thật |
| Vì sao CoEdIT kém? | Nêu cấu hình GEC và mảnh câu, dẫn thống kê/ví dụ; coi giải thích là giả thuyết nếu chưa có ablation |
| Strict có an toàn hơn không? | Có mặt cải thiện và mặt suy giảm; nêu 3→6 broken-valid ở VI light và kết quả EN, không nói thắng toàn diện |
| 0% SO chứng minh gì? | Chỉ 0 dòng QA mang SO đạt exact-line; không chứng minh không sửa được số; có phản ví dụ 10:000→10.000 |
| “Bảo toàn số” có nghĩa số liệu tài chính đúng? | Chỉ khớp chuỗi số với reference theo quy tắc; chưa kiểm tra dấu/đơn vị/quan hệ kế toán, không phải kiểm toán |
| Tại sao Next.js/FastAPI? | Frontend hỗ trợ tương tác/so sánh; Python thực thi model và dùng lại inference/metric; framework không phải đóng góp NLP |
| Dev/test cùng doanh nghiệp có sao không? | Phạm vi line-level đã công bố, không tuyên bố unseen-company; không fine-tune, nhưng vẫn có mẫu câu gần trùng cần lưu ý |
| Giảm CER 0,7 điểm % đã chắc hơn chưa? | Trình bày khoảng bất định, per-company, WER và CleanBad; không lấy một điểm số để khẳng định tổng quát |
| Làm sao biết kết quả không nhầm phiên bản? | Trình predictions theo ID/source, summary chấm lại khớp, manifest/version sau QA; công khai thiếu revision lịch sử nếu có |
| Có nên tự động áp dụng kết quả sửa? | Chưa: dùng như đề xuất cho người kiểm tra, đánh dấu thay số; muốn tự động cần thêm giao thức kiểm chứng độc lập |

## 17. Tiêu chí sẵn sàng nộp ở mức cao

- Các phát hiện P0 đã sửa, không còn mâu thuẫn giữa kết quả và diễn giải.
- Có đủ bốn câu trả lời RQ, mỗi câu đi kèm bảng/hình, mẫu số, ví dụ và giới hạn.
- Giữ baseline và tất cả ca xấu trong kết quả chính; không dùng test để chọn prompt/threshold rồi tự nhận đánh giá độc lập.
- Có ít nhất một phân tích độ ổn định theo tài liệu, bảng lợi ích/tác hại và ví dụ lỗi số được giải thích đúng.
- README, metadata, QA và manifest thống nhất; pipeline tạo dữ liệu và bước gắn nhãn được phân biệt.
- Một người khác chạy được chấm điểm từ predictions và mở được demo theo hướng dẫn.
- Demo model thật đã được thử trên máy trình diễn; có replay/video gắn nhãn rõ khi mạng/GPU trục trặc.
- Báo cáo LaTeX/PDF, bibliography, slide và bộ câu hỏi phản biện đã hoàn chỉnh. Nếu nằm ngoài repo thì ghi rõ nơi quản lý/bản phiên bản bàn giao.

Không có rubric của giảng viên nên không thể cam kết điểm số. Với bằng chứng hiện tại, phần kỹ thuật đủ nền để hướng tới điểm cao; mức đánh giá cuối phụ thuộc nhiều vào việc xử lý các lỗi diễn giải, trình bày giao thức và bảo vệ trung thực các giới hạn.
