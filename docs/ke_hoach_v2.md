# Kế hoạch v2: hậu xử lý lỗi OCR cho báo cáo tài chính tiếng Việt và tiếng Anh bằng Transformer

Nhóm 09. Mọi con số về v1 lấy từ `results/summary.csv` và các file trong `results/`.

## 0. Tóm tắt

- Giữ nguyên: tên đề tài; ba bài tham khảo đã đăng ký (Pham, Tran, Nguyen 2013; Do et al. 2025; Kanerva et al. 2025) cùng bài DSC thầy gợi ý (Sieberling et al. 2026); tập test v1 và chuỗi OCR đã khóa của nó; kết quả v1, nay là mốc zero-shot. Kế hoạch gốc liệt kê sáu tài liệu; ba bài trên là ba bài gần đề tài nhất. Bài của Do et al. được trích là Do et al. 2025 (AAAI 2025; arXiv 2410.13305, bản đầu năm 2024); kế hoạch gốc ghi "Do et al. (2024)" theo năm của bản arXiv, đây là cùng một bài.
- v1 không cải thiện được OCR vì phần lớn mô hình được huấn luyện để sửa câu hoàn chỉnh chứ không phải dòng OCR rời, chỉ có một bộ lọc hậu kiểm theo dòng (conservative-v1), và số liệu chỉ được bảo vệ bằng lời trong prompt.
- v2 thêm: dữ liệu huấn luyện sinh từ báo cáo của các doanh nghiệp tách biệt với mọi tập đánh giá; fine-tune nhánh seq2seq và nhánh LLM cỡ nhỏ trên cùng dữ liệu; lớp bảo vệ guard-v2 dùng chung; chế độ rà soát trong ứng dụng, trong đó mọi chỉnh sửa số liệu phải có người duyệt.
- So sánh chính là cặp cùng cỡ ByT5-base và Qwen3.5-0.8B, cùng fine-tune toàn phần, mỗi bên 3 seed. Cặp lớn hơn ByT5-large và Qwen3.5-2B chạy trên Kaggle, là thăm dò; ByT5-large chỉ chạy đủ khi qua cổng ở mục 5.2.
- Kiểm định xác nhận: họ H gồm 9 giả thuyết (Holm, α = 0,04) trên tập gộp test v1 và test-B; họ D một giả thuyết cho DSC; họ G ba giả thuyết cho nhánh ngữ pháp (α = 0,01). Ba trọng tâm ghi trong tên đề tài (dấu, số liệu, thuật ngữ) mỗi trọng tâm có một giả thuyết riêng.
- DSC (RQ5): so DSC với tích chập tĩnh trên ByT5-small, 6 cặp seed (tối thiểu 5, tối đa 8 theo quy tắc định trước), seed là yếu tố ngẫu nhiên. Nhánh Qwen3.5 Gated DeltaNet là thăm dò.
- Pham et al. 2013 (RQ3b): mô hình dịch theo cụm từ đơn điệu dựa trên phương pháp của bài, so với ByT5-small ở 4 cỡ dữ liệu, và dùng làm bộ sửa chỉ-dấu trên OCR thật.
- Vế "ngữ pháp, cấu trúc câu": (a) lỗi ranh giới từ và mất/thừa từ ở mức dòng trong bài toán OCR, cùng phép đo việc mô hình sửa câu áp cấu trúc câu lên dòng rời; (b) một nhánh rà soát ngữ pháp riêng, quy mô nhỏ, chỉ đưa ra gợi ý.
- OCR chỉ được nâng cấp trong ứng dụng, không phải kết quả nghiên cứu.
- Tính toán (tính lại ngày 2026-12-14 theo số đo trên L4): khoảng 8,8 giờ Colab L4 (24 unit; khoảng 9,3 giờ và 25 unit nếu quy tắc tăng ngân sách kích hoạt), chạy nối tiếp vì tài khoản chỉ được cấp một L4 mỗi lúc; Kaggle RTX PRO 6000 trên 3 tài khoản, hai vòng (vòng 1 từ 14:00 ngày 2026-12-14, tối đa 5 notebook song song, khoảng 7,2–9,4 giờ thực; vòng 2 từ 08:00 ngày 2026-12-15, khoảng 3–4 giờ thực), K3 dự phòng. Toàn bộ nhánh A của DSC chuyển từ RTX 2060 sang notebook K4 trên Kaggle trước khi chạy lần nào; RTX 2060 chỉ còn cho ứng dụng, baseline CPU và kiểm thử. G7 ngày 2026-12-15, 15:00–18:00; dọn repo 18:00–23:00, mọi mã và kết quả trên GitHub trước 23:59 (+07). Nhóm tự viết báo cáo và slide sau G7.

## 1. Đối chiếu với đề tài đã đăng ký

| Vế đăng ký | Thành phần v2 |
|---|---|
| Ứng dụng của Transformer | Mọi bộ sửa là Transformer: ByT5, mBART-50, Qwen3.5 (Transformer lai: 18 lớp Gated DeltaNet và 6 lớp attention có cổng). Mô hình cụm từ theo Pham và mô hình n-gram chỉ là baseline phi Transformer |
| Rà soát lỗi chính tả | Lỗi ký tự, lỗi dấu, nhầm chữ–số do OCR (nhóm DAU, KT, SO) |
| Ngữ pháp, cấu trúc câu (a) | Lỗi ranh giới từ (tách/gộp, TACH) và mất/thừa từ (MAT) do OCR ở mức dòng; đo mức mô hình sửa câu áp cấu trúc câu lên dòng rời (viết hoa đầu dòng, thêm dấu câu cuối, nối câu) và quy ước hai chế độ để chặn việc đó |
| Ngữ pháp, cấu trúc câu (b) | Nhánh rà soát ngữ pháp riêng cho văn bản tài chính VI và EN, chỉ gợi ý, không tự áp dụng (mục 5.6) |
| Hậu xử lý lỗi OCR cho BCTC VI và EN | Bài toán chính, cùng định dạng dòng như v1 |
| So sánh seq2seq và LLM cỡ nhỏ | Cặp chính cùng cỡ: ByT5-base (0,58B) và Qwen3.5-0.8B (0,75B phần văn bản, khoảng 0,50B không tính embedding), cùng dữ liệu, cùng ngân sách ví dụ, cùng số lần thử learning rate, 3 seed. Cặp thăm dò: ByT5-large (1,23B) và Qwen3.5-2B (1,88B; 1,37B không tính embedding); ByT5-large chỉ chạy đủ khi qua cổng ở mục 5.2. Báo cáo cả số tham số không tính embedding và FLOP huấn luyện |
| Tập trung vào lỗi dấu | H7 (DER mẫu số cố định trên VI heavy); tỷ lệ phục hồi dấu, tỷ lệ làm hỏng dấu; RQ3b phục hồi dấu toàn phần |
| Bảo toàn số liệu, thuật ngữ | H8 (TermRecall), H9 (độ chính xác token số với guard bật); tiêu chí an toàn ValueChangeIntroduced và TermBroken |
| Pham, Tran, Nguyen 2013 | RQ3b: mô hình cụm từ đơn điệu dựa trên phương pháp của bài (bảng cụm từ hai chiều, KenLM, trọng số log-tuyến tính chỉnh trên val, biến thể +Dict), đường học theo cỡ dữ liệu so với ByT5-small, bộ sửa chỉ-dấu trên OCR thật (PB-Pham-OCR, không bị cắt) |
| Do et al. 2025 | Cổng chấp nhận phỏng theo quy tắc của bài, đổi sang so sánh ký tự không tính khoảng trắng; nguyên tắc "trả lại nguyên văn nếu đã đúng" (Prompt 2 của bài); giải thích vì sao không dùng được lõi đối chiếu văn bản tham chiếu; liên hệ ByT5 qua Stankevičius et al. 2022 mà bài trích dẫn |
| Kanerva et al. 2025 | Cắt phần sinh thừa bằng căn chỉnh cục bộ (chỉ kích hoạt khi đầu ra dài bất thường); chọn tham số chỉ trên val; bảng độ nhạy chuẩn hóa; Bảng 5 của bài là bằng chứng rằng ngữ cảnh rộng có thể làm hại mô hình nhỏ, nên ngữ cảnh chỉ là ablation |
| Sieberling et al. 2026 (DSC) | RQ5: DSC trên encoder ByT5-small so với tích chập tĩnh; nhánh thăm dò ở cùng vị trí đặt trong các lớp Gated DeltaNet của Qwen3.5 (phần mở rộng cho attention tuyến tính của bài) |

Phạm vi vẫn là NLP: OCR chỉ tạo đầu vào. Chuỗi `source` của test v1 không bị thay; việc OCR lại trong container chỉ để kiểm chứng tái lập và tạo file phụ.

Bốn bài tham khảo đều là bài về hậu xử lý OCR, phục hồi dấu hoặc kiến trúc. Nhánh (b) mở rộng chúng theo chủ đề chung của lớp; chỗ nào có thể, nhánh này dựa vào kết quả của Kanerva và Do về việc LLM sửa quá tay và về cách ép LLM sửa tối thiểu.

## 2. Hiện trạng v1

CER (%) trên test v1:

| Ô | OCR gốc | Mô hình v1 |
|---|---|---|
| VI light | 1,31 | bmd 2,54; small 1,51; Qwen basic 3,10; Qwen strict 3,01 |
| VI heavy | 11,51 | bmd 11,57; small 10,91; Qwen basic 16,35; Qwen strict 14,97 |
| EN light | 0,26 | CoEdIT 3,84; Qwen basic 1,37; Qwen strict 2,48 |
| EN heavy | 9,19 | CoEdIT 10,71; Qwen basic 8,42; Qwen strict 8,59 |

Chỉ 3/14 cấu hình tốt hơn OCR gốc. Tỷ lệ làm hỏng dòng vốn đã đúng của bmd1905 là 72,7% ở VI light (404/556) và 80,9% ở VI heavy (55/68).

Nguyên nhân đã kiểm chứng trên dữ liệu:
- Mô hình sửa câu hoàn chỉnh: viết hoa đầu dòng, thêm dấu chấm cuối, đổi kiểu nháy, nối tiếp câu.
- Phần lớn mô hình không được huấn luyện trên nhiễu OCR. Ngoại lệ là vn-spell-correction-small, và đó là mô hình VI duy nhất tốt hơn OCR ở VI heavy (10,91 so với 11,51).
- Bộ từ vựng không biểu diễn được đích: T5/CoEdIT mất thông tin ở 98,8% dòng đích tiếng Việt; BARTpho 3,9% VI và 53,4% EN; ViT5 5,9% VI và 12,8% EN. ByT5 và Qwen3.5 không mất dòng nào.
- Dữ liệu huấn luyện công khai của bmd1905 tự thêm dấu phẩy, dấu chấm và đổi chữ hoa, đúng lỗi quan sát thấy.
- LLM lặp lại prompt khi dòng nguồn rỗng (3 dòng VI heavy, 1 dòng EN heavy).
- v1 chỉ có bộ lọc hậu kiểm theo dòng (conservative-v1), không có cơ chế chấp nhận từng chỉnh sửa.

Tài liệu hỗ trợ (không phải kiểm chứng của nhóm): Kanerva et al. 2025 cho thấy với LLM zero-shot cỡ 8B–70B, đoạn 50–100 từ cho kết quả kém rõ rệt; dòng của ta trung bình 17,3 từ (VI) và 13,0 từ (EN).

Lỗi quy trình phải công khai trong báo cáo v2: các thành phần và ngưỡng trong bản đề xuất cũ đã được thử trên test. v2 cố định danh sách thành phần guard ở G0, trước khi có bất kỳ đầu ra v2 nào, chọn lại mọi ngưỡng trên val, và đặt các kết luận phụ thuộc guard lên tập gộp có test-B mới (mục 6.2).

## 3. Câu hỏi nghiên cứu

- RQ1. Sau khi thích nghi miền, seq2seq và LLM cỡ nhỏ giảm CER so với OCR gốc thế nào ở 2 ngôn ngữ × 2 mức nhiễu, và ở cùng kích thước (ByT5-base và Qwen3.5-0.8B) thì nhánh nào tốt hơn?
- RQ2. Các hệ thống bảo toàn và sửa số liệu, thuật ngữ, viết tắt đến đâu; guard-v2 thay đổi điều đó thế nào?
- RQ3. Lỗi dấu được phục hồi và bị làm hỏng ra sao? RQ3b: trên bài toán phục hồi dấu toàn phần, mô hình cụm từ dựa trên phương pháp của Pham et al. và ByT5-small thay đổi thế nào khi tăng dữ liệu, và mô hình cụm từ làm được gì khi chỉ sửa dấu trên OCR thật?
- RQ4. (thăm dò) Cùng Qwen3.5-2B, cùng máy, dtype và lớp mô hình: prompt, LoRA và fine-tune toàn phần khác nhau thế nào?
- RQ4b. (thăm dò) Thêm OCR của dòng trên và dòng dưới làm ngữ cảnh có giúp ByT5-base (so với S2S-B seed 1, đối chứng cùng loại máy và dtype với bản có ngữ cảnh) và Qwen3.5-0.8B LoRA (so với B0) không?
- RQ5. Khi fine-tune mô hình đã huấn luyện sẵn cho bài toán này, DSC có tốt hơn tích chập tĩnh không?
- RQ6. Với chế độ rà soát có chọn lọc, đánh đổi giữa tỷ lệ chỉnh sửa được tự áp dụng và độ chính xác (risk–coverage) ra sao; độ tin cậy từ OCR đóng góp bao nhiêu so với độ tin cậy của mô hình?
- RQ7. Nhánh ngữ pháp: mô hình rà soát ngữ pháp VI/EN tốt hơn baseline zero-shot đến đâu trên văn bản tài chính, báo động sai bao nhiêu trên câu đúng, và chế độ OCR có bị lẫn hành vi sửa ngữ pháp không?

## 4. Dữ liệu

### 4.1 Nguồn và chia tập

Nguồn huấn luyện là báo cáo thường niên 2024 dạng số (có lớp văn bản) của các doanh nghiệp không thuộc bất kỳ tập đánh giá nào, riêng NLG dùng báo cáo 2023. Sau thu thập nguồn ở G1a, train gồm 24 doanh nghiệp: MBB, TCB, VPB, HDB, CTG, SHB, MSB, HCM, PVI, BMI, VHM, VRE, NLG, MSN, VNM, STK, GEX, POW, PET, PVS, DBD, STG, HAH (hai ngôn ngữ trong một file, kiểm tra ngôn ngữ từng dòng) và VJC (chỉ EN). VCI chỉ vào pool EN test-B vì các file VI hỏng mã hóa phông chữ, không còn ở train. Đợt tìm thêm doanh nghiệp chỉ có bản VI cho test-B đã xong; mọi nguồn bổ sung được ghi lại (mẫu URL Vietstock, trang công ty). Danh sách nguồn do `src/sources_v2.py` sinh từ kết quả G1a, sha256 của từng PDF khớp với lúc tải: `data/v2/sources_train.csv` (toàn bộ PDF), `data/v2/sources_val.csv`, `data/v2/sources_testB_pool.csv`, `data/v2/sources_testB.csv` (khoảng trang BCTC) và `data/v2/sources_scan.csv` (cặp bản scan ký và bản số).

Quy tắc tách biệt (áp dụng cho mọi cặp tập, không chỉ cho 10 mã test):
- Tách theo mã chứng khoán, không theo tài liệu: một mã đã thuộc tập đánh giá nào thì mọi năm, mọi bản của mã đó đều bị loại khỏi train.
- Bảng sở hữu `data/v2/ownership.csv` (mã, công ty mẹ, tập đoàn, tỷ lệ sở hữu, nguồn) được lập và commit ở đầu G1, trước khi chọn val, test-B và tập scan, lấy ngày tham chiếu 31/12/2024. Thay đổi sở hữu về sau được ghi lại nhưng không đổi phân tập. Loại khỏi train công ty mẹ, công ty con và công ty cùng tập đoàn của mọi doanh nghiệp thuộc test v1, test-B, val, tập scan, phần scan dùng cho mặc định ứng dụng và FinGram.
- Định nghĩa "công ty mẹ": doanh nghiệp hoặc tập đoàn kinh tế nắm quyền chi phối (trên 50% vốn hoặc quyền bổ nhiệm), kể cả qua nhiều công ty liên kết (TTC với VNG), công ty mẹ cuối cùng ở nước ngoài (SCG với BMP), tập đoàn nhà nước như PVN, Viettel, VRG (GVR), EVN, Vinatex và ngân hàng thương mại nhà nước (như Agribank). Cơ quan và tổ chức nắm vốn nhà nước (Ngân hàng Nhà nước, Bộ Tài chính, SCIC, tổ chức đầu tư vốn cấp thành phố như HFIC) không được tính là công ty mẹ. Sau kiểm tra G1a, không doanh nghiệp train nào phải loại vì sở hữu. Liên kết chéo giữa các tập dưới mức chi phối được ghi lại và báo cáo, không loại: VNM với SAB/REE qua cổ đông, CTG với VCB qua Ngân hàng Nhà nước, GEX với EIB khoảng 10%.
- Đã biết phải loại khỏi nhóm ứng viên test-B: FRT (FPT Retail, thuộc FPT là mã test), NLG (đã ở train với báo cáo 2023), GEE (công ty con của GEX), NT2 (công ty con của POW), PVT (cùng tập đoàn PVN với POW, PVS). VJC ở lại train với dữ liệu EN vì không đạt hạn ngạch v1 trên khoảng trang BCTC đã ghi khi chạy pipeline v1 nguyên trạng; dàn hai trang một mặt tự nó không phải lý do loại khỏi test-B. Theo cùng quy tắc sở hữu, không chọn doanh nghiệp thuộc PVN cho tập scan (mục 4.5), để POW và PVS ở lại train.

| Tập | Doanh nghiệp | Cách dựng | Mục đích |
|---|---|---|---|
| train | 24 doanh nghiệp đã liệt kê ở trên; VRE thuộc train, VCI bị loại | toàn bộ báo cáo thường niên, bộ trích v2 (mục 4.3), mỗi doanh nghiệp tối đa khoảng 2.500 dòng mỗi ngôn ngữ, trang thuyết minh BCTC lấy gấp đôi | huấn luyện |
| val | cố định 4 doanh nghiệp song ngữ: STB (ngân hàng), BVH, KDC, BMP | đúng công thức của test v1, chạy bằng `src/build_dataset.py` nguyên trạng trong container với `--sources data/v2/sources_val.csv` (khoảng trang BCTC ghi trong file): `take_balanced` 100 dòng VI và 50 dòng EN mỗi tài liệu, 20% dòng có số ở VI, đúng hai cấu hình light và heavy; tổng 1.200 bản ghi (800 VI, 400 EN) | dừng sớm, chọn checkpoint, learning rate, ngưỡng guard, ngưỡng tự áp dụng, chọn hệ thống theo quy tắc cố định |
| val-train | các trang còn lại của 4 doanh nghiệp val | như train | chỉ để vẽ đường loss, không dùng để chọn gì |
| test v1 | 10 mã cũ (DHG, FPT, GMD, HPG, IMP, PNJ, REE, SAB, SSI, VCB), khóa | giữ nguyên | đánh giá, chấm đúng một lần |
| test-B | VI: 8 doanh nghiệp chỉ có bản VI (n = 8) BAF, CTF, DXG, HPT, LPB (ngân hàng), NBB, PC1, TRA; EN: 5 doanh nghiệp DSE, SSB, VBB, VCI, VCS | như val: `src/build_dataset.py` nguyên trạng với `--sources data/v2/sources_testB.csv`, khoảng trang BCTC ghi trước khi huấn luyện, cùng sampler và hạn ngạch, chỉ light và heavy, khóa id và hash; 200n + 500 bản ghi, tức 2.100 với n = 8 | tăng số cụm cho kiểm định xác nhận (VI 18, EN 15 tài liệu khi gộp với test v1) |
| scan thật | ACB (VI), EIB (VI và EN), NVL (VI và EN), PDR (VI), ngoài mọi tập và ngoài mọi tập đoàn có mặt ở train | mục 4.5 | đo khoảng cách giữa nhiễu tổng hợp và scan thật |
| scan mặc định ứng dụng | RAL, KHG (VI), cùng điều kiện như trên | khoảng 80 dòng, cắt ở G1, lấy đích từ bản số và kiểm tra như mục 4.5 | chọn cấu hình OCR mặc định của ứng dụng (mục 7) |
| FinGram pool | test: văn bản của doanh nghiệp test-B; dev: văn bản của doanh nghiệp val | mục 5.6 | nguồn câu cho tập kiểm tra ngữ pháp và tập dev của nó |

Nếu `build_dataset.py` cần thêm tham số mà nó chưa có, dùng một wrapper mỏng trong `src/` gọi các hàm của nó; file gốc không bị sửa và hash trong `data/dataset.lock.json` không đổi. Val và test-B dùng chung một đường mã, cũng là đường mã đã sinh test v1.

Chọn test-B: tiêu chí là đạt hạn ngạch v1 trên khoảng trang BCTC đã ghi bằng pipeline v1 nguyên trạng; dàn hai trang một mặt tự nó không phải lý do loại. Sau kiểm tra lớp văn bản, mật độ dấu, lớp OCR ẩn, hạn ngạch và sở hữu ở G1a, pool VI gồm 12 mã: TRA, PC1, KDH, DXG, HPT, BAF, LPB, BSI, LHG, NBB, HQC, CTF; pool EN gồm 9 mã: VCI, VBB, CTD, SSB, VDS, DSE, AGR, VNG, VCS. VTP bị bỏ trước bốc thăm vì phông chữ hỏng ở các trang tường thuật và mật độ dấu trên khoảng BCTC (143,5) dưới dải của pool (151,8–168,6). Chấp nhận và ghi lại năm tài chính kết thúc trong 2024 hoặc đầu 2025, gồm HPT 31/03/2025 và CTD 30/06/2024.

Bốc thăm có seed 20261214, thủ tục cố định trong `src/sources_v2.py` trước khi rút. Mỗi mã có khóa xếp hạng sha256("seed:ngôn ngữ:mã"). VI: LPB là ngân hàng duy nhất của pool nên luôn được rút, cộng 7 trong 11 mã phi ngân hàng có khóa nhỏ nhất. EN: chọn đều trong 75 tổ hợp 5 mã có ít nhất một ngân hàng (VBB hoặc SSB) và tối đa hai công ty chứng khoán (VCI, VDS, DSE, AGR), theo chỉ số sha256("seed:en:subset") mod 75 trên danh sách tổ hợp xếp theo thứ tự từ điển. Mã không đạt hạn ngạch được thay bằng mã chưa rút có khóa nhỏ nhất cùng tầng. Kết quả: VI gồm BAF, CTF, DXG, HPT, LPB, NBB, PC1, TRA (n = 8); EN gồm DSE, SSB, VBB, VCI, VCS (hai ngân hàng, hai công ty chứng khoán). Không có lần thay thế nào. Seed, thủ tục, thứ tự xếp hạng và kết quả ghi ở `data/v2/testB_draw.json`. Mẫu biểu ngân hàng VI có ở VCB (test v1), STB (val) và LPB (test-B).

Cả bốn mã val đã đạt hạn ngạch 100 dòng VI (20% có số) và 50 dòng EN trên khoảng trang BCTC bằng bộ trích v1 nguyên trạng. KDC đạt dù có trang dàn hai trang một mặt, nên giữ ở val và VRE chuyển sang train. Kiểm tra lại trong container đã ghim (PyMuPDF 1.28.0), sau khi bỏ đích trùng chính xác giữa các tài liệu cùng ngôn ngữ trong cùng tập: số ứng viên của 4 mã val và 13 tài liệu test-B được rút trùng với lần đếm ở G1a, mọi tài liệu đều đạt; VI ít nhất 34 dòng có số và 151 dòng không số (BMP), EN ít nhất 170 dòng (BMP). Kết quả ghi ở `data/v2/quota_check.csv`.

Mọi doanh nghiệp trong pool test-B luôn bị loại khỏi train, dù được bốc thăm hay không, kể cả khi phần đánh giá test-B bị cắt, vì FinGram lấy câu từ đó.

Dev v1 (cùng tài liệu với test) chỉ dùng để chạy thử và làm ví dụ cho kiểm thử đơn vị, không dùng để chọn hay hiệu chỉnh bất cứ thứ gì.

Ước tính cỡ dữ liệu sau G1a, với 24 doanh nghiệp train và giới hạn 2.500 dòng mỗi doanh nghiệp mỗi ngôn ngữ: khoảng 31,7 nghìn dòng VI và 30,2 nghìn dòng EN trước lọc rò rỉ. Phép đo thử quy tắc nội dung chứa (mục 4.4) trên dữ liệu đại diện cho thấy train VI mất 6–11% chỉ với 5 tài liệu đích (EN 3%), và sẽ mất nhiều hơn với khoảng 26 tài liệu đích thật. Dự kiến sau lọc: khoảng 25–28 nghìn dòng VI và 20–25 nghìn dòng EN, tức khoảng 90–105 nghìn cặp Tesseract thật cho cả hai ngôn ngữ và khoảng 120–135 nghìn ví dụ chế độ OCR khi cộng các thành phần ở mục 4.3. Mọi mã trong pool EN test-B đều không được bổ sung vào train; VJC là dữ liệu train chỉ EN. Số thực tế ở G1: trước lọc rò rỉ 43.235 dòng VI và 42.788 dòng EN được chọn; sau lọc và chọn lại 38.705 dòng VI (38.560 dòng gốc duy nhất) và 41.015 dòng EN (40.883 duy nhất), tức 159.440 cặp Tesseract thật; val-train 6.896 dòng VI và 6.355 dòng EN (26.502 cặp).

Ngưỡng sàn ở G1: ít nhất 25 nghìn dòng gốc duy nhất mỗi ngôn ngữ sau lọc. Nếu thiếu, bổ sung theo thứ tự: báo cáo 2023 của chính các doanh nghiệp train (qua cùng bộ lọc), rồi thêm mã trên Vietstock đã qua bảng sở hữu. Nếu sau đó vẫn dưới 20 nghìn dòng, tiếp tục với số hiện có và ghi rõ; ngân sách huấn luyện tính theo số ví dụ nên không đổi, chỉ số epoch tăng. Gắn nhãn `section` (thuyết minh, báo cáo, tường thuật) và báo cáo tỷ lệ thực tế. Ở G1 ngưỡng sàn đạt, không cần bổ sung; train VI gồm 32.346 dòng tường thuật, 4.635 thuyết minh, 1.724 báo cáo; EN 32.498, 4.722 và 3.795.

### 4.2 Môi trường sinh dữ liệu

Phải sinh trong container khớp môi trường R1: `ubuntu:24.04` (cố định digest), Tesseract 5.3.4, leptonica 1.82.0, gói `tesseract-ocr-vie/eng 1:4.1.0-2` (bản tessdata_fast), PyMuPDF 1.28.0, Pillow 12.2.0, Python 3.12.3. Đã kiểm chứng: trong container, 3.200/3.200 ảnh nhiễu của test và dev tái tạo đúng từng pixel và OCR lại cho ra đúng chuỗi `source` đã lưu. Với cùng pixel, Tesseract 5.4 trên Windows cho CER EN heavy 22,0 thay vì 12,4; Kaggle không cài được Tesseract qua apt. Vì vậy mọi OCR dùng cho nghiên cứu (train, val, test-B, tập scan) đều chạy trên máy cục bộ trong container (12 tiến trình, khoảng 0,15 giây mỗi lần OCR).

Container nằm trong repo (`docker/datagen.Dockerfile`). Trước mỗi lần sinh dữ liệu có bước kiểm tra: tái tạo 3.200 ảnh của test/dev, so hash pixel và so chuỗi OCR với file đã khóa.

Các bẫy tái lập đã gặp và cách tránh:
- Hash PNG khác nhau giữa Windows và Linux (zlib-ng và zlib) dù pixel giống hệt: lưu hash pixel thay cho hash file PNG.
- Dùng lại một đối tượng PDF đang mở làm lệch pixel ±1: mở tài liệu mới cho mỗi dòng như pipeline gốc.
- Windows ghi file với CRLF làm đổi hash: mọi file v2 ghi với `newline="\n"`.
- PyMuPDF 2.x đổi kết quả `find_tables`: cố định `==1.28.0`.
- Trang có hơn 5.000 đối tượng vector làm `find_tables` chạy hơn 40 phút: bỏ qua các trang đó.
- Máy chủ của HPG lỗi IPv6: tải bằng IPv4.

Không sửa `src/build_dataset.py` (hash của nó nằm trong `data/dataset.lock.json`). Mã mới nằm trong `src/datagen_v2.py`, gọi lại `render_line` và `add_noise` nguyên trạng; hàm `degrade(img, params, rng)` có kiểm thử bằng hash pixel rằng hai cấu hình light và heavy cho ảnh giống hệt v1.

File phụ cho test và dev, không sửa file đã khóa: `data/v2/{test,dev}_ocr_features.jsonl` (từ, độ tin cậy, hộp; chỉ gắn cho bản ghi có chuỗi OCR tái tạo trùng byte với `source`, báo cáo tỷ lệ phủ) và `data/v2/{test,dev}_context.jsonl` (OCR của dòng trên và dòng dưới, cùng mức nhiễu, seed riêng; chỉ dùng cho ablation ngữ cảnh). Văn bản đích của dòng lân cận để trong file riêng chỉ dành cho phân tích.

### 4.3 Sinh cặp huấn luyện

Bộ trích v2 trong `src/datagen_v2.py` gọi cùng các bộ lọc theo dòng của `extract_candidates` (chỉ dòng văn xuôi 5–40 từ), với hai cờ tường minh: `allow_bg_image` (giữ trang có ảnh nền lớn nhưng chữ là vector, như HDB, DBD) và `split_spreads` (tách trang hai mặt theo đường giữa). Khi tắt cả hai cờ, bộ trích phải tái tạo đúng thống kê trích xuất trong `dataset.meta.json` cho 20 PDF test (kiểm thử hồi quy), để chắc rằng train được trích theo cùng quy tắc dòng với test. Bộ trích này chỉ dùng cho train và val-train; val và test-B chạy `build_dataset.py` nguyên trạng (mục 4.1). Mỗi dòng ghi lại đường trích của nó.

Lọc chất lượng:
- Bỏ trang có trên 50% span ẩn (lớp OCR sẵn có) hoặc font `GlyphLessFont`/`HiddenHorzOCR`.
- Cổng mật độ dấu tính trên chữ cái (số chữ có dấu trên số chữ cái, không tính chữ số), ngưỡng đặt dưới phân vị 1% của các trang đã biết là tốt; phải loại được bản VI của VCI hỏng mã hóa trên Vietstock. Báo cáo số trang BCTC bị cổng này loại.
- Cổng lệch lớp văn bản: OCR ảnh sạch 300 dpi so với văn bản PDF; ngưỡng đặt ở phân vị 99% CER ảnh sạch của các trang không có ảnh nền thuộc doanh nghiệp val (dự kiến khoảng 0,10, không phải 0,5). Báo cáo tỷ lệ loại theo doanh nghiệp và loại trang.
- Bỏ dòng có ký tự PUA hoặc ký tự định dạng ẩn; nhận diện ngôn ngữ theo dòng.
- QA 100 dòng train/val: kiểm tra tự động lớp văn bản, cộng hai lượt đọc ảnh dòng độc lập bằng hai mô hình đa phương thức như mục 4.5; bất đồng qua lượt phân xử thứ ba, mục chưa giải quyết bị loại. Nhóm kiểm tra ngẫu nhiên 10% số dòng này; cộng một lượt QA phân tầng tự động và kiểm tra trực quan bằng mô hình cho trang có ảnh nền và trang tách đôi.

Nhiễu: mỗi dòng gốc sinh hai biến thể, cố định trước khi xem bất kỳ kết quả nào: biến thể 1 là đúng cấu hình light hoặc heavy của v1 (luân phiên theo hash của id dòng), biến thể 2 là cấu hình `rand` lấy mẫu theo trang (90–200 dpi, blur 0–0,8, JPEG 20–90, xoay ±1,5° với xác suất 0,5, salt-and-pepper 0 hoặc 0,2–1,5%, dao động gamma/độ tương phản, co giãn nét với xác suất 0,2). Không có mục tiêu chung cho tỷ lệ dòng không đổi; tỷ lệ này để tự nhiên và được báo cáo theo (ngôn ngữ, cấu hình nhiễu). Kiểm tra nhiễu mô phỏng so với hồ sơ lỗi của các cặp light/heavy dựng từ doanh nghiệp val, không dùng dev v1 hay test.

OCR mọi dòng văn bản của trang một lần (`image_to_data --psm 7`), lưu từ, độ tin cậy, hộp, phiên bản Tesseract, hash traineddata và hash pixel.

Thành phần dữ liệu chế độ OCR, mỗi ngôn ngữ (tổng 100%; số thực tế báo cáo ở G1):

| Thành phần | Tỷ lệ mục tiêu | Thực tế ở G1 (VI; EN) |
|---|---|---|
| Cặp Tesseract thật, cấu hình light/heavy | khoảng 40% | 38,5%; 38,5% |
| Cặp Tesseract thật, cấu hình rand | khoảng 37% | 38,5%; 38,5% |
| Nhiễu văn bản tổng hợp chồng lên nguồn OCR (sai dấu; O/0, l/1, S/5, B/8 trong số; tách/gộp khoảng trắng; dấu câu lạc), lấy theo ma trận nhầm lẫn học từ cặp OCR của train | tối đa 15% | 15%; 15% |
| Dòng đối chứng: câu có lỗi ngữ pháp của tác giả, cắt thành dòng, có hoặc không có nhiễu OCR, đích là chính dòng có lỗi | 8% | 8%; 8% |

Số ví dụ chế độ OCR ở G1: train 100.533 (VI) và 106.533 (EN), val-train 17.912 và 16.507. Tỷ lệ dòng không đổi của train: VI light 62,3%, heavy 3,3%, rand 32,3%, toàn bộ 29,1%; EN light 85,3%, heavy 5,9%, rand 48,7%, toàn bộ 40,3%.

Cặp Tesseract thật chiếm ít nhất 77%. Dòng đối chứng chỉ lấy từ câu của doanh nghiệp train và chỉ gồm lỗi chèn bằng luật; bộ chèn lỗi được viết ngay ở G1 (không cần GPU) để mô hình OCR chính có dòng đối chứng từ đầu. Lỗi tự nhiên tìm thấy trong train chỉ được thêm về sau vào dữ liệu ngữ pháp (mục 5.6). Có kiểm tra tự động rằng id của chúng không giao với FinGram và test-B.

Không đưa vào dữ liệu chế độ OCR: nhiệm vụ bỏ dấu toàn phần (Tesseract gần như không bao giờ làm mất hết dấu của một từ; nhiệm vụ này thuộc các mô hình riêng của RQ3b), phần phụ dòng ngắn và ô bảng (không phục vụ giả thuyết nào; ứng dụng không đưa dòng dưới 5 từ và ô chỉ có số qua bộ sửa), và các tập sửa lỗi chính tả công khai (bmd1905, VSEC) vì chúng dạy mô hình thêm dấu câu và đổi chữ hoa.

Số liệu trong chế độ OCR giữ nguyên dạng thô, không thay bằng placeholder: mô hình phải học sửa nhầm chữ–số, và quy tắc số của guard-v2 bảo vệ giá trị.

Ngữ cảnh (chỉ cho ablation): dòng trên và dòng dưới xác định theo hình học (chồng lấn theo chiều ngang, khoảng cách ≤ 1,5 lần chiều cao dòng, nếu không thì để trống), luôn là OCR của dòng lân cận ở cùng mức nhiễu, không bao giờ là văn bản PDF. Mô hình chỉ xuất dòng cần sửa.

### 4.4 Chống rò rỉ dữ liệu

Đo trước bằng cách bỏ ra một doanh nghiệp: với 9 doanh nghiệp khác làm nguồn, 7,6% dòng test VI và 3,6% dòng test EN đã có bản gần trùng (`ratio ≥ 90`); với khoảng 25 doanh nghiệp dự kiến 12–20% (VI) và 6–10% (EN). Đây chủ yếu là văn bản kiểm toán và chính sách kế toán theo chuẩn mực. Phép đo thử cho thấy quy tắc so dòng với dòng bỏ sót câu bị ngắt dòng ở vị trí khác: 6 đích test VI nằm trọn trong một dòng vượt qua cả năm quy tắc cũ.

Thứ tự bắt buộc:
1. Trước khi khóa hash ở G1, cố định các tập đích: test v1, dev v1, test-B, val, FinGram pool của test (từ doanh nghiệp test-B) và của dev (từ doanh nghiệp val), danh sách tài liệu và ảnh cắt dòng của tập scan và của phần scan mặc định ứng dụng. Ảnh cắt scan chưa có văn bản đích ở G1, nên được OCR ngay trong container với cấu hình cố định của mục 4.5; chuỗi OCR này là đích đại diện của tập scan cho bước 2.
2. Lọc mọi đơn vị huấn luyện so với tất cả các tập đích trên. Đơn vị huấn luyện gồm: cặp dòng OCR, dòng đối chứng, câu ngữ pháp, trường ngữ cảnh của ablation, văn bản dùng cho RQ3b và dữ liệu huấn luyện mô hình cụm từ, KenLM.
3. Với mục tạo sau khi khóa (câu lỗi do LLM sinh, lỗi tự nhiên được đề xuất tự động, đích scan lấy từ bản số rồi kiểm tra trực quan): lọc ngược so với train bằng đúng các quy tắc dưới đây (theo dòng và theo nội dung chứa); mục nào khớp thì bị bỏ khỏi tập đánh giá và được đếm. Câu FinGram được lọc ngược ngay sau khi sinh (chiều 2026-12-14 đến trước 07:00 2026-12-15), trước khi kiểm định nhãn; đích scan được lọc ngược ở G7, và số dòng scan bị bỏ được báo cáo. Không bao giờ sửa train đã khóa.

Quy tắc loại (chuẩn hóa trước: NFC, casefold, bỏ dấu câu, chữ số thành 0):
- Theo dòng: trùng chính xác; trùng sau khi thay chữ số; `fuzz.ratio ≥ 85`; `token_set_ratio ≥ 95` và tỷ lệ độ dài ≥ 0,8.
- Theo nội dung chứa, tính từ phía tập đích trên văn bản nối liền: dựng chỉ mục n-gram từ trên văn bản nối liền của từng trang train, rồi trượt theo từng đích. Với đích từ 8 từ trở lên: loại mọi dòng train nằm trong một cửa sổ chứa ít nhất 50% số 8-gram từ của đích. Với đích dưới 8 từ: chỉ loại khi văn bản train chứa nguyên đích đã chuẩn hóa thành một đoạn liền (một cụm tài chính chung không đủ để loại). Với mọi đích dài từ 30 ký tự: loại thêm dòng có `partial_ratio ≥ 95`. Cách này bắt được câu bị ngắt dòng khác nhau giữa hai báo cáo.
- Đích đại diện của scan (chuỗi OCR, còn lỗi) dùng ngưỡng nới: `fuzz.ratio ≥ 80`, `partial_ratio ≥ 90` với đích từ 30 ký tự, và cửa sổ chứa ít nhất 30% số 5-gram từ của đích.
- Trong train, gom cụm gần trùng (`ratio ≥ 90`) và giữ tối đa 3 bản mỗi cụm.

Trước khi khóa, chạy thử toàn bộ bộ lọc và báo cáo số dòng train bị loại theo từng quy tắc, từng ngôn ngữ và từng loại trang (thuyết minh BCTC và tường thuật). Kết quả chạy thử là căn cứ để áp ngưỡng sàn và thứ tự bổ sung ở mục 4.1.

Val được đặt vào tập đích, tức là train được lọc so với val như so với test. Cách này giữ nguyên val và làm cho điều kiện trùng lặp với train của val giống của test, nên việc chọn trên val không thiên về cấu hình ghi nhớ văn bản khuôn mẫu. Chi phí là mất thêm một phần dòng train (con số đo ở bước chạy thử), rẻ hơn việc chọn sai cấu hình.

Điểm trùng lặp có thang (thay cho cờ "khuôn mẫu" nhị phân): với mỗi dòng của test v1, test-B, val và scan, và mỗi câu FinGram test và dev, tính tỷ lệ 8-gram từ (5-gram cho dòng hoặc câu dưới 8 từ) có mặt ở bất kỳ đâu trong văn bản train trước lọc (với FinGram: cả văn bản dữ liệu ngữ pháp). Báo cáo CER, tỷ lệ làm tệ và tỷ lệ làm hỏng dòng sạch (với FinGram: F0.5 và tỷ lệ báo động sai) theo ba nhóm định trước: 0, (0; 0,5), ≥ 0,5, và tỷ lệ theo từng tài liệu.

Công bố: số dòng bị loại theo từng quy tắc; biểu đồ độ giống lớn nhất sau lọc tới mọi tập đích có văn bản ở G1 (phải dưới 85, và số lần khớp theo nội dung chứa phải bằng 0; scan được kiểm qua đích đại diện); danh sách id bị loại; số mục bị bỏ ở bước lọc ngược.

Nhiễm dữ liệu tiền huấn luyện: Qwen3.5 phát hành ngày 2/3/2026, nên có thể đã thấy các báo cáo 2024 công bố khoảng tháng 4/2025; ByT5 thì không. Phép thử rẻ: loss theo token của mô hình gốc Qwen3.5 trên đích test v1 so với các dòng tương ứng của báo cáo 2025 (công bố sau ngày phát hành) của doanh nghiệp train. Nếu chênh lệch đáng kể, H5–H6 được ghi kèm cảnh báo.

### 4.5 Tập scan thật

Nguồn đã chốt sau G1a: ACB (VI), EIB (VI và EN), NVL (VI và EN), PDR (VI), không thuộc bất kỳ tập nào và không cùng tập đoàn với doanh nghiệp train nào. Mỗi mã có BCTC kiểm toán bản scan ký, đóng dấu và bản số có lớp văn bản của đúng cùng báo cáo, cùng năm; trang tương ứng trong báo cáo thường niên được ghi ở `data/v2/sources_scan.csv`. DCM không dùng vì do PVN chi phối, sẽ kéo POW và PVS ra khỏi train theo mục 4.1. Không dùng lớp OCR sẵn có. Các mã này bị loại khỏi train theo mã. Phần scan mặc định ứng dụng gồm RAL, KHG (VI, khoảng 80 dòng), cũng có đủ cặp bản scan ký và bản số, theo cùng điều kiện và quy trình nhãn dưới đây.

Lấy mẫu trang phân tầng giữa thuyết minh, các báo cáo chính và trang báo cáo kiểm toán/Ban Giám đốc theo đúng tỷ lệ tự nhiên của chúng; BCTC kiểm toán không có phần tường thuật. Lấy mẫu dòng: ít nhất 60% dòng văn xuôi qua bộ lọc 5–40 từ, ít nhất 30% dòng có số; tổng khoảng 300 dòng (khoảng 180 VI, 120 EN). Dòng scan EN chỉ lấy từ EIB và NVL.

Cắt dòng một lần ở G1 rồi cố định. OCR chạy trong container với đúng một cấu hình cố định từ bây giờ: Tesseract 5.3.4, tessdata_fast, `--psm 7` trên ảnh cắt dòng, không tiền xử lý (khớp phân phối huấn luyện). OCR này chạy ngay ở G1 và chuỗi của nó vừa là nguồn của tập scan, vừa là đích đại diện cho bước lọc rò rỉ (mục 4.4). Mỗi file OCR ghi phiên bản engine, leptonica và hash traineddata.

Nhãn bán tự động, do pipeline thực hiện:
- Đối chiếu trang scan với trang tương ứng trong bản số, chỉ tìm trên trang đó. Ghép mờ chuỗi OCR đại diện của ảnh cắt với các đoạn văn bản số sau NFC, casefold và gộp khoảng trắng; không bỏ dấu, chữ số hay dấu câu. Điểm ghép là `fuzz.ratio` trên thang 0–100; chỉ nhận điểm tốt nhất ≥ 90 và hơn ứng viên khác vị trí tốt thứ hai ít nhất 5 điểm (không có ứng viên thứ hai thì chỉ xét ngưỡng 90). Lấy nguyên đoạn bản số khớp làm đích; bỏ mục không xác định được trang tương ứng, điểm thấp hoặc khớp mơ hồ; lưu điểm ghép, trang và vị trí đoạn. Các ngưỡng này cố định ngay trong giao thức, trước khi có bất kỳ đầu ra hệ thống nào trên scan.
- Hai lượt đọc độc lập bằng hai mô hình đa phương thức thuộc hai họ khác nhau, đều không thuộc các hệ thống được đánh giá: mỗi lượt chỉ xem ảnh cắt và đích đề xuất, đánh dấu đồng ý/không đồng ý, kèm chuỗi sửa nếu không đồng ý; không xem kết luận của lượt kia hay đầu ra hệ thống được đánh giá. Bất đồng chuyển sang lượt phân xử thứ ba bằng mô hình không thuộc các hệ thống được đánh giá, dựa trên ảnh; mục vẫn chưa giải quyết hoặc không đọc được bị loại.
- Báo cáo số ảnh cắt ban đầu và số còn lại, số loại theo từng lý do (kể cả lọc ngược), mức đồng thuận của hai lượt đọc trước phân xử. Nhóm kiểm tra mẫu ngẫu nhiên có seed 10% nhãn còn lại, riêng cho scan đánh giá và scan mặc định ứng dụng; báo cáo số kiểm, số nhãn sai và tỷ lệ dòng còn lỗi kèm khoảng Clopper–Pearson hai phía 95%. Ghi rõ nguồn đích từ bản số và cách kiểm tra nhãn bán tự động.
- Phương án dự phòng theo thứ tự cắt: bỏ lượt đọc thứ hai, chỉ giữ một lượt kiểm tra trực quan bằng mô hình, vẫn kiểm tra ngẫu nhiên 10% và ghi rõ giới hạn; mục không chắc bị loại.

Không chia tập scan; toàn bộ là tập đánh giá. Bảng kết quả: một cấu hình OCR × {không sửa, S2S-B, LLM-0.8, mỗi hệ thống có và không có guard-v2}. Tập này chỉ đủ để thấy chiều và độ lớn của mức tác động, không đủ để phân biệt các hệ thống gần nhau.

### 4.6 Quy ước đầu vào

Runner, guard-v2 và `review.py` chỉ được đọc `id`, `lang`, `source` và các file phụ OCR (chuỗi OCR, độ tin cậy, hộp). Không được đọc `target`, `has_number` (tính từ đích), `noise` (nhãn mức nhiễu) hay `error_types` (nhãn QA). Ngưỡng của guard và ngưỡng tự áp dụng chỉ được phụ thuộc vào ngôn ngữ và độ tin cậy OCR, không phụ thuộc mức nhiễu. Có kiểm thử: xóa các trường cấm khỏi bản ghi và khẳng định đầu ra giống hệt từng byte.

### 4.7 Lưu trữ

Chỉ lưu URL, SHA-256 và cặp dòng đã sinh; không đưa PDF vào repo. Git chỉ chứa các mảnh gọn (`id`, `source`, `target`, nguồn gốc) dưới 50 MB mỗi file và một manifest hash. File đặc trưng OCR (từ, độ tin cậy, hộp) và trọng số mô hình nằm trong một kho dataset/model riêng tư trên Hugging Face; token lưu dưới dạng secret của Colab/Kaggle, không bao giờ commit. Danh sách nguồn mới ở `data/v2/sources*.csv`; không ghi thêm vào `data/sources.csv`.

Checkpoint: một checkpoint có trạng thái AdamW fp32 của Qwen3.5-2B fine-tune toàn phần vượt 20 GB, nên không lưu loại checkpoint đó. Quy tắc:
- Colab và Kaggle khởi động lại theo job: mỗi job Colab chạy trên một phiên riêng (mục 9.1). Job dài nhất khoảng 2 giờ trên L4 (RQ3b cỡ 2 triệu âm tiết); S2S-B và GR-S2S chạy trên Kaggle RTX PRO 6000 (K5 và K6), thời gian ở mục 9.2. Job bị ngắt được chạy lại từ đầu, không tiếp tục giữa chừng.
- Checkpoint tốt nhất trên val chỉ gồm trọng số mô hình, ghi vào đĩa tạm của máy (đĩa VM của Colab; `/tmp` trên Kaggle, ngoài `/kaggle/working`).
- Colab đẩy lên kho riêng tư trọng số cuối được chọn trên val cùng dự đoán và điểm số; thời gian đẩy đã tính trong mục 9.2 (khoảng 0,05 giờ mỗi GB). Notebook Kaggle chạy offline nên không đẩy: chỉ trọng số cuối cần cho vòng 2 hoặc cho ứng dụng (S2S-B, LLM-0.8, Qwen3.5-2B, ByT5-large, adapter LoRA) được ghi vào `/kaggle/working`, dưới 18 GB mỗi notebook vì thư mục này chỉ còn 20,9 GB; K5 lưu trọng số S2S-B và LLM-0.8 ở bf16 vào `K5_weights/` để K6 gắn lại; nhánh A chỉ ghi hash của checkpoint. Gói kết quả nhóm tải về không chứa trọng số.
- Hạn mức lưu trữ riêng tư của Hugging Face được kiểm tra ở G0.

## 5. Hệ thống

Mã định danh hệ thống dùng trong toàn bộ giao thức:

| ID | Hệ thống |
|---|---|
| OCR | chuỗi OCR gốc, không sửa |
| S2S-B | ByT5-base, fine-tune toàn phần, không ngữ cảnh, learning rate chọn trên val, 3 seed |
| LLM-0.8 | Qwen3.5-0.8B (bản chat, không thinking), fine-tune toàn phần, lệnh ngắn, không ngữ cảnh, learning rate chọn trên val, 3 seed |
| +G | hệ thống đi kèm guard-v2 (danh sách thành phần cố định ở G0, ngưỡng chọn trên val cho từng hệ thống) |
| CHÍNH | hệ thống được chọn giữa S2S-B+G và LLM-0.8+G theo quy tắc ở mục 6.2 |

### 5.1 Baseline

- OCR gốc.
- Các cấu hình zero-shot v1, giữ nguyên dự đoán đã khóa, làm mốc lịch sử.
- Zero-shot-v2: hai prompt basic và strict của v1 chạy lại không đổi trên Qwen3.5-2B, cùng máy, dtype, lớp mô hình, cách giải mã và hậu xử lý với các nhánh fine-tune của RQ4. Đây là nhánh prompt của RQ4; số v1 đã khóa chỉ để đối chiếu lịch sử.
- PB-Pham, PB-Pham+Dict, LM-viAccent và PB-Pham-OCR (mục 5.7).

### 5.2 Nhánh seq2seq

| Mô hình | Vai trò | Seed | Máy |
|---|---|---|---|
| ByT5-base (0,58B) | S2S-B, cặp chính | 3 | Kaggle RTX PRO 6000 (K5; L1 ở K6) |
| ByT5-base (S2S-B seed 1) | đối chứng cùng máy cho ByT5-base có ngữ cảnh và ByT5-base + DSC; dùng lại seed 1 của S2S-B | 1 | Kaggle RTX PRO 6000 (K5) |
| ByT5-large (1,23B) | cặp thăm dò với Qwen3.5-2B | 1 | Kaggle K1b (cổng), K1b2 (đầy đủ) |
| ByT5-small (0,30B) | mô hình nền cho ablation DSC (A0–A2) và RQ3b | xem 5.5, 5.7 | Kaggle K4 (DSC), L4 (RQ3b) |
| mBART-large-50 (0,61B) | đối chiếu byte với subword | 1 | L4 |
| vn-spell-correction-small | tiếp nối v1, chỉ VI; báo cáo sàn 3,9% dòng mất thông tin; một learning rate cố định, không quét | 1 | L4 |

Lý do chọn ByT5: không mất dòng đích nào; lỗi dấu và nhầm chữ–số chỉ là thay đổi một vài byte; mỗi chữ số là một byte. Stankevičius et al. 2022, được Do et al. trích dẫn, đã dùng ByT5 cho phục hồi dấu và sửa lỗi gõ ở 12 ngôn ngữ.

ByT5-large chỉ chạy đủ khi đạt điều kiện: trong cùng notebook K1b, chạy một lần tham chiếu ByT5-base ở nửa ngân sách với learning rate 2e-4 (giữa lưới, vì lần quét ByT5-base chạy song song trong K5), rồi thử ByT5-large với 2 learning rate ở nửa ngân sách; chỉ chạy bản đầy đủ nếu CER val VI heavy tốt nhất của ByT5-large thấp hơn lần tham chiếu ít nhất 5% tương đối. Hai bên so trên cùng máy, nên cổng không phụ thuộc vào việc K5 chạy xong trước hay sau.

mBART-50: đặt `src_lang = tgt_lang` (vi_VN hoặc en_XX) cho từng ví dụ, dùng `text_target`, `forced_bos_token_id` bằng mã ngôn ngữ khi sinh, label smoothing 0; ánh xạ `…` và khoảng trắng kép trước/sau; kiểm thử khứ hồi và sinh trên 20 dòng val mỗi ngôn ngữ.

### 5.3 Nhánh LLM

| Mô hình | Huấn luyện | Seed | Máy |
|---|---|---|---|
| Qwen3.5-0.8B | LLM-0.8: fine-tune toàn phần | 3 | Kaggle K5 |
| Qwen3.5-0.8B | LoRA r = 16 (B0 của ablation DSC). So với LLM-0.8 chỉ là thăm dò, vì khác notebook và đường kernel (cùng loại máy); phép so LoRA với toàn phần sạch nằm ở RQ4 trên Qwen3.5-2B | 3 | Kaggle K2LR (quét), K2S1–3 (đầy đủ) |
| Qwen3.5-2B (cùng checkpoint v1) | LoRA và fine-tune toàn phần (RQ4, cặp thăm dò) | 1 mỗi loại | Kaggle K1a (quét), K1a2 (đầy đủ) |
| Qwen3.5-4B | LoRA, `enable_thinking=False`, chỉ khi còn quỹ | 1 | Kaggle K3 (dự phòng) |

- Dùng lớp chỉ văn bản (`Qwen3_5ForCausalLM`) cho huấn luyện và suy luận; mọi nhánh Qwen của RQ4, kể cả zero-shot-v2, dùng cùng lớp này.
- Mô hình fine-tune dùng một lệnh ngắn cố định (không quá 12 token) kèm thẻ ngôn ngữ, không có ví dụ few-shot. Prompt dài của v1 (có ví dụ lấy từ dev v1) chỉ dùng cho baseline zero-shot.
- Định dạng huấn luyện và suy luận dùng chung một hàm dựng chat template; loss chỉ tính trên phần đầu ra. LM head chỉ tính ở vị trí có nhãn: gom trạng thái ẩn theo chỉ số nhãn của từng ví dụ rồi mới nhân với ma trận đầu ra (`logits_to_keep` giữ cùng vị trí cho cả lô nên sai khi độ dài khác nhau). Kiểm thử: trên một lô nhỏ có độ dài khác nhau, loss bằng loss tính trên toàn bộ logits.
- Giải mã tham lam, `max_new_tokens = 2 × số token của dòng nguồn + 16`, dừng ở xuống dòng.
- Suy luận chính thức ở bf16, không lượng tử hóa 4-bit; suy luận từ checkpoint đã gộp LoRA, cùng lớp mô hình với lúc huấn luyện.

Hậu xử lý chung cho cả hai nhánh, đặt trong module `src/postprocess.py` mà cả đường "thô" và đường "+G" đều gọi (đây là nghĩa của "đầu ra thô" trong mục 6.2): chuẩn hóa NFC và khoảng trắng hai đầu; nguồn rỗng thì đầu ra rỗng; phát hiện lặp prompt, lặp n-gram và tỷ lệ độ dài bất thường thì trả về nguồn; cắt phần sinh thừa bằng căn chỉnh cục bộ theo Kanerva (gap −1/−0,5, bỏ qua khoảng trắng), chỉ kích hoạt khi đầu ra dài hơn nguồn quá k ký tự hoặc có đuôi không căn được, cắt tại biên token, k chọn trên val. Cửa sổ ±1 từ của Do et al. không dùng. Báo cáo số dòng bị cắt và ΔCER do cắt ở từng hệ thống.

### 5.4 Lớp bảo vệ guard-v2

Module `src/guardrails.py`, dùng chung module tách chỉnh sửa `src/edits.py` (opcode mức từ trên tọa độ nguồn, các chỉnh sửa kề nhau được gộp để mỗi chỉnh sửa áp dụng độc lập được). `metrics_v2` (P/R theo chỉnh sửa) và `review.py` dùng cùng module này, nên số đo của guard mô tả đúng hành vi trong ứng dụng. Không sửa `correction_policy.py` (v1 vẫn dùng). Guard nhận đầu ra đã qua hậu xử lý chung (mục 5.3) và không lặp lại các bước đó. Danh sách thành phần cố định ở G0 sau khi các kiểm thử của mục này qua; mọi ngưỡng chọn trên val cho từng hệ thống; mọi kết quả báo cáo cả có và không có guard, cùng ablation từng thành phần trên val.

Mã guard đã commit ở c143461 theo bản nháp cũ (cổng so `fuzz.ratio` trên chuỗi còn khoảng trắng và chỉ theo dòng; chặn mọi thay đổi dấu phân cách; hàm tách chỉnh sửa nội bộ; bước cắt sinh thừa nằm trong guard). G0 sửa lại theo mục này; danh sách việc ở mục 10.

1. Biên dòng, xác định theo loại thao tác (không cần đích): hoàn tác dấu câu cuối được chèn thêm khi nguồn kết thúc bằng chữ hoặc số; cho phép thay hoặc xóa dấu câu cuối; hoàn tác đổi hoa/thường ký tự đầu, trừ cặp dễ nhầm về hình dạng (c, o, s, v, w, x, z, i/l, k, p, u); hoàn tác đổi kiểu nháy nhưng cho phép xóa nháy lạc. Kiểm thử bằng ví dụ thật, như 'bền vững:' → 'bền vững.' và 'Shareholders,’in' → 'Shareholders, in'.
2. Số liệu (các bước theo đúng thứ tự, bước trước được ưu tiên):
   - Bước 1, nhận diện mã, chạy trước mọi ánh xạ: một đoạn liền (không có khoảng trắng) có chữ số là mã nếu nó chứa bất kỳ chữ cái nào ngoài nhóm {O, o, l, I, |}, trừ S hoặc B nằm kẹp giữa hai ký tự là chữ số hoặc dấu phân cách. Ví dụ: 91B (B ở cuối), B09-DN, P73, 73/NQ-CP là mã; 2O24, 1.25O, l5, 1S0 không phải mã. Mã, số La Mã và đoạn không có chữ số thật luôn được giữ nguyên.
   - Bước 2, token số: đoạn dài nhất gồm chữ số, ký tự dễ nhầm và `.,:;'`, có ít nhất một chữ số thật, kèm `(`, `-`, `%` nếu có; tiền tố tiền tệ (VND, $) và dấu câu cuối câu được tách ra. Ánh xạ cho phép: O, o → 0; l, I, | → 1; S → 5 và B → 8 chỉ khi bị kẹp như ở bước 1.
   - Bước 3: mọi opcode chạm vào token số được nhận nguyên khối hoặc hoàn tác về đoạn nguồn.
   - Bước 4, tự động nhận khi chuỗi chữ số sau ánh xạ không đổi và kết quả đúng khuôn theo ngôn ngữ của dòng: VI `\d{1,3}(\.\d{3})*(,\d+)?`, EN `\d{1,3}(,\d{3})*(\.\d+)?`, số nguyên không nhóm có cùng số chữ số với nguồn, cộng năm, ngày và số mục (như 40.3). Token nguồn đã đúng khuôn thì không được đổi dấu phân cách (chặn 1,250 ↔ 1.250); token nguồn sai khuôn được phép sửa dấu phân cách nếu kết quả đúng khuôn.
   - Kiểm thử đơn vị cố định kết quả (thuộc điều kiện xong của G0): '91B' giữ nguyên; 'B09-DN' giữ nguyên; '2O24' → '2024' nhận; '1.25O' → '1.250' nhận; 'l5' → '15' nhận; '15OOO' → '15000' nhận; VI '10:000' → '10.000' nhận; '1,250' ↔ '1.250' bị chặn.
   - Kiểm thử thuộc tính: đầu ra có guard không chứa chuỗi chữ số nào không có trong nguồn và không suy ra được từ nguồn bằng ánh xạ cho phép.
   - Chế độ rà soát: mọi thay đổi số đều chờ người duyệt.
3. Cổng chấp nhận phỏng theo Do et al.: bỏ điều kiện "số từ không đổi" của bài; mọi so sánh làm trên chuỗi đã bỏ khoảng trắng, và chỉnh sửa chỉ thay đổi khoảng trắng luôn qua cổng.
   - Mức dòng (chặn đầu ra lạc đề): độ tương đồng chuẩn hóa giữa nguồn và đầu ra ≥ θ_sim, chênh lệch số ký tự ≤ θ_len (tương đối).
   - Mức chỉnh sửa (chặn thay thế quá xa): khoảng cách sửa tuyệt đối không tính khoảng trắng ≤ k_abs + k_rel × độ dài đoạn nguồn. Không dùng độ tương đồng chuẩn hóa ở mức này, vì sửa đúng trên từ ngắn có độ tương đồng thấp ('vôi' → 'với' 0,67; 'l5' → '15' 0,5). Thay thế chỉ khác dấu và thay thế chỉ khác ký tự dễ nhầm được miễn mức này, như ở cổng từ vựng.
   - θ_sim, θ_len, k_abs, k_rel chọn riêng trên val. Báo cáo tỷ lệ chấp nhận theo loại lỗi DAU/KT/SO/TACH/MAT trên val để thấy cổng có chặn sửa cấu trúc hay không. Kiểm thử: 'for the.sarvie'reporting' → 'for the same reporting' phải qua; phần viết tiếp prompt phải bị cắt.
4. Cổng từ vựng (tùy chọn, bật/tắt chọn trên val): chỉ nhận sửa một từ khi từ nguồn nằm ngoài từ điển hoặc có độ tin cậy OCR thấp. Thay thế chỉ khác dấu hoặc chỉ khác ký tự dễ nhầm được miễn kiểm tra từ điển (66% lỗi dấu ở VI light tạo ra một âm tiết hợp lệ khác); chúng được nhận khi log-xác suất của KenLM âm tiết (dùng chung với mục 5.7) tăng quá một biên chọn trên val, hoặc khi độ tin cậy OCR dưới ngưỡng. Từ điển dựng từ đích train, danh sách âm tiết tiếng Việt, từ điển tiếng Anh và tên khoản mục theo các chế độ kế toán doanh nghiệp (Thông tư 200/2014), tổ chức tín dụng, công ty chứng khoán (Thông tư 210/2014, 334/2016) và bảo hiểm; không dùng `data/terms.csv` vì đó là bộ từ dùng để chấm. Báo cáo DER có và không có cổng.

Các kiểm tra nguồn rỗng, lặp prompt, lặp n-gram và tỷ lệ độ dài thuộc hậu xử lý chung (mục 5.3), không phải thành phần của guard, nên có mặt ở cả đầu ra thô lẫn đầu ra có guard.

### 5.5 DSC (RQ5)

Công thức của bài: y_t = Σ_k w_k^(t) ⊙ x_{t−k}, bộ lọc sinh từ trạng thái ẩn qua phép chiếu hạng thấp, đặt trên Q, K, V.

Điểm khác với bài, liệt kê đầy đủ trong báo cáo:
1. Bài huấn luyện từ đầu mô hình decoder-only trên 15–100 tỷ token; ta gắn DSC vào mô hình đã huấn luyện sẵn rồi fine-tune (khoảng 2,4 × 10^7 byte mỗi lần chạy với ByT5-small, khoảng 10^7 token với Qwen).
2. Hạng: các lần chạy QKV chính của bài chọn R để khớp số tham số với biến thể theo head (H = 32); R = 16 là thiết lập cho mọi lớp tuyến tính. Ta dùng R = 16.
3. Độ rộng: encoder ByT5 dùng W = 5 đối xứng, không nhân quả; bài dùng W = 4 nhân quả xuyên suốt.
4. Khởi tạo: phép chiếu thứ hai bằng 0 để mô hình ở bước 0 cho đầu ra giống hệt mô hình gốc (đã kiểm chứng trên Qwen3.5-0.8B thật ở fp32: lệch logit tối đa 5e-5); bài khởi tạo 0 cộng bias ngẫu nhiên. Phép chiếu thứ nhất dùng N(0; 0,02²) như bài.
5. Kiến trúc: encoder–decoder với độ lệch vị trí tương đối của T5, trong khi bài đặt DSC trước RoPE.
6. Đối chứng khớp tham số: bài mở rộng chiều trung gian của MLP ở mô hình tĩnh (chú thích Bảng 1); A1-pm của ta thêm một nhánh hạng thấp cộng thẳng ở đúng vị trí của DSC. Cách này tách được phần đóng góp của việc sinh bộ lọc khỏi phần đóng góp của tham số thêm ở cùng chỗ. Phiên bản của bài (A1-mlp: thêm đơn vị MLP khởi tạo 0, khoảng 2,02 triệu tham số, 1 seed) chạy cuối notebook K4 nếu còn thời gian trước điểm dừng cứng.

Tiền lệ gần nhất về việc thêm tích chập động vào mô hình đã huấn luyện sẵn là Gu et al. 2026 (được bài DSC nêu); trích dẫn trong báo cáo.

Liên hệ với bài toán: một ký tự tiếng Việt có dấu chiếm 2–3 byte, một âm tiết trung bình 4,9 byte, nên ghép thông tin cục bộ có độ dài thay đổi là việc thường xuyên. Tác vụ Fuzzy Recall của bài (0,505 với tích chập tĩnh, 0,726 với DSC) là tác vụ tổng hợp trên mô hình một lớp, chỉ tương tự về bản chất với việc này.

Ablation chính trên ByT5-small, chạy trong notebook K4 trên Kaggle RTX PRO 6000, bf16 autocast với trọng số chủ và trạng thái Adafactor fp32; không ngữ cảnh nên chuỗi ≤ 320 byte kể cả tiền tố 8 byte, đủ dùng PyTorch thuần. Nhánh A ban đầu đặt trên RTX 2060 ở fp32. Ngày 2026-12-14, trước mọi lần chạy nhánh A, toàn bộ nhánh A được chuyển sang một loại máy khác, vì trên RTX 2060 cần 66–80 giờ còn trên RTX PRO 6000 khoảng 4–7 giờ. Chỉ máy, dtype và thời gian thay đổi; seed, ghép cặp thứ tự dữ liệu, số bước, lưới learning rate và quy tắc chọn giữ nguyên (sửa đổi giao thức ngày 2026-12-14):

| Nhánh | Mô tả | Tham số thêm | Seed |
|---|---|---|---|
| A0 | không tích chập | 0 | 3 |
| A1 | tích chập tĩnh trên Q/K/V của 12 lớp encoder, khởi tạo 0, W = 5 | khoảng 69 nghìn | 6 (5–8) |
| A1-pm | A1 cộng một nhánh hạng thấp R = 16 cùng số tham số với DSC, cộng thẳng vào đầu ra thay vì sinh bộ lọc | khoảng 2,02 triệu | 3 |
| A2 | DSC, R = 16, W = 5, có mặt nạ padding | khoảng 2,02 triệu | 6 (5–8) |

- Mọi nhánh dùng cùng một module (nhánh tĩnh là module DSC bỏ phần sinh bộ lọc), cùng dữ liệu, thứ tự dữ liệu theo seed, số bước (120 nghìn ví dụ), lịch learning rate, cùng máy, dtype và đường kernel, cùng micro-lô 64 không tích lũy gradient (lô hiệu dụng 64 như mọi họ khác; L4 hết bộ nhớ ở cấu hình này, RTX PRO 6000 thì không). A1 và A2 chạy theo cặp seed chung thứ tự dữ liệu và khởi tạo của các tham số dùng chung.
- Bộ tối ưu: Adafactor với `scale_parameter=False, relative_step=False, warmup_init=False` cho mọi nhánh A, learning rate quét trên A0 trong {3e-4; 1e-3; 3e-3} rồi dùng chung cho mọi nhánh. Không dùng AdamW vì trọng số fp32, gradient và hai trạng thái AdamW của ByT5-small cộng lại khoảng 4,8 GB, không còn chỗ cho activation trên card 6 GB; lý do này thuộc thiết kế ban đầu trên RTX 2060, và Adafactor được giữ sau khi đổi máy để không quy tắc nào của nhánh A thay đổi. Mặc định `scale_parameter=True` sẽ làm module khởi tạo 0 gần như đứng yên, cho kết quả không có khác biệt chỉ vì cấu hình. Kiểm thử: sau 200 bước, chuẩn của U và S ở mọi lớp DSC lớn hơn 10⁻³ lần chuẩn của W_q.
- Số cặp seed của A1/A2: mặc định n = 6. Sau khi xong 6 cặp, tính mức tác động phát hiện được trên val, MDE = 1,19 × độ lệch chuẩn của 6 hiệu d_s trên val VI heavy (5 bậc tự do); nếu MDE lớn hơn 10% CER val VI heavy trung bình của A1 thì thêm 2 cặp (n = 8). Thứ tự cắt (mục 10) có thể hạ xuống n = 5, không thấp hơn. Quyết định chỉ dựa trên val hoặc thời gian, không dựa trên test. K4 tính quy tắc này tự động sau cặp thứ 6 và chạy hai cặp thêm ngay trong notebook.
- Thêm một lần chạy 10% dữ liệu cho A1 và A2, 1 seed, thăm dò.
- Chuyển sang mô hình chính (thăm dò, là mục DSC bị cắt đầu tiên): nếu A2 có CER val thấp hơn A1 ở ít nhất ⌈5n/6⌉ trong n cặp đã xong lúc quyết định (5 trên 6, hoặc 5 trên 5), huấn luyện thêm ByT5-base + DSC (1 seed, notebook K6 trên Kaggle, so với S2S-B seed 1 cùng loại máy).
- Thời gian của từng nhánh lấy từ nhật ký huấn luyện, tính theo thời gian GPU bận.

Nhánh thăm dò trên Qwen3.5-0.8B LoRA (notebook K2LR (quét), K2S1–3 (đầy đủ) trên Kaggle, cùng kernel, cặp seed chung lô dữ liệu, 3 seed): B0 LoRA r = 16, tích chập đóng băng; B1 như B0 nhưng tích chập được huấn luyện; B2 B0 cộng DSC trên 18 lớp Gated DeltaNet (S khởi đầu bằng kernel đã huấn luyện sẵn và được huấn luyện); B3 LoRA r = 28 khớp số tham số của DSC chỉ trên GDN (7,37 triệu), tích chập được huấn luyện, α = 2r để giữ thang cập nhật theo hạng. Kiểm thử tương đương fp32 được chạy lại đúng trên thiết kế được huấn luyện. B2′ thêm DSC trên Q/K/V của 6 lớp attention, 1 seed, đã bị cắt ngày 2026-12-14 theo mục 10. Nhánh B kiểm tra cùng vị trí đặt với thí nghiệm GDN của bài (Bảng 1, PPL 18,75 → 17,95), tức phần mở rộng cho attention tuyến tính, không phải kết quả chính của bài trên QKV của Transformer.

Chỉ số chính là CER; phụ là DER, F0.5 theo loại lỗi (dự đoán DSC giúp lỗi dấu và ký tự, không giúp mất từ), tốc độ hội tụ trên val, số tham số và thời gian. Chẩn đoán: với ByT5 là ‖DSC(x)‖/‖x‖ theo lớp và phương sai của bộ lọc theo vị trí; với Qwen là ‖A(h)U‖/‖S‖. Không dùng kernel Triton của bài.

Khả năng cao nhất là không có khác biệt có ý nghĩa; kết quả đó vẫn được báo cáo đầy đủ kèm chẩn đoán.

### 5.6 Nhánh ngữ pháp (b)

Bằng chứng cho thấy cần tách rõ hai chế độ: một dòng vật lý không phải là một câu (50,8% dòng đích VI và 46,4% EN bắt đầu bằng chữ thường; chỉ khoảng 27% kết thúc bằng dấu câu). Các mô hình v1 áp cấu trúc câu lên dòng rời: bmd1905 thêm dấu câu cuối ở 666/668 dòng không có dấu câu cuối; CoEdIT viết hoa 68,5% dòng bắt đầu bằng chữ thường và thêm/bớt hư từ ở 23,2% dòng EN sạch. Một số chỗ CoEdIT sửa là lỗi thật của tác giả trong bản dịch tiếng Anh: đó là chỗ chế độ OCR phải giữ nguyên còn chế độ ngữ pháp nên gợi ý.

Quy ước của hai chế độ:

| | Chế độ OCR (bài toán chính) | Chế độ ngữ pháp (nhánh phụ) |
|---|---|---|
| Đơn vị | dòng vật lý | câu dựng lại từ các dòng đã khôi phục: nối theo bố cục, nối từ bị gạch nối (chỉ EN, có kiểm tra từ điển), tách câu bằng SaT (`wtpsplit`, giấy phép MIT, có tiếng Việt) |
| Đích | chép lại đúng văn bản in, kể cả lỗi của tác giả | bản sửa tối thiểu của câu tác giả viết |
| Được sửa | nhầm ký tự, dấu, nhầm chữ–số và dấu phân cách trong số (qua quy tắc số của guard), tách/gộp từ, ký tự OCR làm mất/thừa | hòa hợp, mạo từ, số ít/nhiều, thì và các từ đã/được/bị, giới từ và hư từ, cặp quan hệ từ, trật tự từ, câu thiếu thành phần, câu dính; lỗi chính tả do người viết (hỏi/ngã, s/x, tr/ch, l/n) |
| Cấm | sửa ngữ pháp, đổi từ, đổi kiểu dấu câu, viết hoa, nối tiếp câu, mở rộng viết tắt | viết lại cho hay hơn, đổi nghĩa; sửa số, đơn vị, tên riêng, thuật ngữ, viết tắt |
| Số liệu | giữ dạng thô | thay bằng placeholder `<N0>`, `<N1>`, tính chỉ từ chuỗi đầu vào bằng một regex cố định, giống hệt lúc huấn luyện và suy luận |
| Trong ứng dụng | chỉnh sửa không chứa số có thể được chọn sẵn khi độ tin cậy cao; số luôn chờ duyệt | không bao giờ tự áp dụng; là một lớp gợi ý riêng, ẩn dưới ngưỡng |

Thẻ chế độ: seq2seq dùng tiền tố `ocr vi:`, `ocr en:`, `gec vi:`, `gec en:`; LLM dùng lệnh ngắn cố định theo chế độ. Có kiểm thử rằng ánh xạ placeholder giống hệt khi có và khi không có đích.

Dữ liệu ngữ pháp:
- Chính: cặp lỗi tổng hợp sinh từ câu văn xuôi của doanh nghiệp train, chèn lỗi bằng luật theo phân loại VGEC (cấu trúc câu, cấu trúc ngữ đoạn, hư từ, dấu câu) và các lỗi đặc thù văn bản tài chính ("Qua kết quả … cho thấy", "Tuy … nên", "đã kiểm toán bởi", "của … của", "các những"), một lỗi mỗi câu, ghi lại vị trí; vùng số và thuật ngữ không bị chèn lỗi. Khoảng 35% cặp giữ nguyên. Lọc rò rỉ như mục 4.4.
- VI: thêm một phần `bmd1905/vi-error-correction-2.0` (MIT), tối đa 30 nghìn cặp, sau khi loại mọi cặp chỉ khác dấu câu hoặc chữ hoa.
- EN: ứng viên là W&I+LOCNESS v2.1 (34.308 câu train, có chú thích M2, giấy phép phi thương mại, cần đăng ký). Pipeline xử lý việc lấy dữ liệu ngày 2026-12-13–14; nguồn, cỡ và giấy phép được chốt ở G5; nếu không lấy được hoặc cần thao tác đăng ký ngoài pipeline thì chỉ dùng dữ liệu tổng hợp. Tập dev của W&I không bao giờ vào train.
- Lỗi tự nhiên được đề xuất tự động trong văn bản train, qua hai mô hình kiểm định như FinGram dưới đây rồi thêm vào dữ liệu ngữ pháp ở G5, qua cùng bộ lọc rò rỉ.
- Không dùng VGEC (VLSP 2026) để huấn luyện; nếu xin được dữ liệu thì chỉ dùng để đánh giá.

Hệ thống ngữ pháp (1 seed mỗi hệ thống; kết luận của họ G là về checkpoint cụ thể được giao, không về công thức huấn luyện):
- GR-S2S: ByT5-base huấn luyện chung hai chế độ: 160 nghìn ví dụ OCR như S2S-B cộng ví dụ ngữ pháp chiếm 30% tổng số, tức khoảng 230 nghìn ví dụ; cùng seed 1 và learning rate với S2S-B; huấn luyện và suy luận trên Kaggle RTX PRO 6000 (K6).
- GR-LLM: một adapter LoRA ngữ pháp trên Qwen3.5-0.8B, khoảng 60 nghìn ví dụ; learning rate lấy từ lần quét LoRA của B0 trong K2LR (luôn chạy ở vòng 1, mục 9.2), nếu chưa có thì 2e-4; huấn luyện và suy luận trên Kaggle trong K6.
- Baseline zero-shot: CoEdIT-large (EN), bmd1905 (VI), Qwen3.5-2B với prompt ngữ pháp (cả hai).

Quy tắc quyết định GR-S2S có thay S2S-B trong ứng dụng hay không (quy tắc quyết định, không phải suy luận thống kê; chấm trên val): ở cả 4 ô, cận trên một phía 95% của ΔCER(GR-S2S − S2S-B seed 1) từ bootstrap ghép cặp theo dòng, phân tầng theo doanh nghiệp, nhỏ hơn max(0,05 điểm %, 5% mức giảm CER của S2S-B); ước lượng điểm của tỷ lệ làm tệ và tỷ lệ làm hỏng dòng sạch tăng không quá 1 điểm %; NumBroken không tăng và ValueChangeIntroduced = 0 khi bật guard. Nếu không đạt, ứng dụng dùng mô hình chuyên biệt cho từng chế độ, và mức ảnh hưởng lẫn nhau giữa hai chế độ được báo cáo như một kết quả thăm dò.

Tập kiểm tra ngữ pháp trong miền (FinGram-VI, FinGram-EN):
- Pool câu ứng viên được cố định ở G1, trước khi khóa train, và nằm trong tập đích của mục 4.4: pool test khoảng 500 câu mỗi ngôn ngữ, tách bằng SaT từ văn bản của doanh nghiệp test-B; pool dev khoảng 150 câu mỗi ngôn ngữ từ văn bản của doanh nghiệp val.
- Test 200 câu mỗi ngôn ngữ: 40 câu lỗi thực tế do một LLM thương mại không thuộc các hệ thống được đánh giá sinh từ pool đã khóa, theo lệnh chèn đúng một lỗi thuộc một loại chỉ định trong phân loại kiểu VGEC, đích là câu gốc; 30 câu lỗi tự nhiên được đề xuất và sửa tối thiểu tự động từ mẫu ngẫu nhiên có seed của pool (EN chủ yếu từ bản dịch tiếng Anh; VI thiếu thì bù bằng câu do LLM sinh và ghi rõ số lượng, nguồn); 30 câu chèn lỗi bằng luật, có đích là câu gốc theo phép dựng; 100 câu đúng giữ nguyên văn báo cáo làm đích, trong đó ít nhất 30 câu "lạ nhưng đúng" (tiêu đề, liệt kê, trích dẫn văn bản pháp luật, câu nhiều số). Không dùng hệ thống nào được đánh giá để sinh hay lọc ứng viên. Câu thuộc 8 doanh nghiệp (VI) và 5 doanh nghiệp (EN); kiểm định theo câu không tính cụm này, nên kết luận chỉ cho đúng tập câu này.
- Dev 80 câu mỗi ngôn ngữ từ pool dev: 30 câu lỗi được sinh hoặc đề xuất tự động từ chiều 2026-12-14 đến trước 07:00 2026-12-15, 50 câu đúng. Test và dev được tạo trong các lượt chạy riêng với seed khác nhau, không dùng câu hay phản hồi kiểm định của test để sửa dev hoặc bộ sinh. Dev được lọc ngược ngay sau khi sinh, qua cùng quy trình kiểm định từ chiều 2026-12-14 đến trước 07:00 2026-12-15 và được khóa hash trước 07:00 2026-12-15, trước khi huấn luyện GR-*.
- Mỗi mục sinh lỗi (bằng luật hoặc LLM) hoặc lỗi tự nhiên được hai mô hình kiểm định độc lập thuộc hai họ khác nhau, đều không thuộc các hệ thống được đánh giá, kiểm tra: đúng một lỗi thuộc loại dự kiến, đích trôi chảy và sửa tối thiểu, loại lỗi đúng, số liệu không đổi. Câu đúng cũng được kiểm tra là đúng và giữ nguyên. Hai mô hình không thấy tầng nguồn của mục, không thấy kết luận của nhau; loại dự kiến chỉ được đối chiếu sau khi mỗi mô hình tự gán loại. Bất đồng qua lượt phân xử thứ ba bằng mô hình không thuộc các hệ thống được đánh giá hoặc mục bị loại; mục chưa chắc sau phân xử bị loại và được đếm. Lưu dạng M2 nhiều đáp án và jsonl (`id, lang, doc_id, source, references, types, origin`), cùng phiên bản mô hình, prompt, seed và quyết định kiểm định; khóa hash. Báo cáo Cohen κ trên quyết định chấp nhận và trên loại lỗi trước phân xử (kể cả loại "không lỗi"), số loại theo lý do và kết quả nhóm kiểm tra mẫu ngẫu nhiên có seed 10% riêng cho test và dev.
- Báo cáo ghi rõ nhãn bán tự động và cách kiểm tra. Họ G chỉ xác nhận hiệu quả trên tầng chèn lỗi bằng luật và tầng do LLM sinh đã qua quy trình này; câu đúng là đối chứng và dùng cho G3. Tầng lỗi tự nhiên được báo cáo thăm dò, riêng với các mục bù do LLM sinh.
- Mốc ngoài (chỉ kiểm tra hợp lý): EN 300 câu từ tập dev công khai của W&I+LOCNESS; VI là VSEC (chỉ đánh giá, phần chính tả) và VGEC nếu VLSP cấp dữ liệu.
- Phương án dự phòng nếu kiểm định nhãn chưa hoàn tất: chỉ báo cáo các mục đã qua kiểm định và các mốc ngoài; ghi rõ phần thiếu, số mục bị loại; họ G chuyển thành thăm dò nếu không đủ thành phần hoặc thiếu quy trình kiểm định đã định.

Chỉ số: EN dùng ERRANT F0.5; VI dùng bộ chấm M2 trên âm tiết; P/R/F0.5 mức phát hiện; GLEU là chỉ số phụ; tỷ lệ báo động sai trên câu đúng.

Bộ đo lẫn chế độ (đánh số liên tục):
- L1: câu lỗi do LLM sinh và lỗi tự nhiên của FinGram, không nhiễu OCR, cắt thành dòng, chạy chế độ OCR; lý tưởng là không sửa gì.
- L2: dòng OCR sạch mà CoEdIT hoặc bmd1905 thường sửa; chạy chế độ OCR, lý tưởng là không đổi.
- L3: dòng rời; đếm số lần thêm chữ hoa, thêm dấu câu cuối, cắt mất mẩu câu ở đầu hoặc cuối dòng.
- L4: câu nhiều số và thuật ngữ chạy chế độ ngữ pháp; báo cáo tỷ lệ placeholder bị mất hoặc nhân đôi (việc số không bị đổi được bảo đảm bằng kiểm thử đơn vị, không phải giả thuyết).
- L5: tỷ lệ câu đúng nhận ít nhất một gợi ý.
- Tỷ lệ chỉnh sửa lạc chế độ: phân loại từng chỉnh sửa thành loại OCR, loại ngữ pháp hoặc loại cấu trúc; bộ phân loại được pipeline kiểm tra trên mẫu nhỏ qua hai mô hình kiểm định độc lập.

Ứng dụng: hai lớp hiển thị riêng, "Khôi phục OCR" và "Gợi ý ngữ pháp/chính tả"; mỗi gợi ý có nhãn loại lỗi và mức tin cậy; gợi ý không được chồng lên vùng số hay thuật ngữ đã khóa; mỗi gợi ý cần bấm chấp nhận hoặc từ chối.

### 5.7 Thí nghiệm dựa trên phương pháp của Pham et al. (RQ3b)

Pham, Tran, Nguyen 2013 coi phục hồi dấu là dịch máy thống kê theo cụm từ: bảng cụm từ và mô hình ngôn ngữ kết hợp log-tuyến tính, trọng số chỉnh bằng MERT, biến thể +Dict thêm từ điển vào bảng cụm từ với trọng số 1. Bài so với công cụ n-gram kiểu viAccent và thắng rõ (BLEU 0,9850 so với 0,8875).

Hệ thống (chạy trên CPU trong container Linux):
- PB-Pham: mô hình cụm từ đơn điệu. Bảng cụm từ không dấu → có dấu với n ≤ 4 âm tiết, xác suất hai chiều p(e|f) và p(f|e); KenLM 3-gram và 4-gram; phạt cụm từ; trọng số log-tuyến tính chỉnh trên val bằng leo đồi theo tọa độ kiểu MERT. Vì bỏ dấu giữ nguyên số và thứ tự âm tiết, gióng hàng 1–1 có sẵn, không cần GIZA++ hay mô hình đảo trật tự; đây là chỗ đơn giản hóa so với Moses và được nêu rõ. Âm tiết lạ được chép nguyên.
- PB-Pham+Dict: thêm mục từ điển (danh sách từ ghép và âm tiết tiếng Việt mã nguồn mở, ghi giấy phép; tên khoản mục kế toán của mục 5.4; không dùng `data/terms.csv`) vào bảng cụm từ với xác suất 1.
- LM-viAccent: mô hình n-gram âm tiết 3/4-gram, giải mã Viterbi trên lưới ứng viên dấu, có và không có từ điển. Đây là ablation kiểu viAccent, tương ứng với phép so sánh trong Bảng 6 của bài.
- ByT5-small strip→restore với thẻ riêng `dia vi:`, 1 seed mỗi cỡ dữ liệu, AdamW với learning rate tốt nhất của ByT5-small trong lưới {1e-4; 2e-4; 4e-4} (quét trên val ở cỡ 0,25 triệu âm tiết, 3 lần chạy). Mỗi cỡ huấn luyện đúng 3 epoch, tối đa 350 nghìn ví dụ, để đường học không lẫn cỡ dữ liệu với ngân sách huấn luyện; số epoch thực tế ghi cạnh từng điểm.
- S2S-B (mô hình OCR chính) chạy trên đầu vào đã bỏ dấu, để đo mức chuyển giao.

Dữ liệu: toàn bộ văn bản VI của doanh nghiệp train (không cần OCR, không giới hạn theo doanh nghiệp), thêm báo cáo 2023 của chính các doanh nghiệp train nếu cần, tất cả qua lọc rò rỉ. Cỡ dữ liệu tính theo âm tiết: 0,25; 0,5; 1 và 2 triệu (cỡ 2 triệu chỉ khi đủ văn bản). Ở G1 văn bản VI sau lọc có 1,07 triệu âm tiết (91.648 dòng của 23 doanh nghiệp), đủ cho ba cỡ đầu; cỡ 2 triệu chỉ có khi thêm báo cáo 2023. Điểm nhỏ nhất của Pham là 50 nghìn câu, khoảng 1,1 triệu từ theo cách tách từ của bài (từ ghép được nối thành một đơn vị, như "biểu_diễn"), tức nhiều hơn 1,1 triệu âm tiết; lưới của ta nằm dưới và quanh điểm đó, và điều này được nêu rõ. Tập đánh giá: đích VI của test v1 và test-B đã bỏ dấu (100 × (10 + n) dòng: 1.800 khi n = 8, 1.600 khi n = 6), chạy một lần ở G7 và ghi vào nhật ký truy cập test; val là đích val đã bỏ dấu.

Chỉ số: độ khớp chính xác theo dòng (tương ứng "accuracy sentences" của Pham) là chỉ số chính; độ chính xác âm tiết là chỉ số phụ; thêm độ chính xác trên âm tiết mơ hồ, trên từ chỉ đơn vị cạnh số (tỷ/ty, triệu, nghìn, đồng), tỷ lệ đổi chữ gốc, số hoặc thuật ngữ. BLEU chỉ để đặt cạnh số của Pham làm bối cảnh. Số của Pham được trích nguyên văn làm bối cảnh, không quy đổi: độ chính xác câu 90,66% (50 nghìn câu, +Dict) và 92,00% (200 nghìn câu, +Dict, 4-gram), với câu dài trung bình 22,3 từ (Bảng 3, tr. 427); dòng của ta dài trung bình 17,3 âm tiết, miền và đơn vị khác nhau nên không so trực tiếp. Khoảng tin cậy bootstrap theo tài liệu.

Đưa phương pháp của Pham vào bài toán thật: PB-Pham-OCR là bộ sửa chỉ-dấu trên dòng OCR VI light và heavy. Mỗi âm tiết chỉ được đổi sang một dạng có dấu khác của cùng chữ gốc; thêm một đặc trưng thưởng cho việc giữ dạng OCR, trọng số chỉnh trên các cặp OCR của val. Mô hình không chạm được lỗi KT, SO, TACH, nên so sánh nó với S2S-B cho thấy rõ phần nào của lỗi dấu có thể sửa chỉ bằng mô hình ngôn ngữ và phần nào cần Transformer đọc cả chuỗi ký tự.

Trong báo cáo viết "dựa trên phương pháp của Pham et al.", không viết "tái hiện", vì cỡ dữ liệu, miền và công cụ khác bài.

### 5.8 Công thức huấn luyện chung

| Mục | Giá trị |
|---|---|
| Ngân sách | 160 nghìn ví dụ mỗi lần chạy đầy đủ (2.500 bước × lô hiệu dụng 64), như nhau cho mọi họ của so sánh chính và so sánh thăm dò (S2S-B, LLM-0.8, ByT5-large, Qwen3.5-2B, mBART-50, vn-spell-small, ByT5-base có ngữ cảnh, ByT5-base + DSC, các nhánh B); quét learning rate ở 50% ngân sách, 1 seed. Ngoại lệ có chủ đích: nhánh A của DSC 120 nghìn (cố định khi nhánh A còn đặt trên RTX 2060, giữ nguyên sau khi chuyển sang Kaggle), RQ3b 3 epoch theo cỡ dữ liệu (mục 5.7), GR-S2S khoảng 230 nghìn và GR-LLM khoảng 60 nghìn (mục 5.6) |
| Tăng ngân sách | chỉ xét một lần, trên lần quét nửa ngân sách của cặp chính ở learning rate được chọn, trước mọi lần chạy đầy đủ: nếu CER val giảm hơn 2% tương đối giữa bước 1.000 (64 nghìn ví dụ) và bước cuối (80 nghìn ví dụ) ở cả hai họ thì nâng ngân sách chung lên 240 nghìn (trần +50%) cho mọi họ dùng ngân sách chung. Chi phí dự phòng khoảng +0,5 giờ L4 và tối đa khoảng 42 giờ GPU tổng cộng trên Kaggle (mục 9.2). Hai lần quét ByT5-base và Qwen chạy đầu K5 trên cùng máy; K5 áp quy tắc với cả hai đường cong. Không họ nào chạy bản đầy đủ trước khi quyết định được biết; các họ khác chạy bản đầy đủ ở vòng 2 Kaggle hoặc sau quyết định ngân sách trên L4 (mục 9.2) |
| Lịch | warmup 5%, giảm tuyến tính về 10%, cắt gradient 1,0 |
| Độ chính xác số | bf16 autocast với trọng số chủ fp32 và trạng thái AdamW fp32 (bf16 thuần làm mất phần lớn cập nhật ở learning rate ≤ 5e-5); LoRA: mô hình nền bf16, adapter và module DSC fp32. Kiểm thử: sau 50 bước, thay đổi tương đối của một lớp được fine-tune toàn phần lớn hơn 0 |
| Đóng gói | không packing, không padding-free (tránh rò trạng thái GDN và tích chập qua biên ví dụ); dùng `group_by_length`; kiểm tra mặt nạ attention lúc chạy |
| Chọn checkpoint | mỗi 500 bước tính CER tham lam trên toàn bộ 1.200 bản ghi val (khoảng 0,02 giờ L4 với ByT5-small, 0,04 giờ với ByT5-base), giữ checkpoint tốt nhất (chỉ trọng số, mục 4.7). Không bao giờ dùng val-train để chọn |
| ByT5-base, ByT5-small của RQ3b | AdamW, lr {1e-4; 2e-4; 4e-4}, weight decay 0,01; max nguồn và max đích 320 byte kể cả tiền tố 8 byte; `max_new_tokens = min(384; 1,25 × số byte của dòng + 32)`, đếm số đầu ra chạm trần |
| ByT5-small của nhánh A (Kaggle K4) | Adafactor (`scale_parameter=False, relative_step=False, warmup_init=False`), lr {3e-4; 1e-3; 3e-3} quét trên A0; 120 nghìn ví dụ; micro-lô 64, không tích lũy gradient; cùng giới hạn 320 byte; lý do không dùng AdamW ở mục 5.5 |
| ByT5 có ngữ cảnh (ablation) | `ocr vi: <dòng>\n<120 byte cuối dòng trên>\n<120 byte đầu dòng dưới>`; ngữ cảnh bị cắt, dòng đích thì không; max nguồn 640 byte |
| ByT5-large | lr {5e-5; 1e-4; 2e-4} |
| mBART-50 | lr {1e-5; 3e-5; 1e-4}, label smoothing 0 |
| vn-spell-small | lr 5e-5 cố định, không quét (mô hình thăm dò ưu tiên thấp) |
| Qwen toàn phần | lr {1e-5; 2e-5; 5e-5}; tối đa 384 token |
| Qwen LoRA | r = 16, α = 32, dropout 0,05, mọi lớp tuyến tính trong GDN, attention và MLP; lr {1e-4; 2e-4; 4e-4} |
| ByT5 trên Turing (2060, T4) | fp32; ByT5 ở fp16 cho NaN |

## 6. Đánh giá

### 6.1 Chỉ số

Giữ nguyên các chỉ số v1 và mọi file đầu ra v1 (kể cả `formatting_view`); chỉ số mới nằm trong `src/metrics_v2.py`:
- CER, ΔCER (điểm %), WER: micro-average.
- CER_edge (lỗi ở biên dòng), thêm mới, không thay `formatting_view`.
- CER% có cắt của Kanerva: chỉ số phụ, vì không định nghĩa được trên dòng đã đúng.
- Tốt hơn/hòa/tệ hơn theo dòng (WorseRate); tỷ lệ làm hỏng dòng sạch (CleanCorr, chỉ có ý nghĩa ở light); tỷ lệ sửa đúng dòng lỗi; exact-line.
- P/R/F0.5 theo chỉnh sửa, cả theo số lượng và theo số ký tự, trên `src/edits.py`.
- Số liệu: phân loại theo token sau căn chỉnh: FORMAT (chỉ thêm/bớt phân cách nhóm cùng ký tự hoặc khoảng trắng), SEP_CHANGE (đổi giữa '.' và ',', mức S2, không suy luận tương đương giá trị), DIGIT_SUB, DIGIT_INS/DEL, SIGN, PCT, SPLIT/MERGE, DELETED, SPURIOUS, cộng lớp riêng cho số mục, số điều khoản nhận theo ngữ cảnh. NumAcc (tỷ lệ token số đích được tái tạo đúng nguyên văn), NumBroken, NumRepaired. ValueChangeIntroduced: số token số đích đúng hoặc chỉ khác FORMAT trong nguồn nhưng mang bất kỳ lớp đổi giá trị nào trong đầu ra, cộng số token SPURIOUS trong đầu ra không gióng được với số nào trong nguồn; đếm gộp, không bù trừ. Đơn vị và hệ số (triệu, tỷ, VND, million).
- Thuật ngữ: TermRecall (tỷ lệ lần xuất hiện thuật ngữ trong đích được tái tạo đúng trong đầu ra); TermBroken (trong các lần xuất hiện thuật ngữ đã đúng ở nguồn, tỷ lệ không còn đúng ở đầu ra; theo định nghĩa TermBroken của OCR bằng 0); TermRestored (trong các lần xuất hiện sai ở nguồn, tỷ lệ được sửa đúng); viết tắt: AbbrBroken, định nghĩa tương tự. Danh sách thuật ngữ chấm là `data/terms.csv` cộng một phần mở rộng chỉ dùng để chấm, lấy từ một bảng thuật ngữ tài chính song ngữ không dùng cho guard, cố định ở G1. Báo cáo riêng thuật ngữ có và không có trong từ điển của guard.
- Dấu (VI): DER với mẫu số cố định (16.778 âm tiết trên đích test v1; với tập gộp là tổng số âm tiết đích của tập gộp), luôn đi kèm SylER = (N − #OK)/N; tỷ lệ phục hồi dấu #{nguồn sai dấu → đầu ra đúng}/#{nguồn sai dấu}; tỷ lệ làm hỏng dấu #{nguồn đúng → đầu ra sai}/#{nguồn đúng}, tách riêng phần chỉ do dấu; lỗi vị trí dấu thanh tách riêng. DER giảm chỉ được công nhận khi SylER không tăng, theo điều kiện cụ thể ở H7.
- RQ3b: mục 5.7.
- Rà soát: risk–coverage, AURC, độ chính xác của phần tự áp dụng P_auto, khối lượng phải duyệt, CER còn lại với người duyệt lý tưởng.
- Độ nhạy chuẩn hóa (theo Kanerva): CER chính ở bốn mức: thô; NFC và khoảng trắng; thêm gộp kiểu nháy và gạch; thêm casefold.
- Tốc độ: số dòng/giây trên RTX 2060, CPU, L4 và RTX PRO 6000. Thời gian huấn luyện và tốc độ chỉ so giữa các hệ thống trên cùng máy; S2S-B và LLM-0.8 (đều trên Kaggle RTX PRO 6000, K5) được đo thêm tốc độ suy luận trên cùng một RTX PRO 6000 trong K6, chỉ trên val.

### 6.2 Thống kê và giả thuyết đăng ký trước

Thiết kế chung:
- Đơn vị là dòng, cụm là tài liệu (riêng H8, H9 cụm là doanh nghiệp). Kiểm định xác nhận chạy trên tập gộp test v1 + test-B cho từng ngôn ngữ: VI 10 + n tài liệu (18 khi n = 8; 16 khi n = 6), EN 15. n là số mã VI test-B thực dùng theo mục 4.1. Gộp hợp lệ vì test-B được dựng bằng đúng mã, sampler, hạn ngạch và cấu hình nhiễu của test v1. Kết quả riêng test v1 (mốc liên tục) và riêng test-B luôn được báo cáo kèm.
- Mức tác động: Δ_g là hiệu chỉ số giữa hệ thống và đối chứng trên cụm g (với CER: điểm %); ước lượng là trung bình không trọng số của Δ_g qua các cụm. Mọi quy tắc quyết định (kiểm định, điều kiện seed, quy tắc bất đồng, độ nhạy khuôn mẫu, C1) dùng ước lượng này. ΔCER gộp trọng số theo ký tự và khoảng tin cậy CR1 với t_{G−1} chỉ để mô tả.
- Kiểm định: hoán vị dấu chính xác theo cụm (liệt kê đủ 2^G tổ hợp), thống kê là trung bình của Δ_g. Holm trên p chính xác là thứ quyết định. Kèm biểu đồ rừng theo cụm.
- Light và heavy dùng chung đích nên là đo lặp, không phải hai lần độc lập.
- Máy: S2S-B và LLM-0.8 chạy trên Kaggle RTX PRO 6000 (K5; L1 ở K6), cả hai bf16 với trọng số chủ fp32; mỗi hệ thống quét learning rate, huấn luyện và suy luận chính thức trọn trên một loại máy (mục 9.3). H5, H6 so chất lượng đầu ra; thời gian chỉ được so trong cùng máy.
- Seed: S2S-B và LLM-0.8 có 3 seed; kiểm định dùng lỗi trung bình theo seed của từng dòng. Điều kiện vững: với H1–H4 và H7–H9, ước lượng của từng seed (so với OCR) đều cùng dấu có lợi; với H5–H6 (hai phía), cả 9 cặp seed (3 × 3) đều cùng dấu với ước lượng gộp trung bình theo seed. Holm bác bỏ mà điều kiện vững không đạt thì ghi "chưa vững". Ứng dụng dùng seed có CER val ở giữa, cố định trước test.
- Quy tắc bất đồng: nếu ước lượng của riêng test v1 và riêng test-B ngược dấu, kết luận được ghi "không nhất quán giữa hai tập" dù tập gộp đạt. Quy tắc này áp cho mọi giả thuyết họ H; với giả thuyết có guard nó đặc biệt quan trọng vì các thành phần guard đã được nghĩ ra từ việc xem đầu ra test v1.
- Hệ số thiết kế (DEFF) cho các khoảng của tỷ lệ: ước lượng trên chính dữ liệu test được chấm, theo cụm tài liệu, chặn dưới ở 1; đây là ước lượng phương sai, không phải bước chọn. DEFF trên val chỉ dùng cho τ của RQ6 và cho ước lượng lực trước khi chấm.

Quy tắc chọn hệ thống (cố định trước khi huấn luyện):
- Learning rate của mỗi họ: CER trung bình thấp nhất trên 4 ô val (đầu ra thô) ở lần quét nửa ngân sách.
- Ngưỡng guard của từng hệ thống: giảm CER trung bình 4 ô val (trung bình trên các seed) nhiều nhất với ràng buộc CleanCorr val ở light ≤ 2%, ngưỡng riêng theo ngôn ngữ.
- CHÍNH: hệ thống có CER trung bình 4 ô val thấp hơn giữa S2S-B+G và LLM-0.8+G, với ràng buộc CleanCorr val ở light của cả hai ngôn ngữ ≤ 2%; nếu cả hai vi phạm thì chọn hệ thống có CleanCorr thấp hơn; nếu bằng nhau thì chọn S2S-B+G.

Họ H (bài toán chính), Holm với α = 0,04, m = 9:

| ID | Hệ thống | Đối chứng | Chỉ số | Ô | Chiều | Số cụm G | p nhỏ nhất đạt được |
|---|---|---|---|---|---|---|---|
| H1 | S2S-B+G | OCR | CER | VI heavy | một phía, giảm | 10 + n tài liệu (18; 16) | 2⁻⁽¹⁰⁺ⁿ⁾ (3,8 × 10⁻⁶; 1,5 × 10⁻⁵) |
| H2 | S2S-B+G | OCR | CER | EN heavy | một phía, giảm | 15 tài liệu | 3,1 × 10⁻⁵ |
| H3 | LLM-0.8+G | OCR | CER | VI heavy | một phía, giảm | 10 + n tài liệu (18; 16) | 2⁻⁽¹⁰⁺ⁿ⁾ (3,8 × 10⁻⁶; 1,5 × 10⁻⁵) |
| H4 | LLM-0.8+G | OCR | CER | EN heavy | một phía, giảm | 15 tài liệu | 3,1 × 10⁻⁵ |
| H5 | S2S-B thô | LLM-0.8 thô | CER | VI heavy | hai phía | 10 + n tài liệu (18; 16) | 2¹⁻⁽¹⁰⁺ⁿ⁾ (7,6 × 10⁻⁶; 3,1 × 10⁻⁵) |
| H6 | S2S-B thô | LLM-0.8 thô | CER | EN heavy | hai phía | 15 tài liệu | 6,1 × 10⁻⁵ |
| H7 | CHÍNH | OCR | DER mẫu số cố định, kèm điều kiện SylER | VI heavy | một phía, giảm | 10 + n tài liệu (18; 16) | 2⁻⁽¹⁰⁺ⁿ⁾ (3,8 × 10⁻⁶; 1,5 × 10⁻⁵) |
| H8 | CHÍNH | OCR | TermRecall | heavy, VI và EN | một phía, tăng | doanh nghiệp có ít nhất một thuật ngữ, tối đa 15 + n (23; 21) | 2⁻ᴳ (1,2 × 10⁻⁷ khi G = 23; 4,8 × 10⁻⁷ khi G = 21) |
| H9 | CHÍNH | OCR | NumAcc với guard bật | heavy, VI và EN | một phía, tăng | doanh nghiệp có ít nhất một token số, tối đa 15 + n (23; 21) | 2⁻ᴳ (1,2 × 10⁻⁷ khi G = 23; 4,8 × 10⁻⁷ khi G = 21) |

Các cặp số trong ngoặc lần lượt ứng với n = 8 và n = 6. Khi khóa dữ liệu, tính lại p nhỏ nhất theo số cụm thực có của từng giả thuyết và ước lượng lại lực trên val theo n thực tế, trước khi chấm test.

Ghi chú về H7: H7 chỉ được công nhận khi Holm bác bỏ và đồng thời SylER gộp (trung bình theo seed) của CHÍNH trên VI heavy không lớn hơn của OCR, và điều này cũng đúng với từng seed. Nếu Holm bác bỏ mà điều kiện SylER không đạt, H7 được ghi "không công nhận: DER giảm kèm mất âm tiết".

Ghi chú về H8, H9: ở test v1, bản EN của mỗi doanh nghiệp là bản dịch của bản VI, nên thuật ngữ và số liệu của hai bản phần lớn song song. Vì vậy cụm là doanh nghiệp: cộng các lần xuất hiện ở VI và EN của cùng doanh nghiệp rồi mới tính Δ_c. Số cụm tối đa là 10 doanh nghiệp test v1 + n VI test-B + 5 EN test-B = 15 + n (23 khi n = 8; 21 khi n = 6).

Ghi chú về H9: OCR có NumRepaired = 0, còn guard cho phép sửa nhầm chữ–số và dấu phân cách sai khuôn; NumAcc chỉ tăng khi các lần sửa số đúng vượt qua guard và nhiều hơn các lần làm hỏng. Vì vậy H9 là đại lượng đo được, không đúng sẵn do thiết kế. Trên test v1 heavy, mọi tài liệu đều có token số mà guard cho phép sửa (VI 44, EN 30).

Ngưỡng Holm nhỏ nhất là 0,04/9 = 0,0044. Với VI G = 18, p nhỏ nhất là 3,8 × 10⁻⁶ một phía và 7,6 × 10⁻⁶ hai phía; với G = 16, tương ứng 1,5 × 10⁻⁵ và 3,1 × 10⁻⁵. Họ H vẫn kiểm định được ở cả hai trường hợp vì p nhỏ nhất vẫn dưới ngưỡng Holm. Để thấy mức chịu đựng, theo kiểm định dấu (khi các |Δ_g| bằng nhau), số cụm ngược chiều tối đa vẫn đạt ngưỡng 0,0044 là: VI G = 18 một phía 3, hai phía 2; VI G = 16 một phía 2, hai phía 2; EN G = 15 một phía 2, hai phía 1; H8, H9 với G = 21 hoặc 23 một phía 4. Chỉ dùng test v1 (G = 10) thì không được có tài liệu nào ngược chiều, đó là lý do kiểm định xác nhận đặt trên tập gộp. Lực và p nhỏ nhất được tính lại theo n thực tế khi khóa dữ liệu.

Tiêu chí chấp nhận (áp cho CHÍNH và báo cáo cho cả S2S-B+G, LLM-0.8+G). Đây là các điều kiện phải cùng đạt (nguyên tắc giao–hợp), mỗi điều kiện ở mức 0,05 một phía, không cần hiệu chỉnh bội và không nằm trong họ H. Mọi cận trên của tỷ lệ là cận Wilson 95% với cỡ mẫu hiệu dụng n/DEFF.
- C1. Không kém hơn ở light: kiểm định hoán vị dấu một phía trên Δ_g − δ, H0: trung bình Δ_g ≥ δ. δ = 0,1 × trung bình không trọng số theo tài liệu của CER OCR trên ô light của tập gộp, chỉ tính từ `source` và `target`, cố định ở G1 khi khóa test-B. Trên test v1 (CER gộp) giá trị này khoảng 0,13 điểm % ở VI light và 0,026 điểm % ở EN light. Giá trị cố định ở G1 (n = 8): δ VI = 0,1586 điểm % (trung bình CER OCR light 1,586% trên 18 tài liệu), δ EN = 0,0219 điểm % (0,219% trên 15 tài liệu). Biên tương đối thay cho mức chung 0,10 điểm %, vốn bằng 38% lỗi nguồn ở EN light nhưng chỉ 7,7% ở VI light (1,3066%). Lực của C1 được ước lượng trên val trước khi chấm test; nếu dưới 0,5, C1 vẫn được áp nhưng báo cáo ghi rõ là thiếu lực.
- C2. Cận trên của WorseRate ở mỗi ô light dưới 5%.
- C3. Cận trên của tỷ lệ làm hỏng dấu ở VI light dưới 1% (đơn vị âm tiết đúng ở nguồn).
- C4. ValueChangeIntroduced = 0 trên toàn tập gộp (cả bốn ô). Nếu lớn hơn 0, hệ thống bị ghi là không đạt tiêu chí an toàn số; số liệu không bao giờ được tự áp dụng trong ứng dụng, bất kể kết quả này.
- C5. Cận trên của TermBroken(hệ thống + G) không quá 1 điểm % (đơn vị là lần xuất hiện thuật ngữ đúng ở nguồn; TermBroken của OCR bằng 0 theo định nghĩa).
- C6. Lẫn chế độ: cận trên của tỷ lệ dòng L1 bị sửa không quá 5%, cụm là doanh nghiệp. L1 được đo ở lượt niêm phong thứ hai (mục 6.3) cho S2S-B, LLM-0.8 và GR-*, mỗi hệ thống trên máy của nó (S2S-B, LLM-0.8, GR-S2S, GR-LLM trên Kaggle RTX PRO 6000 trong K6); các hệ thống Kaggle khác không đo L1.
- C7. Không có đầu ra lặp prompt trên val và test.
Hệ thống không đạt vẫn được báo cáo đầy đủ, nhưng không được khuyến nghị cho chế độ tự áp dụng.

Họ D (DSC), một giả thuyết, α = 0,05 một phía, tách riêng vì là câu hỏi kiến trúc khác:
- D1: ByT5-small A2 (DSC) có CER thấp hơn A1 (tích chập tĩnh) trên VI heavy của tập gộp. Seed là yếu tố ngẫu nhiên: với mỗi cặp seed s, d_s = trung bình không trọng số theo tài liệu của CER(A2_s) − CER(A1_s); kiểm định t ghép cặp một phía trên n cặp đã xong, bậc tự do n − 1, với n ∈ {5, 6, 8} xác định theo quy tắc ở mục 5.5 (chỉ dựa trên val hoặc thời gian). Điều kiện vững: khoảng tin cậy 95% bootstrap hai tầng (seed × tài liệu) của trung bình d_s nằm hoàn toàn dưới 0; nếu chỉ kiểm định t đạt thì ghi "chưa vững". Mức tác động phát hiện được với lực 80% là khoảng 1,36; 1,19 và 0,98 độ lệch chuẩn của d_s với n = 5, 6 và 8.
- Thăm dò: A2 so với A1-pm, A2 so với A0, A1-mlp nếu chạy, chế độ 10% dữ liệu, các nhánh B trên Qwen (cùng cách phân tích theo seed), ByT5-base + DSC.

Họ G (nhánh ngữ pháp), Holm với α = 0,01, m = 3, tách khỏi họ H. Tổng α của các kết luận thuộc chủ đề đăng ký (H và G) là 0,05; họ D trả lời một câu hỏi riêng và được báo cáo riêng.
- GRAM: hệ thống có F0.5 cao hơn trên FinGram-dev (VI và EN gộp) giữa GR-S2S và GR-LLM, ở một ngưỡng tin cậy chung cho hai ngôn ngữ chọn trên dev theo quy tắc: F0.5 cao nhất với điều kiện có không quá 5 báo động sai trên 100 câu đúng của dev (5%). Baseline so sánh: baseline zero-shot có F0.5 trên dev cao nhất của từng ngôn ngữ.
- G1: GRAM có F0.5 cao hơn baseline trên FinGram-VI test, tính trên tầng chèn lỗi bằng luật, tầng do LLM sinh đã qua quy trình kiểm định ở mục 5.6 và tầng câu đúng; kiểm định ngẫu nhiên hóa xấp xỉ ghép cặp theo câu, một phía, 10⁵ lần lấy mẫu (p nhỏ nhất khoảng 10⁻⁵). Kết luận chỉ cho tập kiểm tra với nhãn bán tự động này.
- G2: như G1 trên FinGram-EN.
- G3: tỷ lệ báo động sai của GRAM trên 200 câu đúng (VI và EN gộp) ở ngưỡng triển khai nhỏ hơn 15%; kiểm định nhị thức chính xác một phía, H0: tỷ lệ ≥ 15%. Lực tính trước: bác bỏ khi có không quá 16, 17 hoặc 18 báo động sai ứng với mức Holm 0,0033, 0,005 hoặc 0,01; lực là 0,98–0,99 nếu tỷ lệ thật 5%, 0,76–0,89 nếu 7%, 0,21–0,37 nếu 10%. Quy tắc 5% trên dev làm cho một ngưỡng có tỷ lệ thật 10% chỉ qua được dev với xác suất khoảng 6%.
- Nếu G2 bị cắt (mục 10), họ G là Holm với m = 2 trên G1 và G3, vẫn α = 0,01.
- Tầng lỗi tự nhiên, các mốc ngoài và L1–L5 là thăm dò (C6 dùng L1 như tiêu chí an toàn, không phải giả thuyết).

Phân tích độ nhạy định trước (không phải giả thuyết):
- Văn bản khuôn mẫu: với mỗi giả thuyết họ H được xác nhận, ước lượng (trung bình không trọng số theo cụm) trên nhóm điểm trùng lặp bằng 0 phải cùng dấu và đạt ít nhất 50% mức tác động trên toàn tập; không làm kiểm định riêng vì nhóm này nhỏ hơn. Nếu không đạt, kết luận được ghi "phụ thuộc văn bản khuôn mẫu". Khoảng tin cậy của nhóm này vẫn được báo cáo.
- Chuẩn hóa: bảng độ nhạy ở mục 6.1.
- Cắt sinh thừa: kết quả có và không có bước cắt.

Mọi thứ khác là thăm dò: so sánh tốt nhất với tốt nhất giữa hai nhánh; cặp ByT5-large và Qwen3.5-2B; RQ4; RQ4b; B0 so với LLM-0.8 (khác notebook); ByT5-base có ngữ cảnh và ByT5-base + DSC so với S2S-B seed 1; mBART-50; vn-spell-small; RQ3b; tập scan; risk–coverage; kết quả trên test của quy tắc GR-S2S.

Rà soát (RQ6): ngưỡng tự áp dụng τ là ngưỡng nhỏ nhất trên val có cận dưới Clopper–Pearson một phía 95% của P_auto ≥ 0,95, tính với cỡ mẫu hiệu dụng; vì val cũng dùng để chọn hệ thống, bảo đảm này là xấp xỉ và được ghi như vậy. P_auto thực tế trên test báo cáo kèm khoảng tin cậy. Độ tin cậy mô hình lấy từ điểm chuyển tiếp của bước giải mã gộp theo chỉnh sửa. Đường risk–coverage chính là của đúng một checkpoint, seed được giao cho ứng dụng, vì đó là thứ ứng dụng chạy; đường có thêm sự đồng thuận giữa 3 seed được báo cáo phụ. Đóng góp của độ tin cậy OCR đo bằng AURC có và không có nó. Điểm số và độ tin cậy OCR của mọi tập test nằm sẵn trong gói niêm phong (mục 6.3), nên RQ6 không cần truy cập test lần hai.

### 6.3 Quy trình

1. Commit `docs/eval_protocol_v2.md` ở G0, trước mọi lần huấn luyện, và đẩy lên remote để có dấu thời gian. Giao thức gồm: tập dữ liệu và hash (điền lúc khóa ở G1 bằng commit bổ sung), quy ước đầu vào, hệ thống, quy tắc chọn, chỉ số, biên, seed, ngân sách, giả thuyết, thống kê, quy tắc truy cập test, chính sách sai lệch. Sửa đổi chỉ bằng commit có ngày và lý do, và không bao giờ cho một quy tắc sau khi đã thấy kết quả val liên quan.
2. Truy cập test: runner chỉ chạy trên test khi có cờ `--official_test`, và từ chối nếu hash của giao thức không khớp với commit đã đẩy; mọi lần chạy ghi vào `results/v2/test_access.log`. RQ3b và bộ đo L1 cũng ghi vào nhật ký này. Notebook Kaggle chạy offline: notebook K0 có internet clone repo ở một commit được ghim, notebook GPU gắn đầu ra của K0, kiểm tra hash của giao thức trong commit đó, rồi mới cho chạy job có `--official_test`.
3. Dự đoán niêm phong, lượt 1: mỗi lần huấn luyện xong, job sinh vào một gói riêng dự đoán val và dự đoán test (test v1, test-B, scan), luôn kèm `--save_scores` và độ tin cậy OCR. Trên Colab, SHA-256 của gói được ghi vào nhật ký và đẩy lên remote ngay. Trên Kaggle (offline), notebook ghi gói và SHA-256 của nó vào đầu ra và nhật ký; thời điểm Kaggle lưu phiên bản notebook là dấu thời gian bên ngoài; nhóm tải gói về, tác tử đối chiếu SHA-256 với nhật ký của notebook, commit và đẩy SHA-256 trước khi mở gói.
4. Dự đoán niêm phong, lượt 2 (2026-12-15, 08:00–15:00): sau khi câu FinGram được khóa hash (trước 07:00 2026-12-15), chạy từ checkpoint đã lưu cho S2S-B và LLM-0.8 (Kaggle RTX PRO 6000 trong K6, gắn đầu ra của K5), 3 seed mỗi hệ thống, trên bộ đo L1. Checkpoint được lưu đúng dtype đã dùng cho suy luận niêm phong lượt 1; trước L1, job chạy lại 100 dòng val của lượt 1 trên cùng loại máy và báo cáo tỷ lệ đầu ra giống hệt. GR-S2S và GR-LLM (trong job huấn luyện của chúng trên Kaggle RTX PRO 6000 trong K6) chạy trên FinGram test, L1 và các bộ đo L ngay sau huấn luyện, vì FinGram đã khóa trước khi huấn luyện GR-*. Mỗi lần chạy được ghi vào nhật ký truy cập test như một lần truy cập riêng. Các hệ thống Kaggle khác không đo L1.
5. Gói niêm phong không được chấm cho đến G7, sau khi commit việc chọn trên val. Như vậy test vẫn được chấm đúng một lần và không cần chạy lại notebook Kaggle.
6. Mỗi hệ thống cố định bằng file cấu hình và hash; ghi lại repo và revision của mô hình gốc, SHA-256 của checkpoint và adapter, prompt, tham số giải mã, dtype, phiên bản thư viện, GPU, backend kernel thực tế (fla, causal_conv1d hoặc PyTorch), seed.
7. Toàn bộ suy luận chính thức của một hệ thống (val, test v1, test-B, scan, bộ đo) chạy trên một loại máy và một dtype (bảng ở mục 9.3). Kiểm tra tái lập: chạy lại 100 dòng val trên máy thứ hai và báo cáo tỷ lệ đầu ra giống hệt; không làm việc này trên test.
8. Mọi kết quả v2 nằm trong `results/v2/`. Script v2 mặc định ghi vào `results/v2/` và từ chối ghi vào đường dẫn của v1. Test CI kiểm tra SHA-256 (chuẩn hóa LF) của toàn bộ 31 file trong `results/validation/frozen_inputs.json` và 8 file trong `data/dataset.postqa.json`, cùng `build_script_sha256` trong `data/dataset.lock.json`; hash được chép cứng trong test, không đọc từ manifest có thể sinh lại. Một job CI khác tính lại chỉ số từ các dự đoán đã commit trong `results/v2/` và so với file chỉ số đã lưu.

## 7. Ứng dụng: OCR và chế độ rà soát

OCR của test không đổi. Phần OCR dưới đây là tính năng của ứng dụng, không phải kết quả nghiên cứu; báo cáo không có so sánh "OCR cũ và OCR mới". Cải thiện mô hình OCR là đề tài của nhóm 12; kế hoạch gốc (trang 3) đã tách đề tài này khỏi đề tài đó và v2 giữ nguyên ranh giới ấy.

Nâng cấp OCR trong ứng dụng, chỉ phần mà bộ sửa cần:
- Giữ độ tin cậy từng từ mà ứng dụng hiện đang bỏ đi (`document_ocr.py:151-172`), đưa vào guard-v2 và giao diện rà soát.
- OCR hai lượt: psm 6 để lấy bố cục, sau đó psm 7 cho từng dòng, khớp phân phối dữ liệu huấn luyện.
- Engine: ứng dụng gọi Tesseract 5.3.4 trong image của container khi có Docker; nếu không có, dùng bản cài cục bộ và hiển thị phiên bản engine trên giao diện. Ngưỡng tin cậy được hiệu chỉnh cho 5.3.4.
- Tiền xử lý (chỉnh nghiêng, khử nhiễu, nhị phân hóa) và tessdata_best là tùy chọn. Mặc định của ứng dụng chọn trên một phần scan riêng (khoảng 80 dòng từ 2 doanh nghiệp khác với tập scan đánh giá, lấy đích từ bản số và kiểm tra theo mục 4.5); ảnh cắt của phần này được cố định ở G1, các doanh nghiệp này có trong bảng sở hữu và văn bản của chúng nằm trong tập đích của mục 4.4. Tập scan đánh giá không được dùng để chọn gì.
- Dòng dưới 5 từ và ô chỉ có số không đi qua bộ sửa; chúng giữ nguyên OCR và được đánh dấu chờ duyệt khi độ tin cậy thấp.

Chế độ rà soát:
- Module `src/review.py` dùng `src/edits.py`: tách chỉnh sửa, gán loại (Dấu, Ký tự, Số, Tách-gộp, Thiếu-thừa, Thuật ngữ, Ngữ pháp), độ tin cậy OCR và độ tin cậy mô hình, quyết định tự áp dụng, tự từ chối hoặc chờ duyệt, dựng văn bản cuối. Nhận diện thuật ngữ và viết tắt không dùng `data/terms.csv`.
- Runner có cờ `--save_scores` (điểm chuyển tiếp gộp theo chỉnh sửa); kiểm thử rằng đầu ra tham lam giống hệt từng byte khi bật cờ.
- Chỉnh sửa có số, đơn vị, viết tắt hoặc gợi ý ngữ pháp không bao giờ tự áp dụng (có kiểm thử).
- API `/api/export` nhận {source, prediction, decisions theo edit_id}, dựng lại văn bản cuối ở máy chủ, và trả 409 khi còn chỉnh sửa số chưa duyệt.
- Xử lý cả trang bằng cách chia lô 20 dòng ở máy chủ; cập nhật kiểm thử e2e, `replay.json` và `record-demo.mjs`.
- Giao diện: bảng chỉnh sửa có nút chấp nhận/từ chối, xem trước văn bản cuối.
- Danh mục mô hình thay cho cách rẽ nhánh cứng hiện nay; nạp LoRA đã gộp; nạp ByT5-DSC bằng lớp riêng. Chọn dtype theo họ mô hình (T5: fp32 trên Turing, bf16 từ Ampere). Mặc định chạy ByT5-base trên RTX 2060. Từ 2026-12-14 RTX 2060 không còn chạy nhánh A của DSC, nên kiểm thử e2e trên GPU làm được bất cứ lúc nào; mô hình giả và `replay.json` vẫn dùng cho CI.

## 8. Báo cáo, slide, bảo vệ

- Nhóm tự viết báo cáo và slide sau G7; pipeline chỉ bàn giao mã, kết quả, bảng và hình. Giữ tiêu đề và các mục RQ1–RQ4 của v1 thành phần "Mốc zero-shot".
- Sửa các câu mà v2 làm cho lỗi thời: `intro.tex:4` (sửa ngữ pháp "sai mục tiêu khôi phục nguyên văn"), `intro.tex:14` ("không tuyên bố benchmark sửa ngữ pháp"), `intro.tex:19` ("không đề xuất kiến trúc hay fine-tune mới"), `conclusion.tex:4` ("không suy ra năng lực sửa ngữ pháp/cấu trúc câu"), cùng các câu "không fine-tune", "chỉ inference", "18 cấu hình" và mô tả OCR của demo. Cách viết mới: vế ngữ pháp và cấu trúc câu của chủ đề được trình bày qua phép đo việc mô hình sửa câu áp cấu trúc câu lên dòng rời, quy ước hai chế độ, và nhánh gợi ý ngữ pháp có phạm vi hẹp.
- Viết lại `related.tex`: với mỗi bài trong bốn bài, nêu rõ phần kế thừa, phần dựa theo phương pháp và phần đối chiếu; thêm một đoạn cho DSC. Với Do et al.: nêu rằng lõi đối chiếu văn bản tham chiếu không dùng được vì không có văn bản tham chiếu gióng hàng cho từng dòng test, và văn bản tham chiếu tự nhiên (báo cáo năm trước của cùng công ty) bị loại khỏi mọi tập vì rò rỉ. Nếu còn thời gian, đo trên CPU tỷ lệ dòng test có bản khớp `ratio ≥ 90` trong báo cáo năm trước, như một phân tích phụ.
- Thêm bảng kết quả họ H và tiêu chí chấp nhận, bảng DSC, bảng RQ3b, đường risk–coverage, bảng scan thật, bảng tốc độ, bảng độ nhạy chuẩn hóa, bảng nhánh ngữ pháp.
- Sửa `build_report.py`: đọc giá trị đủ độ chính xác từ `results/metrics/*.json` và làm tròn đúng một lần bằng `Decimal(str(x)).quantize(..., ROUND_HALF_UP)` (không làm tròn lại số đã làm tròn 4 chữ số trong `summary.csv`); tên mô hình đọc từ sổ đăng ký lần chạy; sinh macro `numbers.tex` để văn bản và bảng không lệch nhau; dấu thập phân thống nhất.
- `refs.bib`: thêm DSC, ByT5, LoRA, mBART-50, M2/ERRANT, ICDAR 2019, Stankevičius et al. 2022, Gu et al. 2026, SaT; sửa `K{"a}pyaho` thành `K{\"a}pyaho`; giữ khóa `do2025`.
- `docs/defense.md`: thêm câu hỏi vì sao fine-tune vẫn đúng đề tài (lý do của chính kế hoạch gốc, trang 4: fine-tune được hoãn vì cần tập huấn luyện tách theo công ty, và v2 dựng tập đó), chống rò rỉ thế nào, vì sao DSC gắn vào mô hình có sẵn và khác bài ở đâu, vì sao không nâng cấp OCR của test và không làm cải thiện OCR (nhóm 12), nhánh ngữ pháp liên hệ với chủ đề và bốn bài tham khảo thế nào, vì sao không dùng lõi đối chiếu tham chiếu của Do et al.
- Nhóm báo thầy về việc bỏ quy tắc tự đặt "không fine-tune" và thay đổi phạm vi (nhánh ngữ pháp, DSC), cung cấp hạn nộp ngày 2026-12-15; trưởng nhóm đã quyết định bỏ quy tắc, việc thông báo không chặn G2.

## 9. Hạ tầng tính toán

Mục này được tính lại ngày 2026-12-14 hai lần: lần đầu theo số đo trên Colab L4 (2026-12-13–14) và việc nhóm có thêm RTX PRO 6000 trên Kaggle; lần hai theo hạn chót mới: mọi mã, mọi lần chạy, đánh giá niêm phong và repo sạch trên GitHub trước 2026-12-15 23:59 (+07). Hàng đợi Colab một L4 (khoảng 21 giờ nối tiếp) không xong kịp, nên mọi job L4 dài hơn khoảng 1 giờ chuyển sang Kaggle. Ngày 1 của lộ trình là 2026-12-13.

### 9.1 Máy và quy tắc

| Máy | Việc |
|---|---|
| RTX 2060 6 GB, Windows | kiểm thử cục bộ, sinh dữ liệu trong Docker (CPU), ứng dụng và demo (G6) kể cả kiểm thử e2e trên GPU, baseline chạy CPU trong container; không chạy lần huấn luyện nào của nghiên cứu |
| Colab Pro, L4 24 GB (bf16), điều khiển bằng CLI trong WSL | một hàng đợi nối tiếp chỉ gồm job ngắn, không chặn việc nào khác: phép thử nhiễm dữ liệu tiền huấn luyện, RQ3b ByT5-small, mBART-50, vn-spell-small, baseline ngữ pháp zero-shot (kể cả phần của chúng trong lượt niêm phong 2) |
| Colab T4 16 GB | được cấp song song với L4 nhưng không dùng: ByT5 phải chạy fp32 trên Turing. Nếu buộc phải dùng: trọn một hệ thống trên T4, không bao giờ cho Qwen có DSC |
| Kaggle RTX PRO 6000 Blackwell 96 GB, 3 tài khoản, tối đa 2 phiên mỗi tài khoản, nhóm bấm chạy trên trình duyệt | notebook K0 có internet chuẩn bị mô hình, wheel và mã; các notebook GPU chạy offline: vòng 1 gồm K5, K4, K1b, K2LR, K1a; vòng 2 gồm K6, K2S1, K2S2, K2S3, K1a2, K1b2; K3 dự phòng; mỗi notebook dưới 12 giờ, điểm dừng cứng 10,5 giờ, đầu ra dưới 18 GB |
| CPU trong container | OCR, lọc rò rỉ, PB-Pham, PB-Pham+Dict, PB-Pham-OCR, LM-viAccent, KenLM |

RTX 2060: nhánh A của DSC đã chuyển sang Kaggle (K4) trước khi chạy lần nào, nên máy không còn bị giữ riêng. Máy phục vụ ứng dụng, kiểm thử và baseline CPU; kiểm thử GPU của ứng dụng chạy được bất cứ lúc nào. `src/jobqueue.py --mode resume` vẫn dùng cho việc cục bộ.

Colab: số dư hiển thị 194,68 unit sau bước đo; Colab cập nhật số dư chậm và bước đo ước tính tốn 0,94 unit từ 195,25, nên số dư thực khoảng 194,3 unit. `colab usage` cho thấy L4 tính 2,73 unit/giờ và T4 khoảng 1,32 unit/giờ. Giữ dự trữ 30 unit, còn khoảng 164 unit, tức khoảng 60 giờ L4; ràng buộc nay là thời gian, không phải unit. Tài khoản chỉ được cấp một L4 mỗi lúc: yêu cầu L4 thứ hai bị từ chối hai lần cách nhau khoảng 15 phút ("Allocation refused (precondition failed)"), nên mọi giờ L4 là giờ thực và chỉ có một hàng đợi. Mỗi job chạy trên một phiên riêng do `src/colab_jobs.py` tạo: `colab new`, kiểm tra tên GPU, tải lên gói mã ở một commit và dữ liệu, chạy job với nhịp tim mỗi 60 giây, gom và kiểm tra SHA-256 đầu ra, rồi `colab stop` trong khối finally. Không chạy nhiều job trong một phiên. Job tự đẩy trọng số cuối và dự đoán lên kho Hugging Face riêng tư trước khi kết thúc (mục 4.7). Trước mỗi job, số dư trừ chi phí ước tính (giờ của job cộng 0,15 giờ khởi tạo, nhân tốc độ tiêu đã đo) phải còn ít nhất 30 unit, nếu không hàng đợi dừng. Sau mỗi lần chạy, `colab sessions` phải không còn phiên nào. A100 và H100 bị chặn trong mã; G4 không dùng. Cách chạy ở `docs/v2_compute.md`.

Kaggle: nhóm có 3 tài khoản được cấp RTX PRO 6000 qua cuộc thi GPU, mỗi tài khoản tối đa 2 phiên đồng thời. Notebook cuộc thi chạy offline. Notebook K0 (CPU, có internet) tải revision mô hình đã cố định và wheel (transformers 5.26), lấy mã ở commit được ghim trên `main`; K0 chạy một lần ở tài khoản 1 rồi được chia sẻ. Mỗi vòng có một gói dữ liệu và mã riêng (`fin-ocrfix-bundle-r1`, `-r2`) dựng bằng `src/kaggle_bundle.py build-data`; gói vòng 2 mang ngân sách chung do K5 quyết định và `selections.json` của mọi notebook vòng 1 (lr, cổng, quy tắc của nhánh A), nên notebook vòng 2 không cần điền tham số. Đo môi trường: Python 3.13, torch 2.11 bản cu130 có sm_120, bf16 chạy được, `/kaggle/working` chỉ còn 20,9 GB, `/tmp` 2,7 TB, 190 GB RAM, 48 CPU. Ô đầu mỗi notebook kiểm tra GPU, phiên bản thư viện, đường kernel fla, hash của giao thức và đo thông lượng; nếu thông lượng thấp hơn dự kiến thì tự bỏ job ưu tiên thấp. Hàng đợi có điểm dừng cứng ở 10,5 giờ, chạy theo thứ tự ưu tiên và ghi kết quả từng job ngay khi xong. Checkpoint xử lý theo mục 4.7; riêng S2S-B và LLM-0.8, K5 ghi trọng số bf16 (đúng dtype của lượt niêm phong 1) ra `K5_weights/` ngoài gói kết quả để K6 gắn lại. Nhóm tải gói kết quả về và gửi lại. Hướng dẫn từng bước ở `docs/v2_kaggle.md`.

Môi trường: transformers 5.26 cố định ở mọi máy (trên Kaggle cài từ wheel của K0); `use_kernels=False` khi không có kernel `fla`/`causal_conv1d`, và provenance ghi backend thực tế. Mọi tải về trên máy cục bộ đặt ở ổ F.

### 9.2 Ma trận chạy và chi phí

Số đo (thay giả định cũ; thư mục `results/v2/colab/`):
- L4 tính 2,73 unit/giờ; một L4 mỗi lúc.
- ByT5-small qua `src/train_seq2seq.py` (Adafactor, lr 1e-3, lô hiệu dụng 64 = 32 × 2, `group_by_length`), bf16, dữ liệu tổng hợp theo phân phối độ dài của dòng val (VI trung bình 107 byte, EN 82, p99 khoảng 154): A0 63,2 ví dụ/giây, A1 57,8, A2 47,7, tức A1 chậm hơn A0 1,09 lần và A2 1,32 lần. Ở 128/128 byte, A0 đạt 53,4 ví dụ/giây, bằng 0,71 lần số đo `gpu-check` (74,9) dùng trước đây. Micro-lô 64 hết bộ nhớ trên L4; micro-lô 32 hết bộ nhớ khi cả lô dài 320/320 byte.
- Hệ số hiệu chỉnh: ma trận cũ ngầm định ByT5-small khoảng 92 ví dụ/giây trên L4 (RQ3b 347 nghìn ví dụ trong 1,05 giờ); số đo là 63,2, chậm hơn 1,45 lần. Giờ của các họ chưa đo (mBART-50, vn-spell-small, Qwen) bằng ước tính cũ nhân 1,45. ByT5-base tính theo tỷ lệ tham số với ByT5-small (1,94), tức khoảng 33 ví dụ/giây trên L4.
- Đánh giá val 1.200 bản ghi: khoảng 0,02 giờ với ByT5-small, 0,04 giờ với ByT5-base. Suy luận niêm phong (val, test v1, test-B, scan; khoảng 7 nghìn dòng): 0,1 giờ với ByT5-small, 0,2 giờ với ByT5-base.
- Khởi tạo mỗi phiên Colab: 0,15 giờ; mỗi job một phiên.
- RTX PRO 6000 chưa đo: lấy 3–4 lần L4 đã đo. Giờ Kaggle ghi thành khoảng, cận dưới ứng với 4 lần, cận trên ứng với 3 lần (`python -X utf8 src/kaggle_bundle.py schedule`).
- FLOP huấn luyện: 6·N·T cho fine-tune toàn phần, 4·N·T cho LoRA (N là tham số không tính embedding).

Colab L4, một hàng đợi nối tiếp:

| Ưu tiên | Job | Số job | Giờ mỗi job, kể cả khởi tạo | Tổng giờ |
|---|---|---|---|---|
| 1 | Phép thử nhiễm dữ liệu tiền huấn luyện của Qwen3.5; đo micro-lô của mBART-50 và vn-spell-small | 1 | 0,5 | 0,5 |
| 2 | RQ3b ByT5-small: quét lr 3 lần ở cỡ 0,25 triệu âm tiết (0,4 giờ mỗi lần); 4 cỡ dữ liệu, 3 epoch (44, 87, 174, 347 nghìn ví dụ: 0,4; 0,6; 1,1; 1,95 giờ) | 7 | 0,4–1,95 | 5,3 |
| 2 | mBART-50: quét 3 lần ở 80 nghìn ví dụ | 3 | 0,5 | 1,5 |
| 3 | mBART-50 đầy đủ kèm suy luận, sau quyết định ngân sách của K5 | 1 | 0,5 | 0,5 |
| 3 | vn-spell-small, 1 lr, sau quyết định ngân sách của K5 | 1 | 0,45 | 0,45 |
| 4 | Baseline ngữ pháp zero-shot (CoEdIT-large, bmd1905, Qwen3.5-2B) trên FinGram dev, test và bộ đo L, sau khi FinGram khóa (lượt niêm phong 2) | 1 | 0,5 | 0,5 |
| | Tổng L4 | 14 | | khoảng 8,8 giờ, 24 unit; thêm khoảng 0,5 giờ nếu ngân sách tăng |

Kaggle RTX PRO 6000 (giờ: 160 nghìn ví dụ; trong ngoặc: 240 nghìn):

| Notebook | Vòng | Tài khoản | Nội dung | Giờ | Đầu ra |
|---|---|---|---|---|---|
| K5, cặp chính | 1 | 1 | chạy thử Qwen3.5-0.8B và ByT5-base; quét lr ByT5-base {1e-4; 2e-4; 4e-4} và Qwen3.5-0.8B toàn phần {1e-5; 2e-5; 5e-5}, mỗi lần 80 nghìn ví dụ; áp quy tắc tăng ngân sách với cả hai đường cong; S2S-B và LLM-0.8 × 3 seed xen kẽ với ngân sách đã quyết; ByT5-base có ngữ cảnh seed 1; suy luận niêm phong lượt 1 sau mỗi lần huấn luyện; ghi trọng số S2S-B và LLM-0.8 bf16 ra `K5_weights/` | 5,4–7,2 (7,1–9,4) | khoảng 10 GB |
| K4, nhánh A của DSC | 1 | 2 | kiểm thử tương đương fp32; chạy thử 200 bước kiểm tra U và S tăng; quét lr trên A0 3 × 60 nghìn; 6 cặp A1/A2; quy tắc số cặp trên val và 2 cặp thêm nếu kích hoạt; quy tắc chuyển sang ByT5-base + DSC; A0 và A1-pm seed 1, rồi seed 2–3; A1, A2 với 10% dữ liệu; A1-mlp nếu còn thời gian; suy luận niêm phong ngay sau mỗi lần huấn luyện | 5,1–6,8 | 1 GB |
| K1b, cổng ByT5-large | 1 | 2 | chạy thử; ByT5-base tham chiếu nửa ngân sách với lr 2e-4 (giữa lưới, vì lần quét ByT5-base chạy song song trong K5); ByT5-large 2 lr nửa ngân sách; cổng ở 5.2 | 1,2–1,6 | 1 GB |
| K2LR, quét lr nhánh B | 1 | 3 | chạy thử; quét lr LoRA trên B0 3 × 80 nghìn | 0,8–1,0 | 1 GB |
| K1a, RQ4 phần quét | 1 | 3 | chạy thử; zero-shot-v2 Qwen3.5-2B (prompt basic, strict); quét lr Qwen3.5-2B LoRA và toàn phần, mỗi loại 3 × 80 nghìn | 3,3–4,4 | 1 GB |
| K6 | 2 | 1 | gắn trọng số của K5 (kiểm hash và dtype bf16); với mỗi seed của S2S-B và LLM-0.8: chạy lại 100 dòng val của lượt 1, báo tỷ lệ đầu ra giống hệt, rồi L1 (lượt niêm phong 2); GR-LLM (lr LoRA của B0) với suy luận trên FinGram dev, FinGram test, L4, L5; GR-S2S (lr của S2S-B, ngữ pháp đúng 30% số ví dụ nhờ `--mode_share gec=0.3`) với suy luận trên val, FinGram dev, test, FinGram test và bộ đo L; đo tốc độ suy luận S2S-B và LLM-0.8 trên val; ByT5-base + DSC nếu K4 đạt quy tắc chuyển | 1,9–2,5 (2,5–3,3) | 1,1 GB |
| K2S1, K2S2, K2S3 | 2 | 3, 2, 1 | B0–B3 theo seed (lr LoRA của B0 từ K2LR); K2S2 thêm Qwen3.5-0.8B LoRA có ngữ cảnh | mỗi notebook 1,5–2,7 (2,1–3,7) | 1,4–1,5 GB |
| K1a2, RQ4 phần đầy đủ | 2 | 3 | Qwen3.5-2B LoRA và toàn phần, 1 seed mỗi loại, với lr của K1a | 2,1–2,8 (3,0–4,0) | 1,1 GB |
| K1b2 | 2 | 2 | ByT5-large đầy đủ nếu qua cổng ở K1b | 0,9–1,2 (1,2–1,6) | 1 GB |
| K3, dự phòng | 2, khi cần | 2 | chạy lại, seed thiếu, phần K4 chưa xong, Qwen3.5-4B LoRA | 1,9–2,5 (2,5–3,4) | 1,1 GB |

Quy tắc tăng ngân sách (mục 5.8) được áp trong K5: hai lần quét của cặp chính chạy cùng notebook, job quyết định chạy sau cả hai và ghi kết quả vào `selections.json` của K5; mọi lần chạy đầy đủ của K5 chờ job này. Các họ khác dùng ngân sách chung chỉ chạy bản đầy đủ khi quyết định đã biết: trên Kaggle ở vòng 2 (gói vòng 2 mang quyết định), trên L4 là mBART-50 đầy đủ và vn-spell-small, xếp sau dòng log `[kaggle] ngân sách chung` của K5. Không còn hai trường hợp lịch như bản trước.

S2S-B-K bị bỏ: S2S-B nay huấn luyện và suy luận trên RTX PRO 6000 (K5), cùng loại máy và dtype với ByT5-base có ngữ cảnh (K5) và ByT5-base + DSC (K6), nên S2S-B seed 1 là đối chứng cùng máy cho hai phép so thăm dò đó. GR-S2S chuyển từ L4 sang K6 vì cần FinGram khóa và phải xong trong vòng 2.

Tách notebook: một nhóm việc được tách thành nhiều notebook khi đủ bốn điều kiện: lần quét chạy xong và lr được chọn trước mọi lần chạy dùng lr đó; mọi lần chạy và suy luận chính thức của một hệ thống ở RTX PRO 6000 với cùng dtype; họ dùng ngân sách chung chỉ chạy bản đầy đủ khi quyết định ngân sách đã biết; các lần chạy ghép cặp seed (A1/A2, các nhánh B) giữ đúng seed và thứ tự dữ liệu dù ở notebook nào. Vì quyết định ngân sách chỉ có khi K5 xong, phần đầy đủ của nhánh B, RQ4 và ByT5-large tách sang vòng 2 (K2S1–3, K1a2, K1b2); nhánh B tách theo seed để mỗi notebook dưới 4 giờ. K4 và K5 giữ một notebook mỗi nhóm để quy tắc số cặp, quy tắc chuyển và quy tắc ngân sách được tính trong notebook. Nếu ô đầu của K4 đo được RTX PRO 6000 nhanh dưới 3 lần L4, K4 vẫn chạy theo thứ tự ưu tiên ở bảng trên; phần chưa xong ở điểm dừng cứng chạy trong K3 ở vòng 2, cùng loại máy, cùng seed và thứ tự dữ liệu.

Thời gian Kaggle: vòng 1 khoảng 7,2–9,4 giờ thực (K5 dài nhất), từ 14:00 xong trước nửa đêm 2026-12-14; vòng 2 khoảng 3–4 giờ thực (K1a2, K2S2 dài nhất ở 240 nghìn), từ 08:00 xong trước 12:00 2026-12-15, còn 3 giờ dự phòng tới 15:00. Tổng khoảng 26–35 giờ GPU (tối đa khoảng 42 giờ khi ngân sách tăng) chia cho 3 tài khoản. Chia tài khoản: vòng 1, tài khoản 1 chạy K5, tài khoản 2 chạy K4 và K1b, tài khoản 3 chạy K2LR và K1a; vòng 2, tài khoản 1 chạy K6 (gắn đầu ra K5 cùng tài khoản) và K2S3, tài khoản 2 chạy K2S2 và K1b2 (rồi K3 nếu cần), tài khoản 3 chạy K1a2 và K2S1. Nếu tài khoản chỉ được 1 phiên mỗi lúc, notebook dài chạy trước; vòng 2 tài khoản 3 khi đó có thể quá 15:00 khoảng nửa giờ ở 240 nghìn.

Kết luận về ngân sách: L4 cần khoảng 8,8–9,3 giờ (24–25 unit) trong khoảng 164 unit dùng được. Phần dư là dự phòng khi một notebook Kaggle hỏng hai lần: hệ thống nhỏ (một seed, ByT5) chuyển trọn sang L4 nếu kịp trước G7, còn lại áp thứ tự cắt ở mục 10. Đường găng là K5 (vòng 1), rồi FinGram và dữ liệu ngữ pháp khóa trước 07:00 2026-12-15, rồi vòng 2 và G7 (15:00–18:00).

Quy tắc seed (ghi vào giao thức): 3 seed cho S2S-B và LLM-0.8; 6 cặp seed cho A1 và A2 (tối thiểu 5, tối đa 8 theo quy tắc ở 5.5); 3 seed cho A0, A1-pm và các nhánh B; 1 seed cho mọi lần quét learning rate và mọi cấu hình khác. Chỉ các cấu hình có từ 3 seed được dùng cho kết luận xác nhận, trừ họ G (kết luận về checkpoint cụ thể).

### 9.3 Hệ thống, máy và dtype

| Hệ thống | Huấn luyện | Suy luận chính thức | dtype |
|---|---|---|---|
| mBART-50, vn-spell-small, RQ3b ByT5-small | Colab L4 | Colab L4 | bf16 autocast, trọng số chủ và trạng thái tối ưu fp32 |
| S2S-B, ByT5-base có ngữ cảnh | Kaggle K5 (quét lr, 3 seed S2S-B, seed 1 có ngữ cảnh) | K5; L1 của S2S-B ở K6 từ trọng số đã lưu | bf16 autocast, trọng số chủ và trạng thái tối ưu fp32 |
| LLM-0.8 | Kaggle K5 (quét lr và 3 seed) | K5; L1 ở K6 từ trọng số đã lưu | bf16 autocast, trọng số chủ và trạng thái AdamW fp32 |
| GR-S2S, ByT5-base + DSC | Kaggle K6 | K6 | bf16 autocast, trọng số chủ fp32 |
| A0, A1, A1-pm, A2, A1-mlp | Kaggle K4 | K4 | bf16 autocast, trọng số chủ và trạng thái Adafactor fp32 (trước 2026-12-14 dự kiến RTX 2060, fp32) |
| B0–B3, Qwen3.5-0.8B LoRA có ngữ cảnh | Kaggle K2LR (quét), K2S1–3 | K2S1–3 | mô hình nền bf16, adapter và module DSC fp32 |
| GR-LLM | Kaggle K6 | K6 | mô hình nền bf16, adapter fp32 |
| Qwen3.5-2B (LoRA, toàn phần), zero-shot-v2 | Kaggle K1a (quét), K1a2 | K1a (zero-shot-v2), K1a2 | bf16; toàn phần có trọng số chủ fp32 |
| ByT5-large, ByT5-base tham chiếu | Kaggle K1b (nửa ngân sách, cổng), K1b2 | K1b2 | bf16 autocast, trọng số chủ fp32 |
| Baseline ngữ pháp zero-shot | – | Colab L4 | bf16 |
| PB-Pham, PB-Pham+Dict, PB-Pham-OCR, LM-viAccent | CPU | CPU | – |
| Demo | – | RTX 2060 | ByT5 fp32 |

Mỗi hệ thống quét learning rate, huấn luyện và suy luận chính thức trọn trên một loại máy; khi một hệ thống trải qua hai notebook (K2LR và K2S1–3, K1a và K1a2, K1b và K1b2, K5 và K6), cả hai đều là RTX PRO 6000 với cùng dtype. Hai hệ thống của cặp chính nay cùng loại máy và dtype; H5, H6 so chất lượng đầu ra, và phép đo tốc độ suy luận trong K6 so hai hệ thống trên cùng máy. Phép so thăm dò về ngữ cảnh và về DSC trên ByT5-base dùng S2S-B seed 1 làm đối chứng cùng máy. Mọi nhánh A ở cùng một loại máy, cùng dtype, nên phép so cặp A1/A2 của D1 giữ nguyên hiệu lực.

## 10. Lộ trình

Nhánh `v2` đã được gộp vào `main` ngày 2026-12-14; từ đó mọi việc làm trực tiếp trên `main`. Mỗi giai đoạn kết thúc bằng một hoặc vài commit có kiểm thử chạy qua và đạt điều kiện xong, rồi đẩy lên remote. Commit chứa giao thức và các commit ghi hash dự đoán niêm phong được đẩy ngay. Ngày 1 là 2026-12-13. Hạn chót: mọi mã, mọi lần chạy, đánh giá niêm phong và repo sạch trên GitHub trước 2026-12-15 23:59 (+07). Báo cáo và slide do nhóm viết sau G7, từ bảng và số liệu mà G7 sinh ra.

Mã G0 đã có một phần trên nhánh (commit c143461: `metrics_v2`, `stats_v2`, `guardrails`, tùy chọn runner, `analyze`, `build_report`, Dockerfile), nhưng viết theo bản nháp cũ. Vì vậy commit tiếp theo trên nhánh là test CI kiểm tra file khóa, rồi đến các việc sửa lại:
- Tách `src/edits.py` (opcode mức từ trên tọa độ nguồn, gộp chỉnh sửa kề nhau) và dùng nó trong `guardrails`, `metrics_v2` và `review`.
- Chuyển bước cắt sinh thừa và các kiểm tra độ dài, lặp prompt, lặp n-gram từ `guardrails` sang `src/postprocess.py`, được gọi bởi cả đường "thô" và đường "+G"; bỏ cờ `trim_overgeneration` khỏi `GuardConfig`.
- Viết lại quy tắc số (mục 5.4 mục 2) theo thứ tự nhận diện mã trước, sửa dấu phân cách sai khuôn, số nguyên không nhóm; thêm bộ kiểm thử đơn vị cố định kết quả.
- Viết lại cổng chấp nhận (mục 5.4 mục 3): so trên chuỗi bỏ khoảng trắng, hai mức dòng và chỉnh sửa với ngưỡng riêng, miễn trừ thay thế chỉ-dấu và chỉ-ký-tự-dễ-nhầm.
- Danh sách thành phần guard chỉ được ghi vào giao thức sau khi các kiểm thử trên qua.

| Ngày | Giai đoạn | Nội dung | Phụ thuộc | Điều kiện xong |
|---|---|---|---|---|
| 2026-12-13–14 | G0 giao thức và mã nền | test CI kiểm tra file khóa; các việc sửa lại ở trên; đường ghi `results/v2` có chặn đường dẫn v1; `evaluate_v2` (nhãn nhiễu light/heavy/rand/scan, gold theo tập); `stats_v2.py` bổ sung (cụm theo doanh nghiệp cho H8, H9, Wilson với n/DEFF, nhị thức chính xác, D1 với n cặp); runner (`--run_name`, `--adapter`, hash checkpoint, `--save_scores`, `--official_test` kiểm tra hash giao thức, độ dài tối đa, dtype theo họ); hàng đợi job khởi động lại theo job (Colab, Kaggle) và tiếp tục được (2060); `analyze.py`; `build_report.py`; provenance (hash nội dung checkpoint, backend kernel thật); `requirements.txt` và đánh dấu bỏ qua trong CI; `.gitignore` cho checkpoint, safetensors, file đặc trưng, gói Kaggle; kiểm kê `results/v2` trong `prepare_submission`; job CI tính lại chỉ số từ dự đoán đã commit; kiểm tra hạn mức lưu trữ của Hugging Face; giao thức | – | CI xanh, gồm test file khóa, bộ kiểm thử số và cổng của 5.4, kiểm thử `postprocess` dùng chung; giao thức đã commit và đẩy lên remote |
| 2026-12-13–14 | (nhóm, tùy chọn) | gửi email xin VGEC qua VLSP | – | ghi ngày gửi hoặc ghi không gửi |
| 2026-12-13–14 | G1 dữ liệu | container và kiểm tra 3.200 ảnh; file phụ cho test và dev; bảng sở hữu (trước mọi lựa chọn bên dưới); tải và kiểm tra nguồn; chọn val (kiểm tra hạn ngạch) và test-B; chọn tài liệu scan và phần scan mặc định ứng dụng, cắt dòng, OCR đại diện; FinGram pool test và dev; bộ trích v2 và kiểm thử hồi quy; sinh nhiễu và OCR; bộ chèn lỗi và dòng đối chứng; chạy thử bộ lọc rò rỉ rồi lọc; QA; khóa hash | G0 | 3.200/3.200 ảnh khớp; độ giống lớn nhất từ train tới mọi tập đích có văn bản ở G1 dưới 85 và không còn khớp theo nội dung chứa (scan kiểm qua đích đại diện); báo cáo chạy thử theo quy tắc, ngôn ngữ và loại trang; ít nhất 25 nghìn dòng gốc mỗi ngôn ngữ hoặc đã áp thứ tự bổ sung (mục 4.1); bảng thành phần dữ liệu và tỷ lệ dòng không đổi theo ô; hash của mọi tập và δ của C1 đã commit |
| 2026-12-14 | G4a DSC chuẩn bị | module DSC, kiểm thử tương đương fp32, kiểm thử U và S tăng, nhánh A1-pm, danh sách job của K4 (micro-lô 64 cho mọi nhánh A) | G0 | kiểm thử qua trước khi dựng gói vòng 1 |
| 2026-12-14, trước 14:00 | K0 và gói vòng 1 | dựng gói vòng 1 ở commit ghim đã đẩy; nhóm tải gói lên, chạy K0a, K0b một lần và chia sẻ cho 3 tài khoản | G1, G4a; trainer, runner và notebook của mọi job vòng 1 và 2 đã qua kiểm thử trên CPU | gói và K0 đã chia sẻ |
| 2026-12-14, 14:00 đến đêm | Kaggle vòng 1 | K5, K4, K1b, K2LR, K1a song song; nhóm gửi dòng quyết định ngân sách của K5 ngay khi log in ra | gói vòng 1 | mọi notebook đã chạy xong hoặc dừng ở điểm dừng cứng; gói kết quả đã gửi về |
| 2026-12-14 chiều đến 2026-12-15 sáng | G2 trên L4 và CPU | hàng đợi L4: phép thử nhiễm dữ liệu, RQ3b, quét mBART-50, rồi mBART-50 đầy đủ và vn-spell-small khi có quyết định ngân sách của K5. PB-Pham, PB-Pham+Dict, PB-Pham-OCR, LM-viAccent trên CPU | G1 | không có đầu ra lặp prompt trên val |
| 2026-12-14 chiều đến 2026-12-15 07:00 | G5 ngữ pháp: FinGram và dữ liệu | sinh câu lỗi FinGram test và dev trong các lượt riêng với seed khác nhau, đề xuất lỗi tự nhiên, lọc ngược ngay sau khi sinh; hai mô hình kiểm định và phân xử, dev trước; khóa hash câu FinGram test và dev, nhãn dev, bộ đo L, dữ liệu ngữ pháp | G1 (pool, train đã khóa) | FinGram test và dev đã khóa hash trước khi dựng gói vòng 2; lưu quyết định kiểm định và kết quả kiểm tra mẫu |
| 2026-12-14 chiều đến 2026-12-15 14:00 | Nhãn scan | pipeline ghép bản số cho tập scan đánh giá và scan mặc định ứng dụng, hai mô hình đọc ảnh độc lập và lượt phân xử; khóa hash; nhóm kiểm tra ngẫu nhiên 10% nhãn mỗi tập | G1 | nhãn đã phân xử và khóa hash trước G7, lưu điểm ghép, số loại và kết quả kiểm tra mẫu |
| đêm 2026-12-14 đến 2026-12-15 07:30 | Nhận kết quả vòng 1 và gói vòng 2 | kiểm tra SHA-256 của gói niêm phong với nhật ký notebook, commit và đẩy hash trước khi mở; kiểm tra CER val của S2S-B thấp hơn OCR ở cả hai ô heavy (nếu không, dừng và gỡ lỗi); dựng gói vòng 2 với ngân sách của K5, `selections.json` của vòng 1, FinGram, bộ đo L và dữ liệu ngữ pháp | vòng 1; FinGram khóa | hash đã commit; gói vòng 2 đã tải lên và chia sẻ |
| 2026-12-15 | Thông báo của nhóm | trưởng nhóm đã quyết định bỏ quy tắc tự đặt "không fine-tune"; nhóm báo thầy và cung cấp hạn nộp | – | thông báo có ngày, ghi trong repo; không chặn việc nào |
| 2026-12-15, 08:00 đến 15:00 | Kaggle vòng 2 và lượt niêm phong 2 | K6 (L1 cho S2S-B và LLM-0.8 × 3 seed sau kiểm tra 100 dòng val, GR-LLM, GR-S2S, đo tốc độ, ByT5-base + DSC nếu đạt quy tắc chuyển), K2S1–3, K1a2, K1b2; K3 chỉ khi cần; L4: baseline ngữ pháp zero-shot trên FinGram dev, test và bộ đo L; `--save_scores` | gói vòng 2 | gói kết quả đã gửi về, hash đã commit, ghi nhật ký truy cập test |
| 2026-12-15, trước 15:00 | Khóa nhãn FinGram test | phân xử xong, nhóm kiểm tra mẫu, khóa hash | G5 | hash đã commit trước G7 |
| 2026-12-14–15 | G6 ứng dụng | OCR hai lượt và độ tin cậy, chế độ rà soát, export phía máy chủ, lớp gợi ý ngữ pháp, danh mục mô hình; kiểm thử GPU trên RTX 2060 làm ngay khi có mô hình | G0 | kiểm thử e2e qua, kể cả trên GPU |
| 2026-12-15, 15:00 đến 18:00 | G7 đánh giá | commit việc chọn trên val (CHÍNH, ngưỡng, τ, GRAM, seed cho ứng dụng); lọc ngược đích scan; mở gói niêm phong và chấm đúng một lần; phân tích | mọi gói niêm phong, FinGram và scan đã khóa | mọi bảng của giao thức được sinh từ script |
| 2026-12-15, 18:00 đến 23:00 | Dọn repo | bỏ file thừa; README cài đặt và chạy lại được ngay sau khi clone trên Windows và Linux có GPU NVIDIA; CI xanh trên cả hai; đẩy lên GitHub | G7 | `main` trên GitHub trước 23:59 |
| sau 2026-12-15 | Báo cáo, slide | nhóm viết từ bảng và số liệu của G7 | G7 | – |

Các bước chỉ tốn thời gian của tác tử (sinh và kiểm định FinGram, nhãn scan, QA) chạy song song với vòng 1 trong chiều và đêm 2026-12-14. Thứ tự bắt buộc giữ nguyên: lọc rò rỉ trước mọi lần khóa; FinGram khóa trước khi huấn luyện GR-*; test chấm đúng một lần ở G7, sau khi commit mọi lựa chọn trên val.

Thứ tự ưu tiên giữ lại: so sánh chính và guard; rồi DSC và RQ3b (hai phần gắn với bài thầy gợi ý và bài có thầy là đồng tác giả), ngang nhau; rồi nhánh ngữ pháp; rồi phần còn lại. Thứ tự cắt khi thiếu thời gian hoặc quota (cắt từ trên xuống):
1. Qwen3.5-4B và K3; A1-mlp.
2. Phép thử nhiễm dữ liệu tiền huấn luyện; phân tích báo cáo năm trước theo Do et al.
3. Ablation ngữ cảnh RQ4b (ByT5-base, Qwen3.5-0.8B LoRA).
4. vn-spell-small, rồi mBART-50.
5. B2′ (đã cắt ngày 2026-12-14 theo hạn chót mới; trainer chưa có nhánh này).
6. ByT5-large, rồi Qwen3.5-2B toàn phần; giữ Qwen3.5-2B LoRA và zero-shot-v2 (RQ4) lâu nhất trong nhóm này.
7. Tập scan: bỏ lượt đọc thứ hai, chỉ giữ một lượt kiểm tra trực quan bằng mô hình và mẫu kiểm tra ngẫu nhiên 10% của nhóm; ghi rõ giới hạn.
8. Nhánh ngữ pháp: bỏ GR-S2S (giữ GR-LLM); rồi thu hẹp họ G về G1 và G3 (Holm m = 2, α = 0,01).
9. RQ3b phía Transformer: bỏ cỡ 2 triệu âm tiết của ByT5-small, rồi cỡ 0,25 triệu; luôn giữ cỡ 0,5 và 1 triệu.
10. DSC: ByT5-base + DSC; rồi các nhánh B; rồi A0 và A1-pm còn 1 seed; rồi chế độ 10% dữ liệu; cuối cùng A1/A2 còn 5 cặp seed.

Không cắt: khóa dữ liệu và lọc rò rỉ, test-B (cần cho kiểm định xác nhận), S2S-B × 3 seed, LLM-0.8 × 3 seed, guard-v2, họ H và các tiêu chí chấp nhận, phần lõi của chế độ rà soát (độ tin cậy, kiểm tra export phía máy chủ), PB-Pham, PB-Pham+Dict, LM-viAccent và PB-Pham-OCR (chỉ cần CPU, khoảng một giờ công; PB-Pham-OCR là chỗ duy nhất phương pháp của Pham et al. chạm vào bài toán OCR thật), ByT5-small của RQ3b ở cỡ 0,5 và 1 triệu âm tiết.

Mốc cắt theo giờ: gói vòng 1 về sau 07:30 2026-12-15 thì vòng 2 chạy với phần đã về, notebook thiếu chạy lại ở vòng 2 nếu kịp trước 15:00; gói vòng 2 về sau 15:00 thì G7 chạy không có hệ thống đó và ghi là bị cắt theo thứ tự trên.

## 11. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Thông báo thay đổi phạm vi hoặc hạn nộp đến muộn | trưởng nhóm đã quyết định bỏ quy tắc tự đặt "không fine-tune"; nhóm báo thầy và cung cấp hạn nộp, không chặn việc nào; áp thứ tự cắt theo thời gian còn lại |
| Fine-tune làm mô hình sửa quá tay ở light | tỷ lệ dòng không đổi tự nhiên trong dữ liệu; guard-v2; tiêu chí C1–C3 |
| Dữ liệu train sau lọc ít hơn dự kiến, nhất là EN | chạy thử bộ lọc trước khi khóa; ngưỡng sàn 25 nghìn dòng và thứ tự bổ sung (mục 4.1); ngân sách tính theo ví dụ nên chi phí không đổi |
| Quy tắc sở hữu xung đột với nguồn đã chọn | lập bảng sở hữu trước khi chọn val, test-B và scan; định nghĩa "công ty mẹ" cố định (mục 4.1); DCM đã bị loại khỏi tập scan vì lý do này |
| Nhiễu tổng hợp khác scan thật | so phân phối loại lỗi và CER nguồn giữa tổng hợp và scan thật; báo cáo như giới hạn |
| Rò rỉ văn bản khuôn mẫu | lọc theo dòng và theo nội dung chứa trên văn bản nối liền; val cùng điều kiện với test; điểm trùng lặp có thang và phân tích độ nhạy |
| Thông lượng thấp hơn ước tính | RTX PRO 6000 được đo ở ô đầu mỗi notebook và hàng đợi tự bỏ job ưu tiên thấp; ngay cả ở cận trên (3 lần L4) và ngân sách 240 nghìn, K5 dưới 9,5 giờ và mọi notebook vòng 2 dưới 4 giờ; K4 chạy theo thứ tự ưu tiên, phần chưa xong chạy ở K3 vòng 2; thứ tự cắt ở mục 10 |
| Hạn chót 2026-12-15 23:59 | hai vòng Kaggle cố định giờ (mục 10); hàng đợi L4 chỉ còn job ngắn; quyết định ngân sách nằm trong K5 nên không có vòng thêm; mốc cắt theo giờ ở mục 10 |
| Notebook Kaggle bị dừng ở 12 giờ hoặc hết hạn mức tuần | điểm dừng cứng 10,5 giờ, ghi kết quả từng job; notebook dài nhất dưới 9,5 giờ ở cận trên; việc chia cho 3 tài khoản; K3 dự phòng; xác nhận hạn mức trước vòng 1 |
| Notebook offline thiếu mô hình, wheel hoặc dữ liệu | K0 có internet chuẩn bị đủ; ô đầu và job chạy thử của mỗi notebook kiểm tra trước job dài; gói kết quả có manifest SHA-256 |
| K6 không gắn được trọng số của K5 | K5 ghi `weights_manifest.json` (hash, dtype); K6 kiểm tra hash và dtype bf16 trước L1, và chạy lại 100 dòng val để so với lượt 1; nếu thiếu, K6 dừng các job L1 và báo, các job khác vẫn chạy |
| Nhóm chạy notebook trễ hoặc gửi thiếu kết quả | hai vòng với giờ cố định ở mục 12; mỗi notebook ghi một file trạng thái từng job để biết ngay job nào thiếu; gói vòng 2 tự mang lr và quyết định của vòng 1 nên không phải điền tham số |
| Windows tự khởi động lại để cập nhật | Windows Update đã tạm dừng đến 2026-12-21; hàng đợi Colab ghi trạng thái từng job ra đĩa, job bị ngắt được ghi `interrupted` và chạy lại từ đầu trên phiên mới; sau mỗi lần máy khởi động lại, kiểm tra `colab sessions` và dừng phiên còn sót trước khi gọi lại hàng đợi |
| Phiên làm việc của Claude tạm dừng khi hết hạn mức sử dụng | hàng đợi Colab chạy như tiến trình nền với trạng thái trên đĩa, không phụ thuộc phiên tác tử; vòng kiểm tra định kỳ đọc lại trạng thái khi phiên tiếp tục; việc chỉ cần tác tử (FinGram, nhãn, phân tích) xếp trước mốc |
| Nhãn bán tự động sai hoặc kiểm định chậm | chỉ chọn scan có bản số cùng báo cáo, cùng năm; cố định ngưỡng ghép, bỏ khớp yếu hoặc mơ hồ; hai mô hình kiểm tra độc lập, phân xử hoặc loại; nhóm kiểm tra ngẫu nhiên 10%; báo cáo đồng thuận, số loại và lỗi còn lại; scan có thể bỏ lượt đọc thứ hai theo mục 10, họ G chuyển thành thăm dò nếu thiếu quy trình kiểm định FinGram |
| VGEC hoặc dữ liệu GEC tiếng Anh không có kịp | dữ liệu tổng hợp trong miền; mốc ngoài chỉ để kiểm tra hợp lý |
| Kết quả DSC không có khác biệt có ý nghĩa | báo cáo đầy đủ kèm chẩn đoán; không đổi thiết kế sau khi xem test |
| Khác biệt số học giữa máy | suy luận chính thức của mỗi hệ thống trên một loại máy, một dtype; cặp chính, các phép so thăm dò trên ByT5-base và mọi nhánh A cùng một loại máy |
| Qwen3.5 không nạp được trên máy cục bộ | huấn luyện và suy luận chính thức trên Kaggle; demo dùng ByT5-base |

## 12. Việc cần thành viên nhóm làm

Nhóm thực hiện các việc dưới đây. Code, dữ liệu, nhãn, huấn luyện và đánh giá do pipeline thực hiện trong repository theo lộ trình; báo cáo và slide do nhóm viết sau G7.

| Thành viên | Việc | Giờ ước tính | Hạn |
|---|---|---|---|
| TV1 | Báo thầy về quyết định của trưởng nhóm bỏ quy tắc tự đặt "không fine-tune" (kế hoạch gốc trang 4, 8, 11, 14) và thay đổi phạm vi; cung cấp hạn nộp, ngày bảo vệ; không chặn việc nào | 0,5 | 2026-12-15 |
| TV4 | Chạy notebook Kaggle trên trình duyệt theo `docs/v2_kaggle.md`, tải gói kết quả về và gửi lại. Trước 14:00 2026-12-14: tải gói vòng 1 lên, chạy K0a, K0b và chia sẻ. Vòng 1 từ 14:00 2026-12-14: tài khoản 1 chạy K5; tài khoản 2 chạy K4 và K1b; tài khoản 3 chạy K2LR và K1a; gửi dòng quyết định ngân sách của K5 ngay khi log in ra; gửi gói kết quả khi từng notebook xong. Vòng 2 từ 08:00 2026-12-15: tải gói vòng 2 lên; tài khoản 1 chạy K6 (gắn đầu ra K5) và K2S3; tài khoản 2 chạy K2S2 và K1b2; tài khoản 3 chạy K1a2 và K2S1; K3 chỉ khi tác tử yêu cầu | 3 | 2026-12-14 và 2026-12-15; gói vòng 2 gửi về trước 15:00 |
| TV5 | Tùy chọn gửi email xin VGEC qua VLSP (vlsp.resources@gmail.com) | 0,5 | 2026-12-14 |
| Cả nhóm | Kiểm tra mẫu ngẫu nhiên có seed 10% nhãn của từng tập scan, FinGram test/dev và 100 dòng QA train/val (10 dòng) | 2 | QA, FinGram dev và bộ đo L tối 2026-12-14; scan và FinGram test trước 14:00 2026-12-15 |
| Cả nhóm | Viết báo cáo và slide từ bảng, hình và số liệu G7 sinh ra (`results/v2`); đọc lại trước bảo vệ | – | sau 2026-12-15 |
