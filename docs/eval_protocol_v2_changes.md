# Nhật ký sửa đổi giao thức đánh giá

Mỗi mục ghi ngày, lý do và các mục của `docs/eval_protocol_v2.md` bị ảnh hưởng (giao thức mục 14).

## Cấu hình cuối

Giao thức đã khóa hash nên giữ nguyên văn bản gốc; phần này ghi các giá trị cuối thay cho các ô còn trống. Kế hoạch nội bộ `docs/ke_hoach_v2.md` mà giao thức nhắc tới là tài liệu làm việc của nhóm, không phát hành cùng repo.

| Ô trong giao thức | Giá trị cuối (SHA-256, 16 ký tự đầu; đầy đủ trong `data/v2/dataset_v2.lock.json`) |
|---|---|
| Đích tập scan (mục 2) | `scan_eval_vi.jsonl` 30e33004a7d60337, `scan_eval_en.jsonl` 0b8403bf7ca0af4e |
| Đích scan mặc định ứng dụng (mục 2) | `scan_app_vi.jsonl` 829a7b1e892eadb3 |
| FinGram test, câu và nhãn (mục 2) | `fingram_test_vi.jsonl` c01ff3e09c4b406c, `fingram_test_en.jsonl` 9e389a5614658c78; M2 `fingram_test_vi.m2` 140bf9d91f2f985d, `fingram_test_en.m2` 5e98b27bd509d9cd |
| FinGram dev, câu và nhãn (mục 2) | `fingram_dev_vi.jsonl` e42b2ae938fe6032, `fingram_dev_en.jsonl` 7e39382c6b05a977; M2 `fingram_dev_vi.m2` 303a07d8b0c0e3b9, `fingram_dev_en.m2` 496fa0101cc2234f |
| Phần mở rộng danh sách thuật ngữ (mục 5) | Không mở rộng; chấm thuật ngữ chỉ dùng `data/terms.csv` 7fc71bd72349b74b |

Thứ tự đọc khi cần cấu hình cuối của một hệ thống: giao thức, rồi các mục dưới đây theo ngày, rồi `results/v2/selections_v2.json` (cấu hình chọn trên val và lệnh chấm test chính thức).

## 2026-12-14: đổi máy, cách áp quy tắc tăng ngân sách, ngày khóa

Trạng thái lúc sửa: giao thức chưa được niêm phong (chưa có `docs/eval_protocol_v2.sha256`); chưa có lần huấn luyện v2 nào và chưa có kết quả val của hệ thống nào. Các lần đo tốc độ trên Colab L4 ngày 2026-12-13–14 dùng dữ liệu tổng hợp chỉ mang phân phối độ dài của dòng val, không có nội dung val.

Lý do: số đo ngày 2026-12-13–14 cho thấy L4 tính 2,73 unit/giờ và tài khoản Colab chỉ được cấp một L4 mỗi lúc, nên mọi giờ L4 là giờ thực; nhánh A trên RTX 2060 cần 66–80 giờ. Nhóm có thêm RTX PRO 6000 96 GB trên Kaggle. Để xong sớm mà không đổi thiết kế, các thay đổi dưới đây chỉ đổi máy, dtype, cách xếp lịch và ngày.

Thay đổi:
1. Nhánh A (A0, A1, A1-pm, A2, A1-mlp, lần chạy 10% dữ liệu, quét learning rate, suy luận niêm phong): từ RTX 2060 fp32 sang một notebook K4 trên Kaggle RTX PRO 6000, bf16 autocast với trọng số chủ và trạng thái Adafactor fp32, micro-lô 64 không tích lũy gradient cho mọi nhánh (lô hiệu dụng 64 như cũ). Seed, ghép cặp thứ tự dữ liệu và khởi tạo, 120 nghìn ví dụ, lưới learning rate, Adafactor, quy tắc số cặp seed và quy tắc chuyển sang ByT5-base + DSC giữ nguyên. Mọi nhánh A vẫn ở cùng một loại máy và dtype, nên D1 không đổi. Mục bị ảnh hưởng: 4.
2. LLM-0.8 (quét learning rate, 3 seed, suy luận chính thức): từ Colab L4 sang Kaggle RTX PRO 6000 (K5); L1 của LLM-0.8 đo ở notebook K6 từ checkpoint đã lưu của K5. S2S-B ở lại L4. Cả hai bf16 với trọng số chủ fp32; mỗi hệ thống trọn trên một loại máy. H5, H6 so chất lượng đầu ra; thời gian chỉ so trong cùng máy. Mục: 4, 12.
3. GR-LLM, ByT5-base có ngữ cảnh và ByT5-base + DSC: từ Colab L4 sang Kaggle RTX PRO 6000. Thêm S2S-B-K (ByT5-base, cùng công thức với S2S-B, seed 1, trên Kaggle) làm đối chứng cùng máy cho hai phép so thăm dò về ngữ cảnh và DSC trên ByT5-base. Kết luận họ G là về checkpoint cụ thể nên không phụ thuộc máy. Mục: 4, 12, 13.
4. Quy tắc tăng ngân sách: điều kiện không đổi. Ghi rõ cách áp khi hai lần quét ở hai máy: lần quét ByT5-base trên L4 được commit trước khi chạy notebook Kaggle, K5 áp quy tắc với cả hai đường cong, và không họ nào dùng ngân sách chung chạy bản đầy đủ trước khi quyết định được biết. Mục: 4.
5. Kaggle chạy offline: dấu thời gian bên ngoài của gói niêm phong là thời điểm Kaggle lưu phiên bản notebook; SHA-256 được đối chiếu với nhật ký notebook, commit và đẩy trước khi mở gói. Mục: 12.
6. Ngày cố định thay cho số thứ tự ngày (ngày 1 là 2026-12-13): câu FinGram test và dev, nhãn dev, bộ đo L1 và đích scan khóa 2026-12-16; nhãn FinGram test khóa 2026-12-17; lượt niêm phong 2 ngày 2026-12-17. Câu FinGram được lọc ngược ngay sau khi sinh. Thứ tự giữ nguyên: lọc rò rỉ trước mọi lần khóa, FinGram khóa trước khi huấn luyện GR-*, test chấm đúng một lần ở G7 sau khi commit mọi lựa chọn trên val. Mục: 2, 12.
7. Lượt niêm phong 2 chạy từ checkpoint đã lưu, có khi trên một notebook khác notebook huấn luyện (LLM-0.8 ở K6). Checkpoint được lưu đúng dtype đã dùng ở lượt 1, và trước L1 job chạy lại 100 dòng val của lượt 1 trên cùng loại máy, báo cáo tỷ lệ đầu ra giống hệt. Mục: 12.
8. Ghi rõ các hệ thống chạy trên Colab L4 ở mục 4 (thêm mBART-50, vn-spell-small, ByT5-small của RQ3b); chỉ là làm rõ, không đổi máy của hệ thống nào. Mục: 4.

Ảnh hưởng đến kết quả: không có, vì sửa trước mọi lần chạy của các hệ thống liên quan. Lý do chi tiết và chi phí ở `docs/ke_hoach_v2.md` mục 5.5, 9 và 10.

## 2026-12-14 (lần 2): hạn chót 2026-12-15, chuyển hàng đợi L4 sang Kaggle

Trạng thái lúc sửa: giao thức chưa được niêm phong; chưa có lần huấn luyện v2 nào và chưa có kết quả val của hệ thống nào.

Lý do: hạn chót mới là 2026-12-15 23:59 (+07) cho mọi mã, mọi lần chạy, đánh giá niêm phong và repo trên GitHub. Hàng đợi Colab một L4 (khoảng 21 giờ nối tiếp) không xong kịp. Các job L4 dài hơn khoảng 1 giờ chuyển sang Kaggle RTX PRO 6000; trên L4 chỉ còn job ngắn không chặn việc khác. Các thay đổi chỉ đổi máy, cách xếp lịch và ngày, không đổi thiết kế.

Thay đổi:
1. S2S-B (quét learning rate, 3 seed, suy luận niêm phong lượt 1) từ Colab L4 sang notebook K5 trên Kaggle RTX PRO 6000, bf16 autocast với trọng số chủ và trạng thái tối ưu fp32 như cũ; L1 của lượt niêm phong 2 chạy ở K6 từ trọng số bf16 mà K5 lưu, như LLM-0.8. Hai hệ thống của cặp chính nay cùng loại máy và dtype. Mục: 4, 12.
2. S2S-B-K bị bỏ: nó chỉ là đối chứng cùng máy cho ByT5-base có ngữ cảnh (K5) và ByT5-base + DSC (K6); S2S-B seed 1 nay ở cùng máy và dtype nên thay vai trò đó trong mọi phép so ở mục 13. Mục: 4, 13.
3. GR-S2S từ Colab L4 sang K6 trên Kaggle RTX PRO 6000; công thức, seed, learning rate (của S2S-B) và tỷ lệ ví dụ không đổi; suy luận trên val, FinGram dev, test, FinGram test và bộ đo L chạy ngay sau huấn luyện, sau khi FinGram khóa. Mục: 4, 12.
4. Quy tắc tăng ngân sách: điều kiện không đổi. Hai lần quét (ByT5-base và Qwen3.5-0.8B toàn phần) cùng chạy đầu K5 trên cùng máy; K5 áp quy tắc ngay sau hai lần quét, trước mọi lần chạy đầy đủ trong notebook. Các họ khác dùng ngân sách chung chạy bản đầy đủ sau khi quyết định được biết (vòng 2 Kaggle; mBART-50 đầy đủ và vn-spell-small trên L4). Mục: 4.
5. Ngày: câu FinGram test và dev, nhãn dev, bộ đo L1 và dữ liệu ngữ pháp khóa trước 07:00 2026-12-15 (trước khi dựng gói vòng 2 và huấn luyện GR-*); nhãn FinGram test và đích scan khóa trước G7; lượt niêm phong 2 ngày 2026-12-15 (08:00–15:00); G7 2026-12-15 từ 15:00. Các ngày 2026-12-16 và 2026-12-17 ghi ở mục 2 và 12 được thay bằng các ngày này. Thứ tự giữ nguyên: lọc rò rỉ trước mọi lần khóa, FinGram khóa trước khi huấn luyện GR-*, test chấm đúng một lần ở G7 sau khi commit mọi lựa chọn trên val. Mục: 2, 12.
6. Ghi rõ các hệ thống chạy trên Colab L4 ở mục 4: mBART-50, vn-spell-small, ByT5-small của RQ3b và baseline ngữ pháp zero-shot. Mục: 4.

Ảnh hưởng đến kết quả: không có, vì sửa trước mọi lần chạy của các hệ thống liên quan. Lịch và chi phí ở `docs/ke_hoach_v2.md` mục 9 và 10; hướng dẫn chạy ở `docs/v2_kaggle.md`.

## 2026-12-14 (lần 3): chữ ghép trong đích train, lọc rò rỉ dữ liệu ngữ pháp

Trạng thái lúc sửa: sau lần khóa G1 đầu, trước mọi lần huấn luyện v2; chưa hệ thống nào đọc dữ liệu train v2. Kiểm tra độc lập G1 (`data/v2/qa_verify.json`) tìm ra hai lỗi dữ liệu dưới đây; lock `data/v2/dataset_v2.lock.json` được ghi lại với khóa `amendments` mô tả cả hai.

Thay đổi:
1. Chữ ghép Latin U+FB00–FB06 (ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ) của lớp văn bản PDF có trong đích của 565 dòng gốc train EN, 11 dòng VI và 1 dòng val-train VI (1.509 ví dụ chế độ OCR EN), trong khi không đích test, val hay scan nào có. Các ký tự này được đổi thành ff, fi, fl, ffi, ffl, st, st ở mọi đích chế độ OCR và nguồn dòng đối chứng (`ocr_mix compose`, trước khi chọn luật đối chứng), văn bản RQ3b (17 dòng; id giữ chuỗi gốc) và câu báo cáo của dữ liệu ngữ pháp. Chuỗi OCR của Tesseract, tệp cặp và dòng gốc đã lọc không đổi; không chạy lại Tesseract. Số ví dụ không đổi; 16 dòng đối chứng EN được chọn khác vì luật đối chứng nay áp trên chữ thường. Hash mới (16 ký tự): `train_ocr_mix_vi.jsonl` e0d9fd55eb325527, `train_ocr_mix_en.jsonl` cea630cc9270ceb0, `valtrain_ocr_mix_vi.jsonl` 131668a0bcc34097; `valtrain_ocr_mix_en.jsonl` và `pairs_manifest.json` giữ nguyên. Các hash này thay cho hash cùng tệp ở bảng mục 2. Mục: 2.
2. Dữ liệu ngữ pháp trước đây chỉ lọc bằng 8-gram chung và `fuzz.ratio ≥ 90`. Nay nguồn và đích của mọi cặp, cả câu tổng hợp từ báo cáo lẫn W&I, FCE và bmd1905, qua đúng các quy tắc mục 2 do `src/decontam.py` áp cho đơn vị chế độ OCR (theo dòng, nội dung chứa, đích đại diện của scan); câu báo cáo được xét thêm nội dung chứa trên văn bản nối liền của cả đoạn. Tập đích gồm tập đích của mục 2 cộng nhãn FinGram, đích scan và scan mặc định ứng dụng, văn bản dòng lân cận của các tập theo dòng; hai luật cũ được giữ. Cỡ giữ nguyên (GR-S2S 69.986, GR-LLM 60.000; bmd1905 bù theo thứ tự có seed); val ngữ pháp 1.998 cặp. Mục: 2.

Ảnh hưởng đến kết quả: không có, vì sửa trước mọi lần huấn luyện v2. Ghi chú: câu FinGram test EN `fg_test_en_40b5216f42144424` (và câu pool tương ứng, cùng câu pool `fg_test_en_bfbc8ab63a8a74cb`) còn chữ ghép ﬁ ở nguồn và tham chiếu; tệp đánh giá không bị sửa ở đây.

## 2026-12-14 (lần 3): làm rõ cách tính theo rà soát mã đánh giá

Trạng thái lúc sửa: giao thức chưa được niêm phong; chưa có kết quả val hay test v2 của hệ thống nào. Các mục dưới đây chỉ đưa mã về đúng định nghĩa đã ghi hoặc ghi rõ cách áp; không đổi định nghĩa. Chỉ số v1 (`src/metrics.py`) không đổi.

1. Chỉnh sửa OCR (mục 5): P/R/F0.5 theo chỉnh sửa dùng `edits.word_edits` (mức từ, gộp chỉnh sửa kề nhau) như đã ghi; nhãn loại lỗi của mỗi chỉnh sửa là hợp các nhãn của chỉnh sửa ký tự nằm trong nó.
2. Token số (mục 5, 11.2(a)): chỉ số và guard-v2 dùng chung một bộ tách token (`guardrails.number_tokens`): mã như 'B09-DN', 'COVID-19', '48/2019/TT-BTC' không là token số; '1'000' là một token; dấu trừ tách rời ('- 100') thuộc token khi đứng đầu đoạn và không theo sau chữ số (khoảng '2023 - 2024' không thành số âm).
3. Lớp thay đổi (mục 5, kế hoạch 5.6): FORMAT chỉ khi giá trị bằng nhau và chỉ thêm hoặc bớt dấu nhóm cùng ký tự; đổi giữa '.' và ',' (kể cả '1.250,00' → '1,250.00') là SEP_CHANGE, không suy ra tương đương giá trị.
4. ValueChangeIntroduced (mục 5): đếm mọi token đích OK hoặc FORMAT ở nguồn mà đầu ra mang lớp đổi giá trị (kể cả DIGIT_SUB, SEP_CHANGE), cộng mọi token SPURIOUS của đầu ra không gióng được với token số nào trong nguồn; đếm gộp, không bù trừ với SPURIOUS sẵn có ở nguồn. Khóa tóm tắt đổi tên thành `num_value_change_introduced`.
5. G1, G2 (mục 10): `stats_v2.paired_randomization_test` mặc định một phía (hệ thống tốt hơn baseline) và 10⁵ lần lấy mẫu như đã ghi.
6. Guard-v2 (mục 11.2(a)): số La Mã đứng riêng (chữ hoa, hoặc chữ thường trong ngoặc như '(ii)') giữ nguyên; dấu trừ tách rời được bảo vệ như dấu trừ liền.
7. M2 tiếng Việt cho FinGram: nhiều chỉnh sửa chèn liền nhau ở đầu câu có khoảng nguồn (0, 0).
8. Truy cập test (mục 12): tập được coi là test theo danh tính file gold (đường dẫn hoặc SHA-256 trong khóa), không theo cờ `--split`; `gec_eval.py` chấm FinGram test chỉ với `--official_test`, kiểm tra hash giao thức và ghi `results/v2/test_access.log` như `evaluate_v2.py`, kể cả khi gold được chỉ định thủ công.
9. FinGram (mục 2): kiểm tra số liệu so dãy số có dấu theo đúng thứ tự (dấu trừ liền, dấu trừ tách rời hoặc cặp ngoặc đơn); mọi đáp án cuối, kể cả đáp án phân xử, được kiểm tra lại khi ghép tập. Trên các tập đã sinh: 0 mục không đạt.
10. Lọc ngược (mục 2): `src/reverse_decontam.py` so nguồn và mọi đáp án cuối của FinGram test, dev và đích scan, scan mặc định ứng dụng với đơn vị train và val-train (dòng được chọn của base_decontam và ngữ cảnh giữ lại, file chế độ OCR, dữ liệu ngữ pháp train) bằng đúng các luật của `decontam.py`. `fingram_build assemble` và `scan_set labels` bắt buộc `--reverse_report` và ghi số mục bị bỏ vào meta. Kết quả ngày 2026-12-14 (`data/v2/reverse_decontam.json`): 0 mục khớp trên FinGram test 442 ứng viên được chấp nhận (889 chuỗi), FinGram dev 174 (348), scan 299 và scan mặc định ứng dụng 80; không mục nào bị bỏ nên không ghép lại tập. Dòng bị cổng loại (gate khác rỗng) không được huấn luyện nên không là đơn vị so sánh.
11. Mục ngắn (mục 2): đích 1–4 từ không có luật chứa nội dung (window8 áp từ 8 từ, contained_short từ 5–7 từ); các luật theo dòng (exact, digits, ratio, token_set, partial) vẫn áp. Lý do: chuỗi 1–4 từ là tiêu đề và cụm chuẩn lặp trong mọi báo cáo; luật chứa trên chúng sẽ loại phần lớn văn bản train mà không chỉ ra rò rỉ. Số đích ngắn (VI/EN, trên tổng): test v1 2/2000, 6/1000; dev v1 0/100, 2/100; val 0/800, 2/400; test-B 2/1600, 2/500; FinGram pool test 3/500, 4/500; FinGram pool dev 1/150, 0/150; scan 1/180, 7/120; scan mặc định ứng dụng 7/80; chuỗi OCR đại diện của scan 21/373, 10/203 và của scan mặc định ứng dụng 13/179. Tổng 83/8935 (0,93%); 67 trên 5528 nhóm đích.
12. Hết thời gian OCR: 0 dòng bị mất ở đầu ra G1 đã khóa. Trích xuất và base_decontam không có cổng hết thời gian; tạo cặp không bắt lỗi nên hết thời gian làm dừng cả lần chạy (185.942 cặp khớp manifest: 159.440 train, 26.502 val-train). File phụ val và test-B: lần chạy đầu dừng ở 200/600 do Tesseract quá 30 giây, không ghi gì, được chạy lại với `--ocr_timeout 600`; meta ghi 1200/1200 và 2100/2100 dòng khớp.

Ảnh hưởng đến kết quả: không có, vì chưa có kết quả v2 nào.

## 2026-12-14 (lần 4): chữ ghép trong FinGram EN và kết quả kiểm tra lọc độc lập

Trạng thái lúc sửa: giao thức chưa được niêm phong; FinGram chưa khóa; chưa có kết quả v2 nào.

1. Câu FinGram test EN `fg_test_en_40b5216f42144424` (nguồn, tham chiếu, dòng `S` của `.m2`) và hai câu pool `fg_test_en_40b5216f42144424`, `fg_test_en_bfbc8ab63a8a74cb` đổi chữ ghép U+FB01 thành 'fi', cùng ánh xạ với dữ liệu train (lần 2, mục 1). Chỉ số token và chỉnh sửa M2 không đổi. Hash mới (12 ký tự): `fingram_test_en.jsonl` 9e389a561465, `fingram_test_en.m2` 5e98b27bd509, `fingram_pool_test_en.jsonl` 5af3a88c2714 (kèm SHA-256 theo câu của hai câu pool); meta và khóa được cập nhật theo. Mục: 2.
2. Kiểm tra lọc độc lập (`qa_v2`, cách tính khác `decontam.py`) còn 12 cặp khớp ở chế độ OCR và RQ3b, đều đã xem tay: scan đại diện VI (đích "thuyết minh báo cáo tài chính hợp nhất tiếp theo" và hai biến thể OCR, khớp với dòng train chỉ qua cụm chuẩn "báo cáo tài chính hợp nhất"), scan đại diện EN (đích "... during the year were as follows", khớp qua cụm chuẩn "during the year were as follows") và test-B EN (đích "of the law on credit institutions", 6 từ, khớp một phần với dòng đối chứng). Cả ba là cụm tiêu đề lặp trong mọi báo cáo, không chứa nội dung riêng của tài liệu test, nên không bỏ dòng train nào; `qa_verify.json` giữ trạng thái không đạt cho ba tập này để kết quả máy và quyết định tay cùng được ghi lại. Mục: 2.

Ảnh hưởng đến kết quả: không có, vì chưa có kết quả v2 nào.

## 2026-12-14: đăng ký giao thức

Giao thức được đăng ký (`docs/eval_protocol_v2.sha256`) trước khi dựng gói Kaggle vòng 1, trước mọi lần huấn luyện v2. Các ô `<điền trước …>` của FinGram và bộ đo L1–L5 ở mục 2 được điền theo đúng mốc đã ghi; mỗi lần điền là một sửa đổi có ghi ngày ở file này và đăng ký lại hash, không đổi định nghĩa nào.

## 2026-12-14 (lần 5): hàng đợi Colab L4

Trạng thái lúc sửa: chưa có kết quả val nào của RQ3b hay mBART-50.

1. RQ3b ByT5-small: lần quét lr tốt nhất ở cỡ 0,25 triệu âm tiết là điểm dữ liệu 0,25 triệu của đường học; chỉ chạy thêm 0,5 và 1 triệu. Cỡ 2 triệu không có trong kho văn bản (kế hoạch mục 5.7). Ở 3 epoch, số ví dụ thực tế khoảng 64, 129 và 257 nghìn. Chọn lr theo CER val trung bình nhỏ nhất, hòa thì lấy lr nhỏ hơn. Mục: 6.
2. Micro-lô đo trên L4: mBART-50 32, vn-spell-small 64, ByT5-small 32 (64 hết bộ nhớ); lô hiệu dụng giữ như kế hoạch nhờ tích lũy gradient. Mục: 9.
3. Phép thử nhiễm dữ liệu tiền huấn luyện chưa chạy vì máy chưa có báo cáo VI năm 2025 công bố sau 2026-03-02; nếu không lấy được trước lượt niêm phong 2, báo cáo ghi là không thực hiện.
4. Trọng số RQ3b chỉ lưu hash, không đẩy lên kho mô hình. Mục: 12.

## 2026-12-14 (lần 6): mã phân tích G7

Trạng thái lúc sửa: chưa có kết quả val hay test v2 nào. `src/analyze_v2.py` được đưa về đúng mục 7 và 9 sau rà soát: C2, C3, C5, C6 lấy cận Wilson trên lỗi trung bình theo 3 seed; C5 gộp cả bốn ô, cụm là tài liệu; C6 dùng các ô thực có của L1 (không nhiễu), cụm là doanh nghiệp. `src/evaluate_v2.py` ghi thêm số dòng có đầu ra khác nguồn theo tài liệu (`lines_changed`), không đổi trường hay chỉ số nào khác. Mục: 7, 9.

## 2026-12-14 (lần 7): cắt các thí nghiệm mô hình lớn hơn

Trạng thái lúc sửa: chưa có kết quả val hay test v2 nào; gói vòng 1 đang chờ máy trên Kaggle.

1. Bỏ Qwen3.5-2B (LoRA và toàn phần, cả zero-shot-v2 trên mô hình này; notebook K1a và K1a2) và Qwen3.5-4B (K3). Các so sánh này chỉ trả lời câu hỏi phụ "mô hình lớn hơn có tốt hơn không" (RQ4, RQ4b), là thăm dò theo mục 9, không thuộc họ giả thuyết chính; báo cáo ghi là không thực hiện. Mục: 4, 9.
2. Bỏ Qwen3.5-0.8B LoRA có ngữ cảnh ở K2S2. ByT5-base có ngữ cảnh nằm trong gói K5 đã đóng nên vẫn có thể chạy nếu còn thời gian, nhưng chỉ báo cáo như thăm dò. Mục: 4, 9.
3. Lý do: hạn chót 2026-12-15 và hàng đợi máy Kaggle dài; các mục này đứng đầu thứ tự cắt của kế hoạch. Quyết định được đưa ra trước khi có bất kỳ kết quả nào, nên không phụ thuộc vào số liệu.

Ảnh hưởng đến kết quả: không có với họ giả thuyết chính; RQ4 và RQ4b không có số liệu.

## 2026-12-14 (lần 8): bỏ Kaggle, chạy bản rút gọn trên Colab L4

Trạng thái lúc sửa: chưa có kết quả val hay test v2 nào của S2S-B, LLM-0.8, nhánh A, nhánh B hay GR; gói vòng 1 chưa được cấp máy trên Kaggle và đã hủy.

1. Mọi lần huấn luyện còn lại chạy trên một Colab L4 (bf16), nối tiếp. Lý do: hàng đợi máy Kaggle không được cấp sau nhiều giờ; hạn chót 2026-12-15.
2. Bản rút gọn: không quét learning rate; dùng lr giữa lưới của kế hoạch (ByT5-base 2e-4, Qwen3.5-0.8B toàn phần 2e-5, nhánh A theo mặc định của A0); 60 nghìn ví dụ mỗi lần chạy thay cho 160 nghìn; bỏ quy tắc tăng ngân sách. Giữ S2S-B và LLM-0.8 × 3 seed, A0, A1, A1-pm, A2 × 3 seed, GR-S2S seed 1. Mục: 4, 6, 9.
3. Bỏ nhánh B (DSC trên Qwen3.5-0.8B), GR-LLM, ByT5-large, các lần chạy 10% dữ liệu, kiểm thử tăng U/S và A1-mlp; RQ4, RQ4b, các giả thuyết của nhánh B và GR-LLM ghi là không thực hiện; GRAM là GR-S2S. Mục: 4, 9.
4. Mốc so sánh không fine-tune trên test v1 dùng lại dự đoán v1 đã khóa (CoEdIT, vietnamese-correction-v2, vn-spell-correction-small, Qwen3.5-2B zero-shot), không chạy lại. Mục: 4.
5. So sánh tốc độ và thời gian huấn luyện chỉ giữa các hệ thống cùng chạy trên L4.

Ảnh hưởng đến kết quả: số liệu tuyệt đối có thể kém hơn bản đầy đủ do ít dữ liệu huấn luyện và không quét lr; các so sánh giữa hệ thống vẫn cùng điều kiện (cùng máy, cùng ngân sách, cùng dữ liệu).

Bổ sung cùng ngày, trước mọi kết quả: K5 được cấp máy trên Kaggle lúc khoảng 19:00, sau khi đã quyết định lần 8. Quy tắc chọn nguồn, chỉ phụ thuộc việc notebook có hoàn tất hay không, không phụ thuộc số liệu: nếu K5 trả về đủ S2S-B và LLM-0.8 × 3 seed cùng lượt niêm phong 1 trước khi chạy G7, hai hệ thống này lấy từ K5 theo giao thức gốc (quét lr, ngân sách chung, RTX PRO 6000) và các lần chạy L4 tương ứng chỉ báo cáo như bản lặp lại trên L4; tương tự K4 cho A0, A1, A1-pm, A2. Nếu không, dùng bản L4 của lần 8. Kết quả của K1a, K1b, K2LR nếu có không được dùng.

## 2026-12-14 (lần 9): bộ đo L1 và dữ liệu tải lên Colab

Trạng thái lúc sửa: chưa có kết quả test nào; trên L4 mới xong A0, A1 seed 1.

1. Bộ đo L1 được dựng bằng `src/l1_build.py` từ FinGram test (nguồn gốc llm, llm_fill, natural; bỏ câu chèn lỗi bằng luật và câu đúng), đích bằng nguồn, nhiễu `gram`: 70 dòng VI và 70 dòng EN, 8 doanh nghiệp mỗi ngôn ngữ. Ô của L1 ở mục 2 được điền và giao thức được đăng ký lại. S2S-B và LLM-0.8 trên L4 suy luận niêm phong trên L1 cùng lượt với các tập test khác, nên C6 đo được dù vòng 2 Kaggle không chạy. Mục: 2, 7, 9.
2. Các job L4 A0, A1, A1-pm seed 1 tải bản đầy đủ của file test (có đích) lên máy ảo; bước suy luận vẫn chỉ đọc bản đã bỏ đích do `lite-data` ghi, nên đầu ra không phụ thuộc đích. Từ A2 seed 1 trở đi, mọi file test được bỏ đích trước khi tải lên.

## 2026-12-14 (lần 10): máy dự phòng G4 khi hết L4

Từ 21:49 Colab liên tục từ chối cấp L4. Hàng đợi thử L4 trước, nếu không cấp được thì dùng G4 (RTX PRO 6000, sm_120). Công thức không đổi: bf16, cùng lr, micro-batch, số ví dụ và seed. Mỗi job ghi tên GPU trong bản ghi; tốc độ chỉ so sánh giữa các job cùng loại máy. Sửa đổi được ghi trước khi có kết quả của các job còn lại.

Bổ sung lần 10, 22:40: K4 trả đủ các nhánh A (A0, A1-pm 3 seed; A1, A2 6 seed; A1-mlp, A1-p10, A2-p10), đúng điều kiện của quy tắc nguồn ở lần 8. Các nhánh A dùng kết quả K4. Trên L4 chỉ giữ seed 1 của A0, A1, A1-pm, A2 làm bản lặp lại; các job seed 2 và 3 trên L4 được bỏ.

## 2026-12-14 (lần 11): L1 bỏ câu chỉ có lỗi chính tả; cấu hình baseline ngữ pháp

Rà soát chéo cho thấy L1 bản lần 9 còn 11 câu VI và 1 câu EN chỉ có lỗi chính tả (ví dụ "nần" thành "lần"). Hệ thống sửa lỗi OCR được phép sửa các lỗi này, nên chúng làm sai lệch C6. L1 dựng lại bỏ các câu đó: VI 59 dòng (8 doanh nghiệp), EN 69 dòng (5 doanh nghiệp; bản lần 9 ghi nhầm 8). Chưa hệ thống nào chạy suy luận trên L1 khi sửa.

Baseline ngữ pháp zero-shot (CoEdIT-large, bmd1905, Qwen3.5-2B) chạy trên RTX 2060: bmd1905 và Qwen ở fp16, CoEdIT ở fp32 (T5 tràn số ở fp16), batch 1, greedy. Không có số đo tốc độ nào của các baseline này được so với L4.

Các gói mã gửi lên Colab (git archive của HEAD) có chứa các file test đã theo dõi trong repo. Mã huấn luyện không mở các file này; từ lần 9 bản bỏ nhãn được ghi đè lên đúng các đường dẫn đó trước bước suy luận niêm phong. Bốn job L4 còn lại giữ nguyên cách đóng gói để không đổi môi trường giữa chừng.

Bổ sung lần 11, 23:20: K5 trả đủ 3 seed S2S-B và LLM-0.8 cùng lượt niêm phong 1, không có job bắt buộc nào lỗi (ngân sách chung 240000 ví dụ; lr ByT5-base 4e-4, LLM-0.8 5e-5). Theo quy tắc nguồn ở lần 8, S2S-B và LLM-0.8 dùng kết quả K5; sáu job rút gọn tương ứng trên L4 được bỏ trước khi chạy. Bộ L1 của S2S-B và LLM-0.8 được suy luận cục bộ từ trọng số K5 nếu có trong đầu ra.

## 2026-12-14 (lần 12): kiểm tra ngẫu nhiên 10% nhãn bằng ba mô hình và người xem lại

Mẫu kiểm tra ngẫu nhiên có seed trong data/v2/spotcheck (FinGram dev 16, FinGram test 39, scan đánh giá 30, scan ứng dụng 8, QA train/val 10 dòng) không do nhóm kiểm tra tay từng dòng. Ba mô hình kiểm tra độc lập toàn bộ mẫu: Claude Opus 5.5, gpt-6.1-sol (Codex CLI, effort high) và gemini-4-hydrogen-high (agy CLI). Không mô hình nào thấy kết quả của mô hình khác. Mỗi dòng nhận một trong ba kết luận: đúng, sai (kèm nhãn sửa) hoặc không chắc. Kết luận cuối theo đa số 2/3. Nhóm xem lại các dòng không đủ đa số do có kết luận không chắc, và các dòng có mô hình kết luận sai với nhãn sửa khác nhau. Báo cáo số dòng kiểm, số nhãn sai và tỷ lệ với khoảng Clopper–Pearson hai phía 95% như mục 1 của giao thức; nhãn trong tập đã khóa không bị sửa. Thay đổi này được ghi trước lượt chấm test chính thức.

Bổ sung lần 11, trước khi chạy L1: lượt niêm phong L1 của sáu bản S2S-B và LLM-0.8 chạy trên RTX 2060 từ trọng số K5 (hash khớp manifest K5), dtype fp32 vì GPU này không hỗ trợ bf16; lô và độ dài sinh giữ như lượt niêm phong Kaggle. Đầu ra nằm ở `results/v2/local` và được gom như một nguồn riêng ("local"), chỉ cho các bản chạy `-l1`.

## 2026-12-15 (lần 13): engine OCR tiếng Anh của ứng dụng

Trạng thái lúc sửa: chưa chạy đánh giá chính thức. Phép đo engine của ứng dụng (results/v2/ocr_engines/scan_app) chỉ có 80 dòng tiếng Việt; tiếng Anh giữ Tesseract theo mặc định, chưa đo. Không có tập nhãn tiếng Anh riêng cho ứng dụng, nên engine tiếng Anh được chọn bằng một lần so sánh Tesseract 5.3.4 với RapidOCR trên `scan_eval_en`, chạy cùng đợt đánh giá chính thức, chỉ dùng ảnh và nhãn, không dùng dự đoán của hệ thống nào. Quy tắc chọn ghi trước: engine có CER cả trang thấp hơn, trừ khi số lỗi token số của nó cao hơn; khi đó giữ Tesseract. Đây là lựa chọn cho ứng dụng, không phải kết quả nghiên cứu; báo cáo ghi rõ nó được chọn trên tập test.

Kết quả kiểm tra lần 12: 103 dòng, 1 nhãn sai (`scan_ACB_vi_p017_l029`, nhãn chuẩn hóa lỗi in của bản gốc), tỷ lệ 1/30 trên scan_eval (khoảng tin cậy Clopper–Pearson 95% 0,1–17,2%), 0 ở các tập còn lại. Hai dòng không đủ đa số được nhóm xem lại ngày 15/12 và kết luận nhãn đúng (`fg_test_vi_d1abc7c4aea81c0b`, `scan_NVL_en_p051_l027`). Nhãn đã khóa không sửa; tỷ lệ được báo cáo kèm kết quả.

Kết quả lần 13 (scan_eval_en, 119 dòng, chế độ cả trang): RapidOCR CER 0,44%, 2 lỗi token số; Tesseract 10,37%, 7 lỗi token số. Theo quy tắc đã ghi, ứng dụng dùng RapidOCR cho tiếng Anh (`results/v2/ocr_engines/scan_eval_en.csv`).

## 2026-12-15 (lần 14): L1 của GR-S2S

Trạng thái lúc sửa: đã chạy các lệnh test chính thức, chưa chấm L1 của GR-S2S. GR-S2S chạy L1 trên Colab trước khi L1 bỏ các câu chỉ có lỗi chính tả (lần 11), nên dự đoán thừa 11 câu tiếng Việt và 1 câu tiếng Anh không còn thuộc L1. Mỗi dòng được suy luận độc lập, nên dự đoán của các câu còn lại không đổi. Lệnh chấm dùng bản chỉ giữ đúng các id của L1 hiện tại (`results/v2/evaluation/test/l1_current/`); file gom gốc giữ nguyên.

Bổ sung lần 14: hai lệnh chấm GRAM trên FinGram test do select_v2 sinh thiếu `--scores`, nên `gec_eval` không áp được ngưỡng 0,8 đã chọn. Chạy lại đúng hai lệnh đó, thêm file điểm token đã niêm phong cùng dự đoán (`artifacts/gr-s2s-s1/sealed/lite-gr-s2s-s1.tar.gz/test/logs/lite-gr-s2s-s1-fingram-test_{vi,en}.scores.jsonl`); ngưỡng và dự đoán không đổi.

## 2026-12-15 (lần 15): chấm RQ3b trên bộ đo dẫn xuất

Giao thức (mục 10) quy định RQ3b chạy một lần ở G7, nhưng danh sách lệnh test do `select_v2.py` sinh ra bỏ qua thư mục `rq3b`. Bộ đo được dẫn xuất lại bằng `lock_v2.rq3b_eval_rows()` (1.800 dòng, sha256 khớp `5a596d0db2f2b5fe` trong lock) và chấm một lần ba dự đoán đã niêm phong: cỡ 0,25 triệu âm tiết với lr 4e-4 (chọn trên val ở `results/v2/l4/selections.json`), 0,5 và 1 triệu. Biến thể `raw`, không guard. Không có lựa chọn nào dựa trên kết quả test.
