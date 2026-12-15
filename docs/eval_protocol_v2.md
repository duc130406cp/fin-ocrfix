# Giao thức đánh giá v2 (đăng ký trước)

Nhóm 09. Đề tài: hậu xử lý lỗi OCR cho báo cáo tài chính tiếng Việt và tiếng Anh bằng Transformer: so sánh seq2seq và LLM cỡ nhỏ, tập trung vào lỗi dấu và việc bảo toàn số liệu, thuật ngữ tài chính.

Giao thức này được commit ở G0, trước mọi lần huấn luyện v2, và đẩy lên remote ngay để có dấu thời gian. Các ô `<điền ở G1>` được điền bằng một commit bổ sung lúc khóa dữ liệu, trước khi huấn luyện. Lý do của từng quy tắc nằm trong kế hoạch v2 (`docs/ke_hoach_v2.md`); tài liệu này chỉ ghi quy tắc. Khi hai tài liệu khác nhau, giao thức này được dùng.

## 1. Nguyên tắc

- Test v1 và chuỗi OCR đã khóa của nó không thay đổi. Mọi tập test khác được khóa hash trước khi huấn luyện.
- Mọi lựa chọn (learning rate, checkpoint, ngưỡng, hệ thống, seed giao cho ứng dụng) làm trên val theo quy tắc ở mục 6. Dev v1 không dùng để chọn hay hiệu chỉnh gì.
- Test được chấm đúng một lần, ở G7, sau khi commit mọi lựa chọn trên val.
- Kết quả không đạt vẫn được báo cáo đầy đủ.

## 2. Tập dữ liệu

| Tập | Thành phần | Số bản ghi | Hash |
|---|---|---|---|
| test v1 | 10 mã: DHG, FPT, GMD, HPG, IMP, PNJ, REE, SAB, SSI, VCB; light và heavy | 3.000 (VI 2.000, EN 1.000) | theo `data/dataset.lock.json` hiện có |
| dev v1 | cùng tài liệu với test v1 | theo v1 | theo `data/dataset.lock.json` hiện có |
| test-B | VI: 8 mã chỉ có bản VI (n = 8) BAF, CTF, DXG, HPT, LPB, NBB, PC1, TRA; EN: 5 mã DSE, SSB, VBB, VCI, VCS; light và heavy; `src/build_dataset.py` nguyên trạng với `data/v2/sources_testB.csv` | 200n + 500 = 2.100 | `testB_vi.jsonl` e1fb09ec673833c8, `testB_en.jsonl` 740beb3515338e78 |
| val | cố định STB (ngân hàng), BVH, KDC, BMP; cùng công thức và mã nguồn với test v1 | 1.200 (VI 800, EN 400) | `val_vi.jsonl` 08e2a9be1781381e, `val_en.jsonl` 643de7aa87a61768 |
| val-train | các trang còn lại của 4 mã val | 17.912 VI, 16.507 EN ví dụ chế độ OCR (6.896 và 6.355 dòng gốc) | `valtrain_ocr_mix_vi.jsonl` 131668a0bcc34097, `valtrain_ocr_mix_en.jsonl` b3604e4e534e662b |
| train | 24 mã sau G1a, liệt kê bên dưới | 100.533 VI, 106.533 EN ví dụ chế độ OCR (38.705 và 41.015 dòng gốc, 159.440 cặp Tesseract) | `train_ocr_mix_vi.jsonl` e0d9fd55eb325527, `train_ocr_mix_en.jsonl` cea630cc9270ceb0; cặp có hộp từ theo `pairs_manifest.json` 01c3b261ed7acfc4 |
| scan | ACB (VI), EIB (VI và EN), NVL (VI và EN), PDR (VI), BCTC kiểm toán có bản scan ký và bản số cùng báo cáo, cùng năm, khoảng 300 dòng (180 VI, 120 EN); ảnh cắt và OCR cố định ở G1, đích từ bản số qua kiểm tra trực quan khóa trước 14:00 2026-12-15 | khoảng 300 (ảnh cắt: VI 373, EN 203) | ảnh và OCR `scan_crops.jsonl` b775177ccefffcfc, ảnh theo manifest 62dd8074a10ce89f; đích `<điền trước 14:00 2026-12-15>` |
| scan mặc định ứng dụng | RAL, KHG (VI), khoảng 80 dòng; cùng quy trình nhãn scan; chỉ dùng chọn cấu hình OCR của ứng dụng | khoảng 80 (ảnh cắt: 179) | ảnh và OCR chung `scan_crops.jsonl` b775177ccefffcfc với tập scan; đích `<điền trước 14:00 2026-12-15>` |
| FinGram pool | test: khoảng 500 câu mỗi ngôn ngữ từ mã test-B; dev: khoảng 150 câu mỗi ngôn ngữ từ mã val | test 500 + 500, dev 150 + 150 | `fingram_pool_test_vi.jsonl` caf611174f04f0b6, `fingram_pool_test_en.jsonl` 5af3a88c2714271a, `fingram_pool_dev_vi.jsonl` 3fb13ffaf2aee889, `fingram_pool_dev_en.jsonl` 1c7d7131687e1ff6 |
| FinGram test | 200 câu mỗi ngôn ngữ: 40 lỗi do LLM thương mại sinh, 30 lỗi tự nhiên được đề xuất tự động, 30 chèn lỗi bằng luật, 100 câu đúng | 400 | câu `<điền trước 07:00 2026-12-15>`; nhãn `<điền trước 15:00 2026-12-15>` |
| FinGram dev | 80 câu mỗi ngôn ngữ: 30 lỗi, 50 đúng | 160 | câu `<điền trước 07:00 2026-12-15>`; nhãn `<điền trước 07:00 2026-12-15>` |
| Bộ đo L1 | câu lỗi ngữ pháp do LLM sinh và lỗi tự nhiên của FinGram test (bỏ câu chỉ có lỗi chính tả), không nhiễu, cắt thành dòng | 128 (VI 59, 8 doanh nghiệp; EN 69, 5 doanh nghiệp) | `l1_vi.jsonl` 0b28e8351da65a70, `l1_en.jsonl` 4c5f32dc2ba2e4b4 (dựng bằng `src/l1_build.py`) |
| RQ3b | đích VI của test v1 và test-B đã bỏ dấu | 100 × (10 + n) = 1.800 dòng | dẫn xuất từ `vi_test.jsonl` và `testB_vi.jsonl` đã khóa, JSONL chuẩn 5a596d0db2f2b5fe |

Hash trong bảng là 16 ký tự đầu của sha256 tệp trong `data/v2/` (bộ đo RQ3b: sha256 của JSONL dẫn xuất); hash đầy đủ, artefact lớn ngoài git và quy tắc dẫn xuất ở `data/v2/dataset_v2.lock.json`.

Val đã cố định sau G1a: STB, BVH, KDC, BMP đều đạt 100 dòng VI (20% có số) và 50 dòng EN trên khoảng trang BCTC đã ghi bằng bộ trích v1 nguyên trạng. KDC đạt dù dàn hai trang một mặt; VRE chuyển sang train. Kiểm tra lại trong container đã ghim (PyMuPDF 1.28.0) sau khi bỏ đích trùng chính xác giữa các tài liệu cùng ngôn ngữ trong cùng tập: số ứng viên không đổi so với G1a và cả 8 tài liệu val đều đạt (`data/v2/quota_check.csv`).

Test-B sau kiểm tra G1a:
- Tiêu chí: đạt hạn ngạch v1 trên khoảng trang BCTC đã ghi bằng pipeline v1 nguyên trạng; dàn hai trang một mặt tự nó không phải lý do loại.
- Pool VI (12 mã): TRA, PC1, KDH, DXG, HPT, BAF, LPB (ngân hàng), BSI, LHG, NBB, HQC, CTF. VTP bị bỏ trước bốc thăm: phông chữ hỏng ở các trang tường thuật, mật độ dấu trên khoảng BCTC dưới dải của pool.
- Pool EN (9 mã): VCI, VBB, CTD, SSB, VDS, DSE, AGR, VNG, VCS. VCI chỉ dùng EN vì các file VI hỏng mã hóa phông chữ, bị loại khỏi train.
- Mọi mã trong cả hai pool bị loại khỏi train, dù được bốc thăm hay không. Chấp nhận và ghi lại năm tài chính kết thúc trong 2024 hoặc đầu 2025, gồm HPT 31/03/2025 và CTD 30/06/2024.
- Bốc thăm: seed 20261214, khóa xếp hạng sha256("seed:ngôn ngữ:mã"). VI: LPB (ngân hàng duy nhất) cộng 7 trong 11 mã phi ngân hàng có khóa nhỏ nhất. EN: chọn đều trong 75 tổ hợp 5 mã có ít nhất một ngân hàng (VBB hoặc SSB) và tối đa hai công ty chứng khoán (VCI, VDS, DSE, AGR), chỉ số sha256("seed:en:subset") mod 75 trên danh sách tổ hợp xếp theo thứ tự từ điển. Mã không đạt hạn ngạch trên khoảng trang BCTC (VI ≥ 20 dòng có số và ≥ 80 dòng không số, EN ≥ 50 dòng, sau khi bỏ đích trùng chính xác giữa các tài liệu cùng tập) được thay bằng mã chưa rút có khóa nhỏ nhất cùng tầng.
- Kết quả: VI gồm BAF, CTF, DXG, HPT, LPB, NBB, PC1, TRA (n = 8); EN gồm DSE, SSB, VBB, VCI, VCS. Cả 13 tài liệu đạt hạn ngạch trong container đã ghim, không có lần thay thế. Seed, thủ tục và kết quả ở `data/v2/testB_draw.json`; kiểm tra hạn ngạch ở `data/v2/quota_check.csv`. Mẫu biểu ngân hàng VI có ở VCB (test v1), STB (val) và LPB (test-B).

Train gồm 24 mã: MBB, TCB, VPB, HDB, CTG, SHB, MSB, HCM, PVI, BMI, VHM, VRE, NLG (báo cáo 2023), MSN, VNM, STK, GEX, POW, PET, PVS, DBD, STG, HAH (file song ngữ, kiểm tra ngôn ngữ từng dòng) và VJC (chỉ EN). VJC không đạt hạn ngạch v1 trên khoảng trang BCTC đã ghi bằng pipeline v1 nguyên trạng nên dùng làm dữ liệu train EN. Sau giới hạn 2.500 dòng mỗi doanh nghiệp mỗi ngôn ngữ, ước tính 31,7 nghìn dòng VI và 30,2 nghìn dòng EN trước lọc rò rỉ.

Nhãn scan (áp dụng cả phần mặc định ứng dụng):
- Mọi mã scan và scan mặc định ứng dụng đã có BCTC kiểm toán cả bản scan ký và bản số có lớp văn bản của đúng cùng báo cáo, cùng năm; trang tương ứng trong báo cáo thường niên ghi ở `data/v2/sources_scan.csv`. Không dùng lớp OCR ẩn làm đích. Đối chiếu trang giữa hai bản, chỉ ghép trong trang số tương ứng.
- Lấy mẫu trang phân tầng giữa thuyết minh, các báo cáo chính và trang báo cáo kiểm toán/Ban Giám đốc theo tỷ lệ tự nhiên; BCTC kiểm toán không có phần tường thuật. Dòng scan EN chỉ lấy từ EIB và NVL.
- OCR đại diện của ảnh cắt được ghép mờ với các đoạn văn bản số sau NFC, casefold và gộp khoảng trắng, giữ dấu, chữ số và dấu câu. Điểm `fuzz.ratio` trên thang 0–100: nhận khi tốt nhất ≥ 90 và hơn ứng viên khác vị trí tốt thứ hai ít nhất 5 điểm; không có ứng viên thứ hai thì chỉ xét ngưỡng 90. Lấy nguyên đoạn bản số khớp làm đích, lưu trang, vị trí và điểm ghép. Loại mục không xác định được trang, điểm thấp hoặc mơ hồ. Các ngưỡng cố định ngay tại đây, trước mọi đầu ra hệ thống trên scan.
- Hai mô hình đa phương thức thuộc hai họ khác nhau, không thuộc các hệ thống được đánh giá, đọc độc lập ảnh cắt và đích đề xuất, đánh dấu đồng ý/không đồng ý và chuỗi sửa nếu không đồng ý; không thấy quyết định của nhau hay đầu ra hệ thống được đánh giá. Bất đồng qua lượt phân xử thứ ba bằng mô hình không thuộc các hệ thống được đánh giá, dựa trên ảnh; mục chưa giải quyết hoặc không đọc được bị loại.
- Báo cáo số ảnh cắt ban đầu và còn lại, số loại theo từng lý do (kể cả lọc ngược), đồng thuận giữa hai lượt đọc trước phân xử. Nhóm kiểm tra ngẫu nhiên có seed 10% nhãn còn lại riêng cho mỗi tập scan; báo cáo số kiểm, số nhãn sai và tỷ lệ dòng còn lỗi với khoảng Clopper–Pearson hai phía 95%.

Nhãn FinGram test và dev:
- Câu đúng giữ nguyên văn báo cáo làm đích. Câu chèn lỗi bằng luật có đích là câu gốc theo phép dựng. Một LLM thương mại không thuộc các hệ thống được đánh giá sinh thêm lỗi thực tế từ pool đã khóa, theo lệnh chèn đúng một lỗi thuộc một loại chỉ định trong phân loại kiểu VGEC; đích là câu gốc. Lỗi tự nhiên và bản sửa tối thiểu được đề xuất tự động từ mẫu pool có seed; VI thiếu lỗi tự nhiên thì bù bằng câu do LLM sinh, ghi số lượng và nguồn riêng.
- Test và dev được tạo trong các lượt riêng với seed khác nhau; không dùng câu hay phản hồi kiểm định test để sửa dev hoặc bộ sinh. Dev có 30 câu lỗi được sinh hoặc đề xuất và 50 câu đúng mỗi ngôn ngữ, qua cùng quy trình kiểm định, khóa trước 07:00 2026-12-15, trước huấn luyện GR-*. Câu sinh hoặc đề xuất được lọc ngược so với train ngay sau khi sinh, trước khi kiểm định.
- Mỗi mục sinh lỗi (bằng luật hoặc LLM) hoặc lỗi tự nhiên được hai mô hình thuộc hai họ khác nhau, không thuộc các hệ thống được đánh giá, kiểm định độc lập: đúng một lỗi thuộc loại dự kiến, đích trôi chảy và sửa tối thiểu, loại lỗi đúng, số liệu không đổi. Câu đúng được kiểm tra là đúng và giữ nguyên. Mô hình không thấy tầng nguồn hay kết luận của nhau; loại dự kiến chỉ đối chiếu sau khi mỗi mô hình tự gán loại. Bất đồng qua lượt phân xử thứ ba bằng mô hình không thuộc các hệ thống được đánh giá hoặc mục bị loại; mục vẫn chưa chắc bị loại và được đếm.
- Lưu nhãn M2 và jsonl cùng nguồn gốc, phiên bản mô hình, prompt, seed, quyết định kiểm định; khóa hash. Báo cáo Cohen κ trước phân xử trên quyết định chấp nhận và trên loại lỗi (kể cả "không lỗi"), số loại theo lý do và kết quả nhóm kiểm tra ngẫu nhiên có seed 10% nhãn riêng cho test và dev. Báo cáo ghi rõ nhãn bán tự động và cách kiểm tra; họ G chỉ xác nhận hiệu quả trên tầng chèn lỗi bằng luật và tầng do LLM sinh đã qua quy trình này, dùng câu đúng làm đối chứng và cho G3; lỗi tự nhiên là thăm dò.

QA 100 dòng train/val: kiểm tra tự động lớp văn bản cộng hai lượt đọc độc lập ảnh dòng bằng hai mô hình đa phương thức như scan; bất đồng qua lượt phân xử thứ ba, mục chưa giải quyết bị loại. Nhóm kiểm tra ngẫu nhiên có seed 10% số dòng này (10 dòng), ghi kết quả; QA phân tầng trang có ảnh nền và trang tách đôi do pipeline thực hiện.

Quy tắc tách biệt:
- Tách theo mã chứng khoán: mã thuộc bất kỳ tập đánh giá nào (kể cả scan, scan mặc định ứng dụng, FinGram) bị loại khỏi train ở mọi năm và mọi bản.
- Loại khỏi train công ty mẹ, công ty con và công ty cùng tập đoàn của mọi mã đánh giá. Bảng `data/v2/ownership.csv` lấy ngày tham chiếu 31/12/2024, hash 5f54c8e0dcdf6c81; thay đổi sở hữu về sau được ghi lại nhưng không đổi phân tập.
- Công ty mẹ là doanh nghiệp hoặc tập đoàn kinh tế nắm quyền chi phối (trên 50% vốn hoặc quyền bổ nhiệm), kể cả qua nhiều công ty liên kết (TTC với VNG), công ty mẹ cuối cùng ở nước ngoài (SCG với BMP), tập đoàn nhà nước (PVN, Viettel, VRG, EVN, Vinatex) và ngân hàng thương mại nhà nước (như Agribank). Cơ quan và tổ chức nắm vốn nhà nước (Ngân hàng Nhà nước, Bộ Tài chính, SCIC, tổ chức đầu tư vốn cấp thành phố như HFIC) không tính là công ty mẹ.
- Sau kiểm tra G1a, không mã train nào phải loại vì sở hữu. Liên kết chéo giữa các tập dưới mức chi phối được ghi lại và báo cáo, không loại: VNM với SAB/REE qua cổ đông, CTG với VCB qua Ngân hàng Nhà nước, GEX với EIB khoảng 10%.

Chống rò rỉ (áp cho mọi đơn vị huấn luyện, kể cả câu ngữ pháp, dòng đối chứng, ngữ cảnh, văn bản RQ3b, dữ liệu mô hình cụm từ và KenLM). Chuẩn hóa: NFC, casefold, bỏ dấu câu, chữ số thành 0. Tập đích: test v1, dev v1, test-B, val, FinGram pool test và dev, đích đại diện của scan và scan mặc định ứng dụng (chuỗi OCR của ảnh cắt).
- Theo dòng: trùng chính xác; trùng sau khi thay chữ số; `fuzz.ratio ≥ 85`; `token_set_ratio ≥ 95` và tỷ lệ độ dài ≥ 0,8.
- Theo nội dung chứa, trên văn bản nối liền của từng trang train: đích từ 8 từ trở lên, loại dòng train nằm trong cửa sổ chứa ít nhất 50% số 8-gram từ của đích; đích dưới 8 từ, chỉ loại khi văn bản train chứa nguyên đích thành một đoạn liền; đích từ 30 ký tự, loại thêm dòng có `partial_ratio ≥ 95`.
- Đích đại diện của scan: `fuzz.ratio ≥ 80`, `partial_ratio ≥ 90` với đích từ 30 ký tự, cửa sổ chứa ít nhất 30% số 5-gram từ.
- Gom cụm gần trùng trong train (`ratio ≥ 90`), giữ tối đa 3 bản mỗi cụm.
- Mục tạo sau khi khóa (câu FinGram sinh hoặc đề xuất tự động, đích scan lấy từ bản số rồi kiểm tra trực quan) được lọc ngược so với train bằng đúng các quy tắc trên; mục khớp bị bỏ khỏi tập đánh giá và được đếm. Train đã khóa không bao giờ bị sửa.

## 3. Quy ước đầu vào

Runner, guard-v2 và `review.py` chỉ đọc `id`, `lang`, `source` và các file phụ OCR (chuỗi OCR, độ tin cậy, hộp). Không đọc `target`, `has_number`, `noise`, `error_types`. Ngưỡng của guard và ngưỡng tự áp dụng chỉ phụ thuộc ngôn ngữ và độ tin cậy OCR, không phụ thuộc mức nhiễu. Kiểm thử: xóa các trường cấm khỏi bản ghi thì đầu ra giống hệt từng byte.

## 4. Hệ thống

| ID | Định nghĩa |
|---|---|
| OCR | chuỗi `source`, không sửa |
| S2S-B | ByT5-base, fine-tune toàn phần, không ngữ cảnh, 3 seed |
| LLM-0.8 | Qwen3.5-0.8B (bản chat, không thinking, lớp `Qwen3_5ForCausalLM`), fine-tune toàn phần, lệnh ngắn cố định, không ngữ cảnh, 3 seed |
| thô | đầu ra sau hậu xử lý chung `src/postprocess.py`: NFC và khoảng trắng hai đầu; nguồn rỗng thì đầu ra rỗng; lặp prompt, lặp n-gram, tỷ lệ độ dài bất thường thì trả về nguồn; cắt sinh thừa bằng căn chỉnh cục bộ khi đầu ra dài hơn nguồn quá k ký tự |
| +G | đầu ra thô qua guard-v2 với danh sách thành phần ở mục 11 và ngưỡng chọn trên val cho từng hệ thống |
| CHÍNH | một trong S2S-B+G và LLM-0.8+G, chọn theo mục 6 |
| A0, A1, A1-pm, A2 | ByT5-small: không tích chập; tích chập tĩnh trên Q/K/V của 12 lớp encoder (W = 5); A1 cộng nhánh hạng thấp R = 16 khớp tham số với DSC; DSC (R = 16, W = 5). Mọi nhánh A trên cùng một loại máy là Kaggle RTX PRO 6000 (notebook K4), bf16 autocast với trọng số chủ và trạng thái Adafactor fp32, micro-lô 64 không tích lũy gradient (lô hiệu dụng 64), Adafactor, 120 nghìn ví dụ (sửa đổi 2026-12-14; trước đó là RTX 2060, fp32) |
| S2S-B-K | bỏ (sửa đổi 2026-12-14, lần 2): S2S-B nay chạy trên Kaggle RTX PRO 6000, cùng loại máy và dtype với ByT5-base có ngữ cảnh và ByT5-base + DSC, nên mọi phép so với S2S-B-K (mục 13) dùng S2S-B seed 1 |
| GR-S2S | ByT5-base huấn luyện chung chế độ OCR và chế độ ngữ pháp (ngữ pháp chiếm 30% của khoảng 230 nghìn ví dụ), seed 1 |
| GR-LLM | adapter LoRA ngữ pháp trên Qwen3.5-0.8B, 1 seed |
| GRAM | một trong GR-S2S và GR-LLM, chọn theo mục 6 |

Giải mã: tham lam. ByT5: `max_new_tokens = min(384; 1,25 × số byte của dòng + 32)`. Qwen: `max_new_tokens = 2 × số token của dòng nguồn + 16`, dừng ở xuống dòng. Mỗi hệ thống quét learning rate, huấn luyện và suy luận chính thức trên một loại máy và một dtype: mBART-50, vn-spell-small, ByT5-small của RQ3b và baseline ngữ pháp zero-shot trên Colab L4; S2S-B, LLM-0.8, GR-S2S, GR-LLM, A0–A2 và mọi hệ thống khác trên Kaggle RTX PRO 6000. Mọi hệ thống dùng bf16 autocast với trọng số chủ fp32 (LoRA: mô hình nền bf16, adapter fp32). Hai hệ thống của cặp chính cùng loại máy và dtype; H5, H6 so chất lượng đầu ra; thời gian huấn luyện và tốc độ chỉ được so trong cùng máy.

Ngân sách: 160 nghìn ví dụ mỗi lần chạy đầy đủ cho mọi họ dùng ngân sách chung, quét learning rate ở 80 nghìn ví dụ với 1 seed. Lưới learning rate: ByT5-base AdamW {1e-4; 2e-4; 4e-4}; Qwen toàn phần {1e-5; 2e-5; 5e-5}; ByT5-small nhánh A Adafactor {3e-4; 1e-3; 3e-3}. Quy tắc tăng ngân sách xét một lần trên lần quét của cặp chính: nếu CER val giảm hơn 2% tương đối giữa 64 nghìn và 80 nghìn ví dụ ở cả hai họ, ngân sách chung tăng lên 240 nghìn. Hai lần quét chạy đầu notebook K5 trên cùng máy; K5 áp quy tắc với cả hai đường cong và ghi quyết định trước mọi lần chạy đầy đủ. Không họ nào dùng ngân sách chung chạy bản đầy đủ trước khi quyết định này được biết.

## 5. Chỉ số

Mọi chỉ số tính sau chuẩn hóa NFC, trừ bảng độ nhạy chuẩn hóa.

- CER: tổng khoảng cách sửa ký tự (Levenshtein) giữa đầu ra và đích chia cho tổng số ký tự đích, tính gộp (micro) trên tập dòng, đơn vị %. ΔCER = CER(hệ thống) − CER(đối chứng), đơn vị điểm %. WER tương tự trên từ tách bằng khoảng trắng.
- CER_g: CER tính trên các dòng của cụm g (tài liệu).
- WorseRate: tỷ lệ dòng có khoảng cách sửa tới đích lớn hơn của nguồn.
- CleanCorr: trong các dòng có nguồn trùng đích, tỷ lệ dòng có đầu ra khác đích.
- Exact-line: tỷ lệ dòng có đầu ra trùng đích sau NFC và chuẩn hóa khoảng trắng.
- Chỉnh sửa: tách bằng `src/edits.py` (opcode mức từ trên tọa độ nguồn, gộp chỉnh sửa kề nhau). P/R/F0.5 theo chỉnh sửa tính theo số lượng và theo số ký tự.
- Token số: đoạn dài nhất gồm chữ số, ký tự dễ nhầm (O, o, l, I, |, và S, B khi kẹp giữa chữ số hoặc dấu phân cách) và `.,:;'`, có ít nhất một chữ số thật, kèm `(`, `-`, `%`; trừ mã (mục 11). Lớp thay đổi sau căn chỉnh: FORMAT, SEP_CHANGE, DIGIT_SUB, DIGIT_INS/DEL, SIGN, PCT, SPLIT/MERGE, DELETED, SPURIOUS, cộng lớp số mục.
- NumAcc: số token số đích được tái tạo đúng nguyên văn trong đầu ra chia cho số token số đích.
- ValueChangeIntroduced: số token số đích đúng hoặc chỉ khác FORMAT trong nguồn nhưng mang bất kỳ lớp đổi giá trị nào trong đầu ra, cộng số token SPURIOUS không gióng được với số nào trong nguồn; đếm gộp, không bù trừ.
- Thuật ngữ: danh sách chấm là `data/terms.csv` cộng phần mở rộng cố định ở G1 (hash `<điền ở G1>`), không dùng cho guard. TermRecall: số lần xuất hiện thuật ngữ trong đích được tái tạo đúng trong đầu ra chia cho số lần xuất hiện trong đích. TermBroken: trong các lần xuất hiện đã đúng ở nguồn, tỷ lệ không còn đúng ở đầu ra (của OCR bằng 0). TermRestored: trong các lần xuất hiện sai ở nguồn, tỷ lệ được sửa đúng.
- Dấu (VI, theo `metrics_v2.diacritic_scores`): mỗi âm tiết đích được gióng với đầu ra bằng quy hoạch động không phân biệt hoa thường (chi phí 0 nếu trùng, 1 nếu chỉ khác dấu, 2 nếu khác chữ gốc hoặc thêm/bớt) và nhận một trạng thái: OK (trùng), TONEPOS (chỉ khác vị trí đặt dấu thanh, như hoà/hòa), DIAC (cùng chữ gốc, khác dấu), BASE (khác chữ gốc hoặc không gióng được). N là tổng số âm tiết đích của tập, như nhau với mọi hệ thống. DER = #DIAC/N (mẫu số cố định). SylER = (N − #OK)/N. Tỷ lệ phục hồi dấu = #{DIAC ở nguồn, OK ở đầu ra}/#{DIAC ở nguồn}. Tỷ lệ làm hỏng dấu = #{OK ở nguồn, không OK ở đầu ra}/#{OK ở nguồn}; phần chỉ do DIAC báo cáo kèm. TONEPOS đếm riêng.
- Rà soát: risk–coverage, AURC, P_auto (độ chính xác của phần tự áp dụng), khối lượng phải duyệt.
- Ngữ pháp: EN dùng ERRANT F0.5; VI dùng bộ chấm M2 trên âm tiết; tỷ lệ báo động sai là tỷ lệ câu đúng nhận ít nhất một chỉnh sửa.
- RQ3b: độ khớp chính xác theo dòng là chỉ số chính; độ chính xác âm tiết là chỉ số phụ.

## 6. Quy tắc chọn trên val

- Checkpoint: mỗi 500 bước tính CER tham lam trên toàn bộ 1.200 bản ghi val; giữ checkpoint có CER thấp nhất. Không dùng val-train.
- Learning rate của mỗi họ: CER trung bình thấp nhất trên 4 ô val (đầu ra thô) ở lần quét nửa ngân sách.
- Ngưỡng guard của mỗi hệ thống, riêng theo ngôn ngữ: giảm CER trung bình 4 ô val (trung bình trên các seed) nhiều nhất, với ràng buộc CleanCorr val ở light ≤ 2%. Ngưỡng cắt sinh thừa k chọn cùng cách.
- CHÍNH: hệ thống có CER trung bình 4 ô val thấp hơn giữa S2S-B+G và LLM-0.8+G, với ràng buộc CleanCorr val ở light của cả hai ngôn ngữ ≤ 2%; nếu cả hai vi phạm thì chọn hệ thống có CleanCorr thấp hơn; nếu bằng nhau thì chọn S2S-B+G.
- Seed giao cho ứng dụng: seed có CER val trung bình 4 ô ở giữa.
- τ tự áp dụng (RQ6): ngưỡng nhỏ nhất trên val có cận dưới Clopper–Pearson một phía 95% của P_auto ≥ 0,95, tính với cỡ mẫu hiệu dụng n/DEFF (DEFF trên val).
- GRAM và ngưỡng tin cậy ngữ pháp: một ngưỡng chung cho hai ngôn ngữ, chọn trên FinGram dev để F0.5 gộp cao nhất với điều kiện có không quá 5 báo động sai trên 100 câu đúng của dev; GRAM là hệ thống có F0.5 dev cao hơn ở ngưỡng của nó. Baseline của G1, G2: baseline zero-shot có F0.5 dev cao nhất của từng ngôn ngữ.
- GR-S2S thay S2S-B trong ứng dụng khi, ở cả 4 ô val: cận trên một phía 95% (bootstrap ghép cặp theo dòng, phân tầng theo doanh nghiệp) của ΔCER(GR-S2S − S2S-B seed 1) nhỏ hơn max(0,05 điểm %; 5% mức giảm CER của S2S-B); WorseRate và CleanCorr tăng không quá 1 điểm %; NumBroken không tăng; ValueChangeIntroduced = 0 khi bật guard.

## 7. Thống kê chung

- Cụm là tài liệu; riêng H8, H9 cụm là doanh nghiệp (cộng lần xuất hiện VI và EN của cùng doanh nghiệp). Tập xác nhận là test v1 + test-B gộp theo ngôn ngữ: VI 10 + n tài liệu (18 khi n = 8; 16 khi n = 6), EN 15; n là số mã VI test-B thực dùng.
- Mức tác động: Δ_g là hiệu chỉ số giữa hệ thống và đối chứng trên cụm g; ước lượng là trung bình không trọng số của Δ_g. Ước lượng này dùng cho mọi quy tắc quyết định. ΔCER gộp trọng số theo ký tự và khoảng CR1 với t_{G−1} chỉ để mô tả.
- Kiểm định họ H và C1: hoán vị dấu chính xác theo cụm, liệt kê đủ 2^G tổ hợp, thống kê là trung bình Δ_g. Một phía hoặc hai phía theo bảng ở mục 8.
- Khi khóa dữ liệu, tính lại p nhỏ nhất theo số cụm thực có của từng giả thuyết và ước lượng lại lực trên val theo n thực tế, trước khi chấm test, như mục 6.2 của kế hoạch. VI G = 18 có p nhỏ nhất 3,8 × 10⁻⁶ một phía, 7,6 × 10⁻⁶ hai phía; G = 16 tương ứng 1,5 × 10⁻⁵ và 3,1 × 10⁻⁵. Họ H vẫn kiểm định được ở cả hai trường hợp vì các mức này dưới ngưỡng Holm nhỏ nhất 0,04/9 = 0,0044.
- Với hệ thống có 3 seed, lỗi của mỗi dòng là trung bình theo seed. Điều kiện vững: H1–H4 và H7–H9, ước lượng của từng seed đều cùng dấu có lợi; H5–H6, cả 9 cặp seed (3 × 3) cùng dấu với ước lượng gộp. Không đạt thì ghi "chưa vững".
- Quy tắc bất đồng: ước lượng của riêng test v1 và riêng test-B ngược dấu thì ghi "không nhất quán giữa hai tập".
- Cận trên của tỷ lệ (C2, C3, C5, C6): cận Wilson 95% với cỡ mẫu hiệu dụng n/DEFF; DEFF ước lượng trên chính dữ liệu được chấm theo cụm, chặn dưới ở 1.
- Light và heavy là đo lặp trên cùng đích.

## 8. Họ H: bài toán chính

Holm trên p chính xác, α = 0,04, m = 9.

| ID | Hệ thống | Đối chứng | Chỉ số | Ô | Chiều | Số cụm |
|---|---|---|---|---|---|---|
| H1 | S2S-B+G | OCR | CER | VI heavy | một phía, giảm | 10 + n (18; 16) |
| H2 | S2S-B+G | OCR | CER | EN heavy | một phía, giảm | 15 |
| H3 | LLM-0.8+G | OCR | CER | VI heavy | một phía, giảm | 10 + n (18; 16) |
| H4 | LLM-0.8+G | OCR | CER | EN heavy | một phía, giảm | 15 |
| H5 | S2S-B thô | LLM-0.8 thô | CER | VI heavy | hai phía | 10 + n (18; 16) |
| H6 | S2S-B thô | LLM-0.8 thô | CER | EN heavy | hai phía | 15 |
| H7 | CHÍNH | OCR | DER | VI heavy | một phía, giảm | 10 + n (18; 16) |
| H8 | CHÍNH | OCR | TermRecall | heavy, VI và EN | một phía, tăng | doanh nghiệp có thuật ngữ, tối đa 15 + n (23; 21) |
| H9 | CHÍNH | OCR | NumAcc | heavy, VI và EN | một phía, tăng | doanh nghiệp có token số, tối đa 15 + n (23; 21) |

Các cặp số trong ngoặc lần lượt ứng với n = 8 và n = 6. H8, H9 có tối đa 10 doanh nghiệp test v1 + n VI test-B + 5 EN test-B = 15 + n cụm; p nhỏ nhất một phía là 2⁻ᴳ (1,2 × 10⁻⁷ khi G = 23; 4,8 × 10⁻⁷ khi G = 21).

H7 chỉ được công nhận khi Holm bác bỏ và SylER gộp trung bình theo seed của CHÍNH trên VI heavy không lớn hơn của OCR, và điều này cũng đúng với từng seed. Nếu không, ghi "không công nhận: DER giảm kèm mất âm tiết".

## 9. Tiêu chí chấp nhận

Áp cho CHÍNH, báo cáo cho S2S-B+G và LLM-0.8+G. Mọi điều kiện phải cùng đạt; mỗi điều kiện ở mức 0,05 một phía, không hiệu chỉnh bội.
- C1. Không kém hơn ở light, từng ngôn ngữ: hoán vị dấu một phía, H0: trung bình Δ_g ≥ δ, với δ = 0,1 × trung bình không trọng số theo tài liệu của CER OCR trên ô light của tập gộp. δ VI = 0,1586 điểm % (0,00158628), δ EN = 0,0219 điểm % (0,00021896). Lực ước lượng trên val trước khi chấm; dưới 0,5 thì C1 vẫn áp và ghi là thiếu lực.
- C2. Cận trên của WorseRate ở mỗi ô light dưới 5%.
- C3. Cận trên của tỷ lệ làm hỏng dấu ở VI light dưới 1%.
- C4. ValueChangeIntroduced = 0 trên cả bốn ô của tập gộp.
- C5. Cận trên của TermBroken(hệ thống + G) không quá 1 điểm %.
- C6. Cận trên của tỷ lệ dòng L1 bị sửa không quá 5%, cụm là doanh nghiệp (chỉ đo cho hệ thống chạy ở lượt niêm phong 2).
- C7. Không có đầu ra lặp prompt trên val và test.

Hệ thống không đạt không được khuyến nghị cho chế độ tự áp dụng. Số liệu không bao giờ được tự áp dụng trong ứng dụng.

## 10. Họ D và họ G

Họ D, α = 0,05 một phía:
- D1: A2 có CER thấp hơn A1 trên VI heavy của tập gộp. d_s = trung bình không trọng số theo tài liệu của CER(A2_s) − CER(A1_s) cho cặp seed s; kiểm định t ghép cặp một phía trên n cặp đã xong, bậc tự do n − 1.
- n mặc định là 6. Sau 6 cặp, nếu 1,19 × độ lệch chuẩn của d_s trên val VI heavy lớn hơn 10% CER val VI heavy trung bình của A1, thêm 2 cặp (n = 8). Thứ tự cắt có thể hạ n xuống 5, không thấp hơn. n chỉ được quyết định bằng val hoặc thời gian.
- Điều kiện vững: khoảng tin cậy 95% bootstrap hai tầng (seed × tài liệu) của trung bình d_s nằm hoàn toàn dưới 0; nếu không, ghi "chưa vững".
- Lực 80% phát hiện được khoảng 1,36; 1,19; 0,98 độ lệch chuẩn của d_s với n = 5, 6, 8.

Họ G, Holm với α = 0,01, m = 3 (m = 2 trên G1 và G3 nếu G2 bị cắt):
- G1: GRAM có F0.5 cao hơn baseline trên FinGram-VI test, tầng chèn lỗi bằng luật, tầng do LLM sinh đã qua quy trình kiểm định ở mục 2 và câu đúng; ngẫu nhiên hóa xấp xỉ ghép cặp theo câu, một phía, 10⁵ lần lấy mẫu.
- G2: như G1 trên FinGram-EN test.
- G3: tỷ lệ báo động sai của GRAM trên 200 câu đúng (VI và EN gộp) ở ngưỡng triển khai nhỏ hơn 15%; nhị thức chính xác một phía, H0: tỷ lệ ≥ 15%. Bác bỏ khi có không quá 16, 17, 18 báo động sai ứng với mức Holm 0,0033; 0,005; 0,01. Lực: 0,98–0,99 nếu tỷ lệ thật 5%, 0,76–0,89 nếu 7%.
- Kết luận họ G là về checkpoint cụ thể được giao và đúng tập câu FinGram với nhãn bán tự động; chỉ xác nhận trên tầng chèn lỗi bằng luật và tầng do LLM sinh đã qua kiểm định, dùng câu đúng làm đối chứng và cho G3; lỗi tự nhiên là thăm dò. Không suy ra về công thức huấn luyện.

## 11. Guard-v2 (danh sách thành phần cố định)

Danh sách này được ghi ở G0 sau khi các kiểm thử dưới đây qua; ngưỡng chọn trên val (mục 6).
1. Biên dòng theo loại thao tác: hoàn tác dấu câu cuối chèn thêm khi nguồn kết thúc bằng chữ hoặc số; cho phép thay hoặc xóa dấu câu cuối; hoàn tác đổi hoa/thường ký tự đầu trừ cặp dễ nhầm hình dạng (c, o, s, v, w, x, z, i/l, k, p, u); hoàn tác đổi kiểu nháy, cho phép xóa nháy lạc.
2. Số liệu, theo thứ tự ưu tiên: (a) đoạn liền có chữ số là mã nếu chứa chữ cái ngoài {O, o, l, I, |}, trừ S, B kẹp giữa chữ số hoặc dấu phân cách; mã, số La Mã và đoạn không có chữ số thật giữ nguyên; (b) ánh xạ O, o → 0; l, I, | → 1; S → 5, B → 8 khi kẹp; (c) opcode chạm token số được nhận nguyên khối hoặc hoàn tác; (d) tự động nhận khi chuỗi chữ số sau ánh xạ không đổi và kết quả đúng khuôn (VI `\d{1,3}(\.\d{3})*(,\d+)?`, EN `\d{1,3}(,\d{3})*(\.\d+)?`, số nguyên không nhóm cùng số chữ số, năm, ngày, số mục); token nguồn đúng khuôn không được đổi dấu phân cách. Kiểm thử cố định: '91B', 'B09-DN' giữ nguyên; '2O24' → '2024', '1.25O' → '1.250', 'l5' → '15', '15OOO' → '15000', VI '10:000' → '10.000' được nhận; '1,250' ↔ '1.250' bị chặn.
3. Cổng chấp nhận trên chuỗi bỏ khoảng trắng: mức dòng, độ tương đồng chuẩn hóa ≥ θ_sim và chênh lệch số ký tự ≤ θ_len; mức chỉnh sửa, khoảng cách sửa ≤ k_abs + k_rel × độ dài đoạn nguồn, miễn cho thay thế chỉ-dấu và chỉ-ký-tự-dễ-nhầm; chỉnh sửa chỉ đổi khoảng trắng luôn qua.
4. Cổng từ vựng (bật/tắt chọn trên val): chỉ nhận sửa một từ khi từ nguồn ngoài từ điển hoặc có độ tin cậy OCR thấp; thay thế chỉ-dấu và chỉ-ký-tự-dễ-nhầm được nhận khi log-xác suất KenLM tăng quá một biên hoặc độ tin cậy OCR dưới ngưỡng. Từ điển không dùng `data/terms.csv`.

## 12. Truy cập test và dự đoán niêm phong

- Runner chỉ chạy trên test với cờ `--official_test` và từ chối nếu hash của giao thức không khớp commit đã đẩy. Mọi lần chạy ghi vào `results/v2/test_access.log`.
- Lượt niêm phong 1: mỗi lần huấn luyện xong, job sinh dự đoán val và test (test v1, test-B, scan) kèm `--save_scores` và độ tin cậy OCR vào một gói; SHA-256 của gói được commit và đẩy ngay. Notebook Kaggle chạy offline: dùng repo do notebook K0 clone ở commit được ghim, kiểm tra hash giao thức, ghi gói và SHA-256 vào đầu ra và nhật ký; thời điểm Kaggle lưu phiên bản notebook là dấu thời gian bên ngoài; SHA-256 được đối chiếu với nhật ký, commit và đẩy trước khi mở gói.
- Lượt niêm phong 2 (2026-12-15, vòng 2 Kaggle): L1 cho S2S-B và LLM-0.8 (Kaggle K6, từ trọng số đã lưu của lượt 1 ở K5), 3 seed mỗi hệ thống; GR-S2S, GR-LLM (K6) và baseline zero-shot (Colab L4) trên FinGram test và bộ đo L, mỗi hệ thống trên máy của nó. Checkpoint dùng cho lượt 2 được lưu đúng dtype đã dùng ở lượt 1; trước L1, job chạy lại 100 dòng val của lượt 1 trên cùng loại máy và báo cáo tỷ lệ đầu ra giống hệt. Mỗi lần chạy ghi nhật ký như một lần truy cập riêng.
- RQ3b chạy một lần ở G7 và ghi nhật ký.
- Gói chỉ được mở ở G7, sau commit ghi mọi lựa chọn trên val. Không chạy lại hệ thống trên test sau khi đã mở gói.
- Kiểm tra tái lập chỉ làm trên 100 dòng val.

## 13. Phân tích định trước khác

- Độ nhạy khuôn mẫu: với mỗi giả thuyết họ H được xác nhận, ước lượng trên nhóm dòng có điểm trùng lặp bằng 0 phải cùng dấu và đạt ít nhất 50% mức tác động toàn tập; nếu không, ghi "phụ thuộc văn bản khuôn mẫu".
- Độ nhạy chuẩn hóa: CER ở bốn mức (thô; NFC và khoảng trắng; thêm gộp kiểu nháy và gạch; thêm casefold).
- Kết quả có và không có bước cắt sinh thừa; có và không có guard; ablation từng thành phần guard trên val.
- RQ6: đường risk–coverage chính là của seed giao cho ứng dụng; đường có đồng thuận 3 seed là phụ; đóng góp của độ tin cậy OCR đo bằng AURC có và không có nó.
- Mọi so sánh khác (cặp ByT5-large và Qwen3.5-2B, RQ4, RQ4b, B0 so với LLM-0.8, ByT5-base có ngữ cảnh và ByT5-base + DSC so với S2S-B seed 1, mBART-50, vn-spell-small, RQ3b, scan, nhánh B và ByT5-base + DSC, tầng lỗi tự nhiên, L2–L5) là thăm dò.

## 14. Chính sách sai lệch

- Mọi thay đổi giao thức là một commit có ngày, lý do và danh sách mục bị ảnh hưởng, ghi cả trong `docs/eval_protocol_v2_changes.md`. Không thay đổi quy tắc nào sau khi đã thấy kết quả val liên quan đến quy tắc đó, và không thay đổi gì sau khi mở gói niêm phong.
- Khi phải cắt thành phần vì thời gian hoặc quota, chỉ cắt theo thứ tự đã ghi trong kế hoạch (mục 10); các hệ quả thống kê đã định trước: G2 bị cắt thì họ G còn m = 2; số cặp DSC tối thiểu là 5; test-B, S2S-B và LLM-0.8 × 3 seed, guard-v2, họ H và tiêu chí chấp nhận không bị cắt.
- Nếu thiếu dữ liệu so với quy định (ví dụ test-B VI dưới 8 mã đạt hoặc không có ngân hàng, scan chỉ có một lượt kiểm tra trực quan, FinGram thiếu kiểm định), báo cáo ghi rõ và dùng phương án đã định: VI dùng toàn bộ n mã đạt nếu n < 8, G = 10 + n, tính lại p nhỏ nhất và lực như mục 7; scan bỏ lượt đọc thứ hai theo thứ tự cắt nhưng giữ kiểm tra ngẫu nhiên 10%; FinGram chỉ báo cáo mục đã qua kiểm định, họ G chuyển thành thăm dò nếu không đủ thành phần hoặc thiếu quy trình kiểm định đã định.
- Lỗi phát hiện sau khi mở gói (lỗi mã chấm, lỗi dữ liệu) được sửa và báo cáo cả kết quả trước và sau khi sửa; không chạy lại mô hình trên test.
- Mọi phân tích không có trong giao thức được ghi là thăm dò.
- Sửa đổi đã ghi: 2026-12-14, chuyển máy của nhánh A, LLM-0.8, GR-LLM, ByT5-base có ngữ cảnh và ByT5-base + DSC sang Kaggle RTX PRO 6000, thêm S2S-B-K, cách áp quy tắc tăng ngân sách khi hai lần quét ở hai máy, dấu thời gian của gói niêm phong khi Kaggle chạy offline, kiểm tra 100 dòng val trước lượt niêm phong 2, và ngày cố định cho các mốc khóa. Sửa trước mọi lần huấn luyện v2, nên không kết quả nào bị ảnh hưởng. Chi tiết ở `docs/eval_protocol_v2_changes.md`.
- Sửa đổi đã ghi: 2026-12-14 (lần 2), theo hạn chót 2026-12-15: S2S-B và GR-S2S chuyển từ Colab L4 sang Kaggle RTX PRO 6000 (K5, K6), bỏ S2S-B-K, hai lần quét của quy tắc tăng ngân sách cùng chạy trong K5, lượt niêm phong 2 và các mốc khóa dời về 2026-12-15. Sửa trước mọi lần huấn luyện v2. Chi tiết ở `docs/eval_protocol_v2_changes.md`.
- Sửa đổi đã ghi: 2026-12-14 (lần 3 và 4): đưa mã chấm về đúng định nghĩa đã ghi, đổi chữ ghép U+FB00–FB06 trong đích train và một câu FinGram test EN, lọc dữ liệu ngữ pháp theo đúng mục 2, hash mới ở bảng mục 2. Sửa trước mọi lần huấn luyện v2. Chi tiết ở `docs/eval_protocol_v2_changes.md`.
