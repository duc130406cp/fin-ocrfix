# Baseline ngữ pháp trên RTX 2060

`src/grammar_baselines.py` dùng lại hàm nạp và sinh của ba runner v1. Tên hệ thống là
`zs-coedit-large` (EN), `zs-bmd1905` (VI), `zs-qwen3.5-2b-grammar` (VI và EN).
Hai prompt mới không chứa ví dụ. Đầu vào sinh chỉ lấy `source`; nhãn bị loại ngay khi đọc.
Nhãn file đầu ra luôn là `gram`, kể cả L1, theo bộ dựng L1 và bộ chấm v2.

Mặc định CUDA, batch 1, greedy, ngân sách từng dòng `2 * số token nguồn + 16`;
Qwen dùng `Qwen3_5ForCausalLM`, tắt thinking qua runner, dừng ở xuống dòng.
Điểm token được lưu luôn trong `logs/*.scores.jsonl`. Nguồn rỗng cho dự đoán rỗng.
Không dùng lượng tử hóa, không dùng bf16. bmd1905 và Qwen dùng fp16.
CoEdIT/T5 dùng fp32 vì runner hiện có chặn fp16 để tránh tràn số; CPU cũng dùng fp32.
`--device cpu` truyền xuống hàm nạp, kể cả khi máy có CUDA.

Metadata ghi cấu hình máy và dtype thực tế của mỗi lượt chạy.

## Chạy dev

Chạy tại thư mục gốc repo trong PowerShell. Qwen lấy revision trong
`src/model_revisions.json`. Repo không có commit SHA đã lưu cho CoEdIT và bmd1905;
maintainer phải đặt hai biến dưới bằng commit SHA thực tế 40 ký tự của từng model trên Hub
(cùng revision cho tokenizer). Không truyền `main` hoặc SHA tự đặt.

```powershell
$env:COEDIT_REVISION = '<commit SHA 40 ký tự của grammarly/coedit-large>'
$env:BMD1905_REVISION = '<commit SHA 40 ký tự của bmd1905/vietnamese-correction-v2>'
python -X utf8 src/grammar_baselines.py --coedit_large_revision $env:COEDIT_REVISION --bmd1905_revision $env:BMD1905_REVISION
```

Lệnh chỉ mở `data/v2/fingram_dev_en.jsonl` và `fingram_dev_vi.jsonl`, không đọc hoặc hash
FinGram test/L1. Dự đoán ở `results/v2/grammar_baselines/dev/predictions/`, ví dụ:

```text
zs-coedit-large-fingram-dev_en_gram.jsonl
zs-bmd1905-fingram-dev_vi_gram.jsonl
zs-qwen3.5-2b-grammar-fingram-dev_en_gram.jsonl
zs-qwen3.5-2b-grammar-fingram-dev_vi_gram.jsonl
```

`by_lang/` chứa bản toàn ngôn ngữ theo quy ước runner; khi chấm chỉ dùng file ở thư mục
`predictions/`, tránh chấm hai lần. `--baseline bmd1905` chọn một baseline;
`--baseline qwen3.5-2b` chỉ cần revision Qwen đã có. Có thể thêm `--device cpu`.

## Lượt niêm phong

Sau khi câu FinGram/dev và L1 được khóa, dùng cùng biến revision và cấu hình như dev:

```powershell
python -X utf8 src/grammar_baselines.py --coedit_large_revision $env:COEDIT_REVISION --bmd1905_revision $env:BMD1905_REVISION --official_test
```

Script chạy lại dev của tất cả baseline trước, sau đó lần lượt nạp từng baseline để sinh
FinGram test và L1. Trước mỗi lần truy cập một tập test, script gọi cổng giao thức hiện có:
kiểm hash giao thức đã commit/đẩy và ghi `results/v2/test_access.log` kèm hash input,
revision, dtype, prompt và cấu hình. Nhật ký còn có sự kiện kết thúc cùng hash output,
và sự kiện niêm phong cùng hash gói. Script không chấm hoặc in nội dung dự đoán test.

Kết quả gồm `sealed/zs-coedit-large.tar.gz`, `sealed/zs-bmd1905.tar.gz`,
`sealed/zs-qwen3.5-2b-grammar.tar.gz` và `sealed/SHA256SUMS` dưới
`results/v2/grammar_baselines/`. Mỗi gói có `dev/predictions`, `dev/logs`,
`test/predictions`, `test/logs`; test chứa cả `*-fingram-test_{lang}_gram.jsonl`
và `*-l1_{lang}_gram.jsonl`. Gói dùng hàm tar xác định trong `src/artifacts.py`.
Ghi SHA-256 xong mới xóa bản test rời khỏi `sealed_work/`.

Commit và đẩy hash gói theo mục 12 trước khi mở gói ở G7. Không chạy lại sau khi mở.
Script từ chối ghi đè gói đã có hoặc tiếp tục một lượt niêm phong dở dang. Nếu lỗi giữa
lượt, giữ nguyên artefact và nhật ký để maintainer xử lý; script không tự chạy lại test.

## Chấm và đưa vào phân tích

`evaluate_v2.py` chấm CER, các số đếm theo tài liệu và số dòng L1 bị sửa phục vụ C6.
F0.5 cho G1/G2 phải chấm thêm bằng `gec_eval.py` (VI M2, EN ERRANT), rồi đặt JSON vào
cùng thư mục metrics để `analyze_v2.py` tự đọc. Với EN cần môi trường ERRANT/spaCy đã
ghim của repo. Ví dụ chấm toàn bộ dev, không đọc test:

```powershell
$base = 'results/v2/grammar_baselines'
python -X utf8 src/evaluate_v2.py --split fingram_dev --pred_dir "$base/dev/predictions" --glob '*-fingram-dev_*_gram.jsonl' --no_terms --metrics_dir results/v2/metrics
Get-ChildItem "$base/dev/predictions/*-fingram-dev_*_gram.jsonl" | ForEach-Object {
    $lang = ($_.BaseName -split '_')[-2]
    python -X utf8 src/gec_eval.py --split dev --lang $lang --pred $_.FullName --out "results/v2/metrics/$($_.BaseName).gec.json"
}
```

Chọn baseline có F0.5 dev cao nhất riêng VI và EN theo mục 6; commit lựa chọn trước khi
mở gói. G1/G2 so với GRAM đã chọn, không tự coi baseline là GRAM. Ví dụ ở G7, sau khi
được phép mở gói và xác minh hash:

```powershell
$base = 'results/v2/grammar_baselines'
Get-Content "$base/sealed/SHA256SUMS" | ForEach-Object {
    $digest, $name = $_ -split '  ', 2
    if ((Get-FileHash "$base/sealed/$name" -Algorithm SHA256).Hash.ToLowerInvariant() -ne $digest) { throw "Sai hash $name" }
}
New-Item -ItemType Directory -Force "$base/opened" | Out-Null
Get-ChildItem "$base/sealed/*.tar.gz" | ForEach-Object { tar -xzf $_.FullName -C "$base/opened" }
python -X utf8 src/evaluate_v2.py --split fingram_test --official_test --pred_dir "$base/opened/test/predictions" --glob '*-fingram-test_*_gram.jsonl' --no_terms --metrics_dir results/v2/metrics
python -X utf8 src/evaluate_v2.py --split l1 --official_test --pred_dir "$base/opened/test/predictions" --glob '*-l1_*_gram.jsonl' --no_terms --metrics_dir results/v2/metrics
Get-ChildItem "$base/opened/test/predictions/*-fingram-test_*_gram.jsonl" | ForEach-Object {
    $lang = ($_.BaseName -split '_')[-2]
    python -X utf8 src/gec_eval.py --split test --official_test --lang $lang --pred $_.FullName --out "results/v2/metrics/$($_.BaseName).gec.json"
}
python -X utf8 src/analyze_v2.py --metrics_dir results/v2/metrics --out results/v2/analysis
```

Giới hạn sẵn có của bộ phân tích: G1/G2 cần `analysis_inputs.json` với GRAM, baseline
đã khóa theo ngôn ngữ và bằng chứng kiểm định, cùng `sentence_scores` TP/FP/FN của bộ chấm
chính thức theo câu. `gec_eval.py` hiện chỉ xuất điểm gộp; nếu thiếu bằng chứng đó,
`analyze_v2.py` vẫn đưa baseline vào bảng `grammar_fingram`, nhưng để kiểm định G1/G2 ở
trạng thái chưa có dữ liệu. Tiêu chí C6 hiện chỉ được quyết định cho các hệ thống chính;
các baseline vẫn được đọc với số đếm L1. CLI này không thay đổi quy tắc lựa chọn/kiểm định.

## Kiểm thử và tài nguyên

Maintainer chạy, không tải model:

```powershell
python -m pytest -q tests/test_grammar_baselines.py tests/test_run_seq2seq_en.py tests/test_run_seq2seq_vi.py tests/test_run_llm.py tests/test_g7_pipeline.py
```

Ước lượng với batch 1 và văn bản ngắn theo kế hoạch: CoEdIT fp32 khoảng 3,5–5 GB VRAM;
bmd1905 fp16 khoảng 1,5–3 GB; Qwen fp16 khoảng 4,5–5,8 GB. Chỉ nạp một model mỗi lần;
giải phóng rồi mới nạp model tiếp theo. Đầu vào dài có thể vượt 6 GB.

Chưa có số đo trên thẻ của maintainer. Ước lượng dev 10–30 phút, lệnh niêm phong
(gồm dev chạy trước) 40–120 phút, không tính tải model; kernel Qwen và độ dài đầu ra
có thể làm thời gian thay đổi nhiều. Theo cỡ đã đăng ký: dev 320 lượt sinh; test và L1
1.080 lượt sinh, cộng 320 dev trong lệnh niêm phong. Metadata ghi thời gian từng tập.
