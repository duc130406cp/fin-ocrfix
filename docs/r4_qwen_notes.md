# R4 · Ghi chú Qwen3.5-2B & prompt (Tuần 1, ngày 1–2)

Các kết quả smoke/dev dưới đây là lịch sử. Ma trận test đầy đủ có 8 cấu hình Qwen
trong `results/summary.csv`; cả ba few-shot mỗi ngôn ngữ hiện khớp dev, không lấy
test. Phân tích RQ4 tích hợp nằm ở `report/results.tex`, phân tích độ bất định và
đối chứng hậu nghiệm ở `results/extended/`. Các run mới hỗ trợ pin revision,
fingerprint khi resume và raw output riêng; revision run lịch sử chưa ghi nhận
được để trống trong inventory, không suy từ Hub hiện tại.

Người phụ trách: R4 (Đồng Minh Đức). Tham chiếu: Plan4project C1, C4, C7.

## 1. Thông tin từ model card (đọc 27/11/2026)

| Mục | Giá trị |
|---|---|
| Checkpoint | `Qwen/Qwen3.5-2B` (bản post-trained/instruct). **Không** dùng `Qwen/Qwen3.5-2B-Base` |
| Bản thêm (nếu kịp) | `Qwen/Qwen3.5-4B`, cần mở model card riêng để xác nhận trước khi chạy |
| Kiến trúc | Causal LM + vision encoder; 24 layer lai Gated DeltaNet / Gated Attention; vocab 248.320; context 262K |
| Class load | `AutoModelForMultimodalLM` + `AutoProcessor` (theo code mẫu trên model card) |
| transformers | Cần bản mới nhất; model card gợi ý cài từ nhánh `main` |
| License | Apache-2.0 |
| Thinking | **Mặc định TẮT ở bản 2B** ("operates in non-thinking mode by default"). Không hỗ trợ soft switch `/think`, `/nothink` của Qwen3 |
| Sampling khuyến nghị (non-thinking, text) | `temperature=1.0, top_p=1.0, top_k=20, min_p=0, presence_penalty=2.0` |

Model card **không** nói gì về dtype trên T4 hay `attn_implementation`.

## 2. Quyết định cho `run_llm.py`

1. **Tắt thinking:** vẫn truyền `enable_thinking=False` tường minh vào `apply_chat_template`, dù đó là mặc định, để không phụ thuộc vào thay đổi template sau này. Không dùng `/no_think` vì model card nói không hỗ trợ. Sau khi sinh, kiểm tra output có `<think>` hay không và đếm vào số lỗi định dạng.
2. **Chỉ văn bản:** message dạng `[{"role":"user","content":[{"type":"text","text": prompt}]}]`, không đưa ảnh.
3. **Decoding:** greedy (`do_sample=False`), `max_new_tokens=256` theo C1, **khác** sampling khuyến nghị của model card. Lý do: tái lập kết quả. Cần ghi rõ trong `method.tex`.
4. **dtype:** T4 không có bf16, nên dùng `float16`. Nếu output hỏng (rỗng, NaN, ký tự rác) thì chuyển sang `float32` (khoảng 9 GB, vẫn vừa T4).
5. **Prompt:** toàn bộ nội dung file `prompts/*.txt` (đã gồm few-shot) là một user message. Thay `{source}` bằng `str.replace`, không dùng `.format`.
6. **Hậu xử lý (C7):** bỏ khối `<think>` nếu có, lấy dòng đầu không rỗng, bỏ tiền tố `Dòng đã sửa:` / `Corrected line:`, bỏ ngoặc kép bao ngoài, chuẩn hoá NFC. Gắn cờ `format_error` khi phải can thiệp. Code mẫu có trong notebook, bước 5.
7. **Batch:** khi batch > 1 phải đặt `tokenizer.padding_side = "left"`.

## 3. Prompt nháp (`prompts/`)

- `vi_basic.txt`, `en_basic.txt`: nguyên văn khung ở C7 (bản EN dịch tương đương), kèm 3 ví dụ few-shot: một dòng lỗi dấu/ký tự, một dòng lỗi số, một dòng đã đúng giữ nguyên.
- `vi_strict.txt`, `en_strict.txt`: giống bản basic, thêm câu ràng buộc số liệu của C7. Few-shot giống hệt bản basic, để hai bản chỉ khác đúng câu ràng buộc (RQ4).
- Few-shot trong `prompts/*.txt` đã cập nhật 2/3 ví dụ từ `vi_dev.jsonl` / `en_dev.jsonl`; ví dụ lỗi số giữ tạm đến khi tập `dev` đầy đủ có dòng `has_number=true` (xem mục 6). Tuyệt đối không lấy ví dụ từ tập `test`.

## 4. Smoke test: `notebooks/r4_qwen35_smoke_test.ipynb`

Mở trên Colab/Kaggle (GPU T4), chạy từ trên xuống. Notebook làm các việc sau:
1. Cài transformers, load model với lần lượt 3 class và ghi lại class chạy được.
2. So sánh chat template ở 3 chế độ: mặc định, `enable_thinking=False`, `enable_thinking=True`.
3. Sinh thử, phát hiện `<think>` trong output. Có thêm một lần chạy đối chứng bật thinking.
4. Chạy 4 prompt trên 6 dòng tự soạn, kiểm tra hậu xử lý, đo tốc độ.
5. In ra tổng kết để dán vào mục 5 bên dưới.

Phương án dự phòng (C4): nếu sau nửa ngày vẫn không load được hoặc không tắt được thinking, đổi `MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"`, báo nhóm và ghi lý do vào README.

## 5. Kết quả chạy thử (đã điền từ `notebooks/r4_qwen35_smoke_test.ipynb`)

- Môi trường (GPU / torch / transformers): Tesla T4 (15.360 MiB), Python 3.13.16, `torch 2.14.1+cu130`, `transformers 5.24.1` (bản PyPI, không cần cài từ `main`).
- Class load được: `AutoModelForMultimodalLM` (`Qwen3_5ForConditionalGeneration`) + `AutoProcessor`.
- dtype dùng: `torch.float16` (ổn định trên T4, không NaN/rỗng/ký tự rác).
- VRAM: sau khi load `4.44 GB`, đỉnh `4.51 GB` (dư nhiều để chạy `batch_size=4–8`).
- Template mặc định == `enable_thinking=False`: `True` (template chèn `<think>\n\n</think>\n\n`; đối chứng `enable_thinking=True` sinh `Thinking Process:...` và bị bộ lọc bắt đúng).
- Output còn thinking: `0/12` dòng (`enable_thinking=False`).
- Lỗi định dạng: `0/12` dòng.
- Khớp hoàn toàn target (6 câu tự soạn × 2 prompt): `basic` **67% (4/6)**, `strict` **83% (5/6)**.
  - Tín hiệu sớm cho RQ4: ở câu EN đã đúng `Cost of goods sold decreased by 8% compared to 2024`, bản `basic` tự sửa sai năm `2024` → `2023`, trong khi bản `strict` giữ nguyên chính xác `2024`.
  - Câu VI mất dấu hoàn toàn (`Gia von hang ban...`): cả `basic` và `strict` sửa đúng hầu hết câu, chỉ sót chữ đầu `Gia` (chưa thành `Giá`).
- Tốc độ (s/dòng) và ước tính thời gian chạy full: trung bình `1.21 s/dòng` (`batch=1`) → ước tính 1.500 dòng × 2 nhiễu × 2 prompt (6.000 dòng) ≈ `2.0 giờ` ở `batch=1` (sẽ nhanh hơn khi chạy batch trong `src/run_llm.py`).
- Ghi chú / lỗi gặp phải: `transformers` cảnh báo fallback sang reference PyTorch implementation vì chưa cài `causal_conv1d` và `flash-linear-attention` (kết quả vẫn chính xác, chỉ chậm hơn kernel tối ưu). Không cần kích hoạt phương án dự phòng C4.

## 6. Kết quả chạy thử `src/run_llm.py` trên tập `dev`

- **Cập nhật few-shot trong `prompts/*.txt`:**
  - `vi_basic.txt`, `vi_strict.txt`: lấy 2 ví dụ từ `data/vi_dev.jsonl` (`vi_12bcc59738afc823_heavy` và `vi_b074420d7b07bd39_light`).
  - `en_basic.txt`, `en_strict.txt`: lấy 2 ví dụ từ `data/en_dev.jsonl` (`en_8c39cfe5f844ebf3_heavy` và `en_3992f95ff685e31c_light`).
  - Ví dụ lỗi số (ví dụ thứ 2) tạm giữ mẫu do tập `dev` hiện tại (6 dòng) chưa có dòng `has_number=true`; sẽ thay ngay khi có tập `dev` đầy đủ.
- **Môi trường:** Colab Tesla T4, `torch 2.14.1+cu130`, `transformers 5.22.1`, `batch_size=4`, `enable_thinking=False`, greedy decoding, `max_new_tokens=256`, `seed=42`.
- **Hậu xử lý (24 dòng):** `format_error = 0/24`, `think_marker = 0/24`, `empty_prediction = 0/24`, tốc độ trung bình `0.93 s/dòng`.
- **Kết quả chấm `src/evaluate.py` (`results/dev/summary.csv`):**
  - `en_heavy`: CER `5.39%` -> `0.65%` (giảm `88.0%`), `worse = 0%`, `Term = 100%`.
  - `en_light`: CER `0.00%` -> `0.00%`, `clean_corrupted = 0%`, `Term = 100%`.
  - `vi_heavy`: CER `7.94%` -> `0.88%` (giảm `88.9%`), `worse = 0%`, `Term = 100%`, `Diac = 1.33%`.
  - `vi_light`: CER `0.29%` -> `0.59%`, `worse = 33.3%`, `clean_corrupted = 0%`, `Term = 100%`, `Diac = 1.33%`.
  - Tập `dev` mẫu chưa có dòng chứa số nên `basic` và `strict` cho kết quả giống nhau.

