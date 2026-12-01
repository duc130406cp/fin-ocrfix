# R2 · Ghi chú 2 checkpoint BARTpho (Seq2seq tiếng Việt)

Người phụ trách: R2. Tham chiếu: `Plan4project.pdf` A4, C1, C4, C6, C8.

## 1. Thông tin từ model card (đọc 01/12/2026)

| Mục | `bmd1905/vietnamese-correction-v2` (chính) | `nrl-ai/vn-spell-correction-small` (thứ hai) |
|---|---|---|
| Base | `vinai/bartpho-syllable` (theo `config.json`; model card không ghi) | `vinai/bartpho-syllable-base` |
| Kích thước | ~0,4B; d_model 1024, 12+12 layer | ~0,1B; d_model 768, 6+6 layer |
| Kiến trúc / class | `MBartForConditionalGeneration`, load bằng `AutoModelForSeq2SeqLM` | như bên trái |
| Tokenizer | `BartphoTokenizer` (sentencepiece + `dict.txt`, vocab 40.030), cần `sentencepiece` | như bên trái |
| Input | Câu lỗi, **không tiền tố**, không cần viết thường | như bên trái |
| Độ dài input | Ví dụ trên card dùng `max_length=512` | Train với input/target **256 token**; card ghi input bị cắt ở 256, khuyên tách câu trước |
| Generation | Card không nêu `num_beams`, nên mặc định greedy | `generation_config.json` không đặt `num_beams`, nên greedy |
| Dữ liệu train / metric | **Không công bố** trên model card | 545K cặp (nhiễu tổng hợp, Wiki + tin tức), 5 epoch. Word acc. trên tập eval của tác giả: nhẹ 94,6%, nặng 92,4% |
| Loại lỗi nhắm tới | Phục hồi dấu, một phần lỗi gõ (theo ví dụ trên card) | Lỗi gõ, thiếu/thừa dấu, lỗi ký tự kiểu OCR (`o↔0`, `l↔1`, `m↔rn`) |
| Giới hạn tự nêu | Repo trông như bản upload giữa lúc train (commit "Training in progress, step 105000"); ví dụ trên card còn sửa sai | Kém với lỗi dấu "đúng từ khác nghĩa", lỗi kiểu Telex, tiêu đề; **không** xử lý OCR mất/thừa cả từ; không sửa ngữ pháp |
| License | Apache-2.0 | Apache-2.0 (output nên coi là CC-BY-SA-4.0 do dữ liệu Wikipedia) |
| dtype gốc | float32 | float32 |

Trên bảng OOD của nrl-ai, bmd1905 đạt 52,0% và nrl-ai đạt 79,0%. Đây là số do chính tác giả nrl-ai công bố, nhóm chưa kiểm chứng, nên không đưa vào báo cáo như kết quả của nhóm.

## 2. Quyết định cho `src/run_seq2seq_vi.py`

1. **Input:** đưa thẳng `source` (chuẩn hoá NFC), không tiền tố. Output: `skip_special_tokens=True`, gộp khoảng trắng, chuẩn hoá NFC.
2. **Decoding (C1):** greedy (`do_sample=False`, `num_beams=1`), `max_new_tokens=256`, seed 42.
3. **`--max_input_length` mặc định theo model card:** bmd1905 dùng 512, nrl-ai dùng 256. Dữ liệu đã lọc 5–40 từ (C3), nên thực tế hiếm khi bị cắt. Số dòng bị cắt được ghi vào `truncated_input_count` trong meta.
4. **Kiểm tra `<unk>`:** BARTpho dùng từ điển rút gọn, ký tự ngoài từ điển thành `<unk>` và **bị xoá khi decode**. Đây có thể là một nguồn làm hỏng số liệu hoặc ký hiệu không do mô hình "sửa quá tay". Meta ghi `unk_line_count` và `unk_examples` (ký tự gây lỗi) để R3/R5 giải thích khi phân tích.
5. **dtype `auto`:** dùng bf16 nếu GPU hỗ trợ (Ampere trở lên), fp16 trên T4, fp32 trên CPU. (Kết quả kiểm tra fp16 xem mục 4.)
6. **Đầu ra:** `results/predictions/{vietnamese-correction-v2|vn-spell-correction-small}_vi_{light|heavy}.jsonl` với các trường `id, source, prediction`. Meta nằm ở `results/logs/{stem}.meta.json`. Chạy thử trên dev thì ghi vào `results/dev/...` như R4.

## 3. Lệnh chạy

Trên Colab/Kaggle hoặc GPU cá nhân, cách đơn giản nhất là mở `notebooks/r2_run_all.ipynb` và chạy từ trên xuống. Notebook gồm: unit test, chạy thử dev và chấm điểm, xem từng dòng, chạy full test, tổng hợp log. Lệnh tương đương:

```bash
# chạy thử trên dev
python src/run_seq2seq_vi.py --model bmd1905/vietnamese-correction-v2 --data data/vi_dev.jsonl \
    --out_dir results/dev/predictions --log_dir results/dev/logs
python src/run_seq2seq_vi.py --model nrl-ai/vn-spell-correction-small --data data/vi_dev.jsonl \
    --out_dir results/dev/predictions --log_dir results/dev/logs
for f in results/dev/predictions/vietnamese-correction-v2_vi_*.jsonl results/dev/predictions/vn-spell-correction-small_vi_*.jsonl; do
  python src/evaluate.py --pred "$f" --gold data/vi_dev.jsonl \
      --log_dir results/dev/logs --metrics_dir results/dev/metrics --summary results/dev/summary.csv
done

# chạy full (Tuần 2)
python src/run_seq2seq_vi.py --model bmd1905/vietnamese-correction-v2 --data data/vi_test.jsonl
python src/run_seq2seq_vi.py --model nrl-ai/vn-spell-correction-small --data data/vi_test.jsonl
```

## 4. Kết quả chạy thử (01/12/2026)

Môi trường: RTX 4060 8 GB, torch 2.7.1+cu118, transformers 5.6.2, Python 3.13. Hai checkpoint load bằng `AutoModelForSeq2SeqLM` mà không cần `trust_remote_code`, mỗi model mất khoảng 6 giây.

**Định dạng output:** đủ số dòng bằng input, đủ 3 trường `id, source, prediction`, 0 dòng rỗng, 0 dòng bị cắt cụt. `evaluate.py` của R5 chấm được ngay. Kết quả nằm ở `results/dev/{predictions,logs,metrics}` và đã gộp vào `results/dev/summary.csv`.

**fp16 và fp32** (mẫu 20 dòng `vi_test`, batch 8): output **giống hệt nhau 40/40 dòng** ở cả 2 model, không có NaN hay output rỗng. Vì vậy trên T4 giữ `--dtype auto` (tức fp16).

**Tốc độ** (RTX 4060, batch 8):

| Model | light (s/dòng) | heavy (s/dòng) |
|---|---|---|
| vietnamese-correction-v2 | 0,11 | 0,14 |
| vn-spell-correction-small | 0,06 | 0,09 |

Ước tính chạy full khoảng 1.000 dòng × 2 mức nhiễu: dưới 5 phút mỗi model trên RTX 4060. Trên T4 có thể chậm hơn 2–3 lần, tức khoảng 10–15 phút.

**Metric trên vi_dev** (chỉ 3 dòng mỗi mức nhiễu, **dùng để kiểm tra pipeline, không dùng làm kết luận**):

| Model | Nhiễu | CER | CER source | WER | WER source | Dòng tệ hơn |
|---|---|---|---|---|---|---|
| vietnamese-correction-v2 | light | 1,18% | 0,29% | 5,33% | 1,33% | 66,7% |
| vietnamese-correction-v2 | heavy | 7,35% | 7,94% | 28,0% | 29,3% | 0% |
| vn-spell-correction-small | light | 0,29% | 0,29% | 1,33% | 1,33% | 33,3% |
| vn-spell-correction-small | heavy | 6,18% | 7,94% | 21,3% | 29,3% | 33,3% |

**Quan sát định tính** (cần kiểm chứng lại trên tập test):
- `bmd1905` hay **thêm dấu câu**, ví dụ dấu chấm cuối dòng hoặc dấu phẩy trước "nếu", vào cả những dòng đã đúng. Vì dữ liệu là từng dòng bị cắt giữa câu, kiểu sửa quá tay này làm tăng tỷ lệ "dòng bị làm tệ hơn" (RQ2). Ví dụ: `...ước tính như` thành `...ước tính như.`
- `bmd1905` từng đổi "Thời gian" thành "thời gian" và thêm dấu phẩy giữa cụm "bất động sản, đầu tư", tức là có xu hướng viết lại câu.
- `nrl-ai` bảo thủ hơn: sửa đúng `chỉ phí` thành `chi phí`, `khỉ` thành `khi`, `còri` thành `còn`. Nhưng nó không xử lý được lỗi gộp từ quanh dấu câu (`trong;suốt.thời`), và có lúc sửa sai (`trong` thành `trồng`, `sếi` thành `nếu`).
- Cả hai đều không sửa được lỗi thay từ nặng như `điều đun` → `điều chỉnh`, hay `»` → `kể`.
- **`<unk>`:** trên mẫu `vi_test` heavy, 1/10 dòng chứa ký tự `ä` (Tesseract đọc nhầm trong "väý"). Ký tự này nằm ngoài từ điển BARTpho nên bị xoá khi decode. Cần theo dõi `unk_line_count` khi chạy full.
