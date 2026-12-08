# Bản nháp Báo cáo Tuần 3 — Phần R5 (Thuật ngữ & Hệ thống metric)

> **Lưu ý:** Toàn bộ số liệu trong bản nháp này lấy trực tiếp từ `results/summary.csv` (18 lượt chấm trên tập test chính thức: `vi_test` 1.000 dòng/mức nhiễu, `en_test` 500 dòng/mức nhiễu) và `data/terms.csv`; định nghĩa metric bám đúng mã nguồn `src/metrics.py` và quy trình chấm trong `src/evaluate.py`. Các bảng được sinh bằng script từ hai file trên và đã đối chiếu tự động từng ô. Phần 1 dùng cho `method.tex` (mục Metric), Phần 2 cho bảng tổng hợp trong `results.tex`; phần phân tích kết quả từng mô hình thuộc các mục của R2, R3, R4.

---

## Phần 1 — `method.tex`: Hệ thống đánh giá

### 1.1. Chuẩn hoá trước khi chấm

Trước khi tính bất kỳ metric nào, `prediction`, `source` và `target` đều đi qua cùng một hàm chuẩn hoá `normalize_text`:

1. Chuẩn hoá Unicode **NFC**, để một ký tự có dấu được dựng sẵn (`á`) và tổ hợp ký tự gốc + dấu rời (`a` + `U+0301`) được coi là như nhau. Điều này đặc biệt quan trọng với tiếng Việt vì đầu ra của Tesseract, của mô hình Seq2Seq và của LLM có thể dùng hai dạng mã hoá khác nhau cho cùng một chữ.
2. **Gộp khoảng trắng:** mọi chuỗi khoảng trắng (dấu cách, tab, xuống dòng) thành một dấu cách, bỏ khoảng trắng ở hai đầu dòng.

Chúng tôi **không** hạ chữ thường và **không** bỏ dấu câu. Trong báo cáo tài chính, chữ hoa (`VND`, `LNST`), dấu chấm/phẩy phân cách hàng nghìn và dấu ngoặc đều mang thông tin; một mô hình tự viết hoa đầu dòng hay thêm dấu chấm cuối câu phải bị tính là đã thay đổi văn bản. Ngoài bước chuẩn hoá này, không có bước hậu xử lý nào khác được áp dụng lên `prediction` khi chấm.

### 1.2. Từ điển thuật ngữ tài chính (`data/terms.csv`)

Để đo khả năng bảo toàn thuật ngữ (B3), chúng tôi xây dựng từ điển gồm các thuật ngữ hay gặp trong báo cáo tài chính doanh nghiệp Việt Nam. Nhóm **chỉ tiêu** tiếng Việt lấy theo tên các khoản mục chuẩn trên báo cáo tài chính lập theo Chuẩn mực Kế toán Việt Nam (VAS): bảng cân đối kế toán, báo cáo kết quả hoạt động kinh doanh và báo cáo lưu chuyển tiền tệ. Bản tiếng Anh dùng thuật ngữ tiếng Anh chuẩn tương ứng 1-1 với nhóm chỉ tiêu tiếng Việt. Ngoại lệ duy nhất là hai cách gọi `lợi nhuận chưa phân phối` và `lợi nhuận sau thuế chưa phân phối` cùng tương ứng với `retained earnings`, nên nhóm này có 33 mục VI và 32 mục EN. Danh sách được lập trước khi có bộ dữ liệu test chính thức và không thêm/bớt thuật ngữ nào dựa trên tập test. Hai nhóm còn lại là **viết tắt** (`LNST`, `HĐQT`, `EBITDA`, ...) và **đơn vị** tiền tệ/quy mô (`tỷ đồng`, `VND million`, ...). Mỗi dòng của file gồm 3 cột `term, lang, group`.

Số lượng thuật ngữ theo ngôn ngữ và nhóm (đếm trực tiếp từ `data/terms.csv`):

| Ngôn ngữ | chỉ tiêu | viết tắt | đơn vị | Tổng |
| --- | ---: | ---: | ---: | ---: |
| VI | 33 | 11 | 9 | 53 |
| EN | 32 | 11 | 9 | 52 |
| **Tổng** | **65** | **22** | **18** | **105** |

Ví dụ:
- **Tiếng Việt:** `lợi nhuận sau thuế chưa phân phối`, `tiền và các khoản tương đương tiền` (chỉ tiêu); `HĐQT`, `TNDN` (viết tắt); `tỷ đồng` (đơn vị).
- **Tiếng Anh:** `cash and cash equivalents`, `owners' equity` (chỉ tiêu); `EBITDA`, `NPL` (viết tắt); `VND million` (đơn vị).

Từ điển cố ý chứa các cặp thuật ngữ lồng nhau như `lợi nhuận sau thuế` ⊂ `lợi nhuận sau thuế chưa phân phối` và `VND` ⊂ `VND million`. Vì vậy quy tắc khớp ở mục 1.3 ưu tiên cụm dài nhất, để một lần xuất hiện không bị đếm hai lần.

### 1.3. Định nghĩa các metric

**Ký hiệu.** Một tập chấm (một ngôn ngữ × một mức nhiễu) gồm $N$ dòng; dòng $i$ có $s_i$ (`source`, đầu ra OCR), $p_i$ (`prediction`, đầu ra mô hình) và $t_i$ (`target`, ground truth), tất cả đã qua `normalize_text`. Ký hiệu $\mathrm{ED}(a, b)$ là khoảng cách chỉnh sửa Levenshtein (số phép thay, xoá, chèn) và $|t|$ là độ dài của $t$. Mọi metric được tính riêng cho từng ngôn ngữ và từng mức nhiễu.

#### (1) CER và WER (mức corpus)

Tính bằng thư viện `jiwer` (phiên bản 4.0.0) theo cách **gộp toàn tập**: tổng số phép sửa chia tổng độ dài `target`, không lấy trung bình CER từng dòng. Nhờ vậy, các dòng ngắn không chiếm trọng số quá lớn.

$$
\mathrm{CER} = \frac{\sum_{i=1}^{N} \mathrm{ED}_{\text{ký tự}}(p_i, t_i)}{\sum_{i=1}^{N} |t_i|_{\text{ký tự}}},
\qquad
\mathrm{WER} = \frac{\sum_{i=1}^{N} \mathrm{ED}_{\text{từ}}(p_i, t_i)}{\sum_{i=1}^{N} |t_i|_{\text{từ}}}
$$

- Ở CER, dấu cách cũng là một ký tự, nên lỗi tách/gộp từ (`TACH`) được tính.
- Ở WER, "từ" là chuỗi giữa hai khoảng trắng. Với tiếng Việt, mỗi đơn vị như vậy là **một âm tiết**, nên WER tiếng Việt thực chất là tỷ lệ lỗi âm tiết. Dấu câu dính liền vào từ, nên `thuần,` và `thuần` là hai từ khác nhau.
- Với mỗi tập, chúng tôi báo thêm $\mathrm{CER}_{\text{source}}$ và $\mathrm{WER}_{\text{source}}$, tức thay $p_i$ bằng $s_i$; đây chính là kết quả của baseline "không sửa".

*Vì sao cần:* CER phản ánh trực tiếp mức sai ở từng ký tự, phù hợp với lỗi OCR vốn xảy ra ở mức ký tự (nhầm `0/O`, mất dấu). WER cho biết bao nhiêu từ/âm tiết người đọc sẽ gặp sai, gần với trải nghiệm khi đọc báo cáo.

#### (2) Mức cải thiện tương đối

$$
\Delta_{\mathrm{CER}} = \frac{\mathrm{CER}_{\text{source}} - \mathrm{CER}}{\mathrm{CER}_{\text{source}}}
$$

Hai CER đều là CER mức corpus của cả tập. $\Delta_{\mathrm{CER}} > 0$ nghĩa là mô hình giảm lỗi so với OCR gốc, $\Delta_{\mathrm{CER}} < 0$ nghĩa là mô hình làm văn bản tệ hơn; để trống nếu $\mathrm{CER}_{\text{source}} = 0$.

*Vì sao cần:* tập `light` và `heavy` có mức lỗi gốc rất khác nhau. Quy về tỷ lệ so với chính đầu vào OCR giúp trả lời câu hỏi "mô hình sửa được bao nhiêu phần lỗi vốn có" (RQ1).

#### (3) Tỷ lệ dòng bị làm tệ hơn (`Worse`)

$$
\mathrm{Worse} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\left[\mathrm{CER}(p_i, t_i) > \mathrm{CER}(s_i, t_i)\right]
$$

Trong đó $\mathrm{CER}(\cdot, t_i)$ là CER của riêng dòng $i$. Phép so sánh là **lớn hơn nghiêm ngặt**: dòng giữ nguyên mức lỗi không bị tính.

*Vì sao cần:* đây là chỉ số "sửa quá tay" chính (RQ2). CER trung bình có thể giảm nhẹ trong khi hàng trăm dòng bị viết lại sai. Với văn bản tài chính, người dùng cần biết mô hình có an toàn để chạy trên mọi dòng hay không, chứ không chỉ biết mô hình tốt trung bình.

#### (4) Tỷ lệ làm hỏng dòng đúng (`CleanBad`)

$$
\mathcal{C} = \{\, i : s_i = t_i \,\},
\qquad
\mathrm{CleanBad} = \frac{|\{\, i \in \mathcal{C} : p_i \neq t_i \,\}|}{|\mathcal{C}|}
$$

Đây là tỷ lệ dòng OCR **vốn đã đúng hoàn toàn** bị mô hình sửa thành sai, tính trên đúng các dòng đó; để trống nếu $\mathcal{C} = \varnothing$. Số dòng sạch $|\mathcal{C}|$ được ghi ở cột `n_clean_lines`: 556 (VI `light`), 68 (VI `heavy`), 423 (EN `light`), 36 (EN `heavy`).

*Vì sao cần:* ở mức nhiễu nhẹ, phần lớn dòng đã sạch. Một hệ thống hậu xử lý triển khai thực tế phải để nguyên những dòng này; `CleanBad` đo trực tiếp rủi ro mô hình "phá" văn bản đúng (ví dụ tự viết hoa đầu dòng, thêm dấu chấm cuối dòng).

#### (5) Bảo toàn số liệu

Gọi $\mathrm{Num}(x)$ là **tập** các chuỗi số trong $x$, lấy bằng biểu thức chính quy `\d+(?:[.,]\d+)*%?` (chữ số, có thể có dấu chấm/phẩy phân cách và `%` ở cuối). Ví dụ `"Doanh thu 1.250.000 triệu, tăng 15% so với 2024."` cho tập `{1.250.000, 15%, 2024}`. Chỉ xét các dòng có cờ `has_number` **và** `target` chứa ít nhất một số:

$$
\mathcal{H} = \{\, i : \texttt{has\_number}_i \wedge \mathrm{Num}(t_i) \neq \varnothing \,\},
\qquad
\mathrm{NumPres} = \frac{|\{\, i \in \mathcal{H} : \mathrm{Num}(p_i) = \mathrm{Num}(t_i) \,\}|}{|\mathcal{H}|}
$$

Ngoài tỷ lệ, chúng tôi đếm **số dòng mà mô hình đổi một số vốn đã đúng trong `source`**:

$$
\mathrm{Broken} = \left|\{\, i \in \mathcal{H} : \left(\mathrm{Num}(s_i) \cap \mathrm{Num}(t_i)\right) \not\subseteq \mathrm{Num}(p_i) \,\}\right|
$$

$|\mathcal{H}| = 200$ dòng ở `vi_test` và 138 dòng ở `en_test` (mỗi mức nhiễu).

*Vì sao cần:* trong báo cáo tài chính, một chữ số sai (`1.250.000` → `1.256.000`) nguy hiểm hơn nhiều so với một lỗi chính tả, vì nó đổi nghĩa của số liệu mà người đọc khó phát hiện. `NumPres` đo khả năng khôi phục số đúng; `Broken` đo rủi ro mô hình "ảo giác" ra số sai từ một số vốn đúng (RQ2, RQ4).

#### (6) Bảo toàn thuật ngữ

Với từ điển $\mathcal{T}$ của đúng ngôn ngữ đang chấm, gọi $c_k(x)$ là số lần thuật ngữ $k$ xuất hiện trong $x$:

$$
\mathrm{TermPres} = \frac{\sum_{i=1}^{N} \sum_{k \in \mathcal{T}} \min\left(c_k(t_i),\, c_k(p_i)\right)}{\sum_{i=1}^{N} \sum_{k \in \mathcal{T}} c_k(t_i)}
$$

Mẫu số là tổng số lượt thuật ngữ xuất hiện trong `target`: 181 lượt ở `vi_test` và 76 lượt ở `en_test` (mỗi mức nhiễu). Phép đếm $c_k(x)$ theo các quy tắc sau:

- **Khớp trọn từ:** ký tự liền trước và liền sau đoạn khớp không được là chữ/số (lớp `\w` của Unicode), nên `VND` không khớp bên trong `VNDX`.
- **Ưu tiên cụm dài nhất, không chồng lấn:** xét thuật ngữ theo độ dài giảm dần; đoạn văn bản đã được một thuật ngữ khớp thì không được khớp lại bởi thuật ngữ ngắn hơn. Ví dụ `"Lợi nhuận sau thuế đạt 10 tỷ VND"` cho `{lợi nhuận sau thuế: 1, VND: 1}`, không đếm thêm `lợi nhuận`.
- **Hoa/thường:** thuật ngữ nhóm *viết tắt* và thuật ngữ viết toàn chữ hoa (vd `VND`, `USD` trong nhóm đơn vị) được khớp **phân biệt hoa thường**; các thuật ngữ còn lại khớp không phân biệt (so sánh sau `casefold`), để `Doanh thu thuần` ở đầu dòng vẫn được tính.
- **Dấu nháy:** các dấu `’`, `‘` và `'` được coi là cùng một ký tự, cả trong văn bản lẫn trong thuật ngữ, nên `owners’ equity` trong PDF khớp với `owners' equity` trong từ điển.

*Vì sao cần:* thuật ngữ kế toán là các cụm cố định, có nghĩa pháp lý. Một mô hình viết lại `vốn chủ sở hữu` thành từ đồng nghĩa hoặc sửa `LNST` thành `LNTT` làm sai nội dung báo cáo dù CER chỉ tăng nhẹ.

#### (7) Tỷ lệ lỗi dấu (chỉ tiếng Việt)

Với mỗi dòng, tách $t_i$ và $p_i$ thành dãy âm tiết: tách theo khoảng trắng, bỏ dấu câu ở hai đầu token, chỉ giữ token có chữ cái. Mỗi âm tiết $a$ có **chữ gốc** $\beta(a)$: đổi `đ`→`d`, `Đ`→`D`, bỏ mọi dấu thanh và dấu phụ (NFD rồi bỏ các ký tự loại `Mn`), hạ chữ thường. Hai dãy chữ gốc được căn bằng `difflib.SequenceMatcher` (`autojunk=False`). Chỉ các cặp âm tiết nằm trong khối khớp (`equal`), tức có cùng chữ gốc, mới được đưa vào tập cặp $\mathcal{P}$:

$$
\mathrm{DER} = \frac{|\{\, (a, b) \in \mathcal{P} : \mathrm{lower}(a) \neq \mathrm{lower}(b) \,\}|}{|\mathcal{P}|}
$$

Như vậy một cặp bị tính lỗi khi cùng chữ gốc nhưng khác dấu; khác hoa/thường không tính. Vì `đ` → `d` được coi là bỏ dấu phụ, cặp `đồng`/`dong` là **lỗi dấu**, nhất quán với định nghĩa nhãn `DAU` ở B4. $|\mathcal{P}|$ được ghi ở cột `n_diacritic_pairs` (từ 12.942 đến 16.407 cặp tuỳ tập và mô hình).

*Vì sao cần:* lỗi dấu là lỗi OCR đặc thù của tiếng Việt (RQ3). Trong văn bản tài chính, mất dấu có thể đổi nghĩa (`lãi`/`lại`, `nợ`/`nở`) mà CER chỉ ghi nhận như một lỗi ký tự bình thường.

#### (8) Tỷ lệ sửa đúng theo loại lỗi

Trên các dòng có nhãn `error_types` (100 dòng QA ở B4, sau khi chốt đồng thuận), gọi $E_i$ là tập nhãn của dòng $i$. Với mỗi nhãn $L \in \{\texttt{DAU}, \texttt{KT}, \texttt{SO}, \texttt{TACH}, \texttt{MAT}\}$:

$$
\mathrm{Fix}_L = \frac{|\{\, i : L \in E_i \wedge p_i = t_i \,\}|}{|\{\, i : L \in E_i \,\}|}
$$

Một dòng chỉ được tính là "sửa đúng" khi `prediction` trùng hoàn toàn `target`. Một dòng mang nhiều nhãn được tính vào mẫu số của từng nhãn. Mẫu số được ghi ở các cột `n_DAU` ... `n_MAT`; để trống nếu mẫu số bằng 0.

*Vì sao cần:* các metric tổng hợp không cho biết mô hình mạnh/yếu ở loại lỗi nào. Tách theo nhãn cho phép so sánh, chẳng hạn, khả năng phục hồi dấu (`DAU`) với khả năng sửa số (`SO`), phục vụ phân tích lỗi ở RQ3.

### 1.4. Quy trình chấm tự động (`src/evaluate.py`)

1. **Đầu vào:** mỗi file `results/predictions/{model}_{lang}_{noise}.jsonl` (các trường `id`, `source`, `prediction`) được ghép với gold `data/{lang}_test.jsonl`, chỉ lấy các dòng đúng mức nhiễu của file.
2. **Kiểm tra trước khi chấm:** dừng với thông báo lỗi nêu rõ `id` liên quan nếu gặp một trong các trường hợp sau:
   - thiếu trường hoặc sai kiểu (`prediction` rỗng vẫn hợp lệ);
   - thiếu `id` so với gold, `id` bị trùng, hoặc có `id` không thuộc gold;
   - `source` trong file predictions khác `source` của gold sau chuẩn hoá. Trường hợp này cho thấy mô hình đã chạy trên một bản dữ liệu cũ.

   Dòng thiếu **không** bao giờ được thay bằng `source`, để không làm đẹp kết quả một cách âm thầm.
3. **Đầu ra:**
   - `results/metrics/{model}_{lang}_{noise}.json` lưu mọi metric ở **thang tỷ lệ** $[0, 1]$, kèm các mẫu số (`n_clean_lines`, `n_number_lines`, `n_term_occurrences`, `n_diacritic_pairs`, `n_DAU` ... `n_MAT`) và mã băm SHA-256 của file gold. File không ghi thời gian chạy, nên chạy lại trên cùng đầu vào cho ra file giống hệt từng byte.
   - `results/summary.csv` được dựng lại từ toàn bộ file JSON, ở **thang phần trăm** (cột hậu tố `_pct`), làm tròn 4 chữ số thập phân. Bảng trong báo cáo làm tròn tiếp còn 2 chữ số.
4. **Khi nào để trống (NaN → ô trống trong `summary.csv`, "—" trong báo cáo):**
   - mức cải thiện khi $\mathrm{CER}_{\text{source}} = 0$;
   - `CleanBad` khi không có dòng sạch;
   - bảo toàn số liệu khi $\mathcal{H} = \varnothing$;
   - bảo toàn thuật ngữ khi `target` không chứa thuật ngữ nào;
   - lỗi dấu với mọi tập tiếng Anh (metric chỉ áp dụng cho tiếng Việt) hoặc khi $\mathcal{P} = \varnothing$;
   - $\mathrm{Fix}_L$ khi không có dòng nào mang nhãn $L$.

   Ô trống nghĩa là "không xác định", **không** phải 0.
5. **Kiểm thử:** `tests/test_metrics.py` (41 test) kiểm tra từng metric trên các ví dụ nhỏ tính tay. Các test bao gồm yêu cầu của C5: `prediction = target` cho CER = 0 và bảo toàn 100%; đổi một chữ số thì bảo toàn số liệu bắt được. `tests/test_evaluate.py` (16 test) kiểm tra các trường hợp đầu vào sai và tính tất định của file đầu ra. Ngoài ra, trên cả 4 tập test, baseline "không sửa" cho đúng $\mathrm{CER} = \mathrm{CER}_{\text{source}}$, `Worse` = `CleanBad` = 0 và `Số bị hỏng` = 0, khớp với định nghĩa.

### 1.5. Giới hạn của hệ thống metric

1. **Bảo toàn số liệu so theo tập:**
   - Phép so bỏ qua số lần lặp và thứ tự. Một dòng `2023 ... 2024` bị đảo thành `2024 ... 2023` vẫn được tính là bảo toàn; một số xuất hiện hai lần mà mô hình làm mất một lần cũng không bị phát hiện.
   - Chỉ xét các dòng có `has_number`, nên một mô hình chèn số vào dòng vốn không có số không bị phạt ở metric này (vẫn bị phạt ở CER).
2. **Regex số không bắt dấu âm:** biểu thức chỉ lấy phần chữ số, nên `-1.234` và cách ghi số âm kiểu kế toán `(1.234)` đều cho ra `1.234`. Mô hình làm mất dấu trừ hoặc mất cặp ngoặc, tức đổi dấu của số liệu, sẽ **không** bị metric này phát hiện. Ngoài ra, một ký tự bị OCR nhầm giữa chuỗi số làm regex cắt số thành nhiều mảnh (`1.25O.000` → `{1.25, 000}`). Điều này vẫn đúng là "không bảo toàn", nhưng số mảnh không phản ánh mức nghiêm trọng.
3. **Từ điển nhỏ:** chỉ khoảng 50 mục mỗi ngôn ngữ (53 VI, 52 EN). Mẫu số chỉ là 181 lượt (VI) và 76 lượt (EN) mỗi tập, nên một lượt thuật ngữ tương ứng 0,55 điểm % ở VI và 1,32 điểm % ở EN.
   - Metric chỉ kiểm tra thuật ngữ **có trong `target`** còn xuất hiện trong `prediction` trên cùng dòng, không kiểm tra vị trí và không phạt thuật ngữ bị chèn thừa.
   - Quy tắc phân biệt hoa thường cho viết tắt có thể quá chặt nếu `target` tự viết khác chuẩn.
4. **Lỗi dấu chỉ xét cặp âm tiết căn được:**
   - Âm tiết bị sai cả chữ gốc (lỗi `KT`, `MAT`, `TACH`) bị loại khỏi mẫu số. Mẫu số vì thế khác nhau giữa các mô hình: ở `vi_test` `heavy` dao động từ 12.942 (baseline) đến 13.953 cặp.
   - Một mô hình xoá hẳn âm tiết khó đọc sẽ "tránh" được lỗi dấu ở âm tiết đó. Vì vậy DER cần đọc cùng CER/WER, không thay thế cho chúng.
5. **Mức cải thiện tương đối phóng đại khi $\mathrm{CER}_{\text{source}}$ rất nhỏ.** Ở `en_light`, $\mathrm{CER}_{\text{source}}$ chỉ là 0,26%. CoEdIT-Large tăng CER lên 3,84%, tức chỉ thêm khoảng 3,58 điểm %, nhưng mức cải thiện tương đối là **-1.358,18%**; Qwen3.5-2B `strict` ở cùng tập là -840,91%. Khi so sánh giữa các tập có mức nhiễu khác nhau, cần đọc kèm CER tuyệt đối.
6. **Tỷ lệ sửa theo loại lỗi dựa trên rất ít dòng.** Chỉ các dòng QA có ít nhất một nhãn mới đóng góp: 13 dòng (`vi_light`), 29 dòng (`vi_heavy`), 4 dòng (`en_light`), 19 dòng (`en_heavy`), đếm từ `data/{lang}_test.jsonl`. Cỡ mẫu theo nhãn trong `results/summary.csv` như sau:

   | Tập | `n_DAU` | `n_KT` | `n_SO` | `n_TACH` | `n_MAT` |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | VI `light` | 5 | 9 | 0 | 0 | 2 |
   | VI `heavy` | 22 | 27 | 9 | 13 | 21 |
   | EN `light` | 0 | 4 | 0 | 0 | 0 |
   | EN `heavy` | 0 | 18 | 3 | 10 | 17 |

   Với $n = 5$, mỗi dòng tương ứng 20 điểm %; với $n = 4$ là 25 điểm %. Các cột `fix_*` chỉ nên dùng để minh hoạ xu hướng, không dùng để kết luận chênh lệch giữa mô hình. Thêm vào đó, tiêu chí "sửa đúng" là trùng **toàn dòng**: một dòng mang `DAU` + `KT` mà mô hình phục hồi hết dấu nhưng còn sót một lỗi ký tự vẫn tính là chưa sửa cho cả hai nhãn.
7. **WER tiếng Việt theo âm tiết và nhạy với dấu câu:** vì không bỏ dấu câu, một dấu phẩy dính vào âm tiết làm cả âm tiết bị tính sai. Đây là lựa chọn có chủ đích (xem 1.1), nhưng làm WER cao hơn so với các công trình có chuẩn hoá dấu câu.

---

## Phần 2 — `results.tex`: Bảng tổng hợp

> Số liệu lấy trực tiếp từ `results/summary.csv` (18 dòng = 18 cặp mô hình × tập), làm tròn 2 chữ số thập phân. "—" là ô trống trong `summary.csv` (metric không xác định, xem mục 1.4). `Số bị hỏng` là số dòng (không phải %). `Worse` = tỷ lệ dòng bị làm tệ hơn; `CleanBad` = tỷ lệ làm hỏng dòng đúng.

### 2.1. Bảng tổng hợp toàn bộ kết quả trên tập test

| Mô hình | Ngôn ngữ | Nhiễu | CER (%) | WER (%) | Mức cải thiện (%) | Worse (%) | CleanBad (%) | Bảo toàn số (%) | Số bị hỏng | Bảo toàn thuật ngữ (%) | Lỗi dấu (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (không sửa) | VI | light | 1,31 | 5,59 | 0,00 | 0,00 | 0,00 | 88,00 | 0 | 85,64 | 1,19 |
| vietnamese-correction-v2 | VI | light | 2,54 | 8,62 | -94,33 | 61,10 | 72,66 | 88,00 | 0 | 90,06 | 0,90 |
| vn-spell-correction-small | VI | light | 1,51 | 4,62 | -15,51 | 15,20 | 9,89 | 88,50 | 6 | 90,06 | 0,76 |
| Qwen3.5-2B `basic` | VI | light | 3,10 | 5,79 | -136,88 | 27,20 | 26,62 | 90,50 | 3 | 92,82 | 0,84 |
| Qwen3.5-2B `strict` | VI | light | 3,01 | 5,68 | -130,52 | 24,60 | 21,58 | 89,50 | 6 | 91,71 | 0,85 |
| Baseline (không sửa) | VI | heavy | 11,51 | 38,37 | 0,00 | 0,00 | 0,00 | 51,00 | 0 | 51,93 | 14,74 |
| vietnamese-correction-v2 | VI | heavy | 11,57 | 33,39 | -0,52 | 39,10 | 80,88 | 50,00 | 2 | 61,88 | 10,06 |
| vn-spell-correction-small | VI | heavy | 10,91 | 31,06 | 5,16 | 24,20 | 10,29 | 50,50 | 4 | 56,91 | 7,59 |
| Qwen3.5-2B `basic` | VI | heavy | 16,35 | 31,56 | -42,03 | 38,00 | 19,12 | 54,00 | 7 | 64,64 | 6,51 |
| Qwen3.5-2B `strict` | VI | heavy | 14,97 | 30,38 | -30,06 | 36,50 | 14,71 | 54,00 | 7 | 63,54 | 6,79 |
| Baseline (không sửa) | EN | light | 0,26 | 1,71 | 0,00 | 0,00 | 0,00 | 98,55 | 0 | 100,00 | — |
| CoEdIT-Large | EN | light | 3,84 | 10,10 | -1.358,18 | 61,00 | 63,36 | 98,55 | 0 | 97,37 | — |
| Qwen3.5-2B `basic` | EN | light | 1,37 | 3,17 | -419,09 | 17,00 | 16,55 | 97,83 | 2 | 100,00 | — |
| Qwen3.5-2B `strict` | EN | light | 2,48 | 4,37 | -840,91 | 19,00 | 17,97 | 98,55 | 1 | 97,37 | — |
| Baseline (không sửa) | EN | heavy | 9,19 | 38,05 | 0,00 | 0,00 | 0,00 | 68,12 | 0 | 65,79 | — |
| CoEdIT-Large | EN | heavy | 10,71 | 35,24 | -16,48 | 43,00 | 50,00 | 68,12 | 0 | 72,37 | — |
| Qwen3.5-2B `basic` | EN | heavy | 8,42 | 19,95 | 8,40 | 17,60 | 22,22 | 69,57 | 3 | 85,53 | — |
| Qwen3.5-2B `strict` | EN | heavy | 8,59 | 20,43 | 6,57 | 19,00 | 27,78 | 69,57 | 2 | 85,53 | — |

Mẫu số của từng metric giống nhau với mọi mô hình trên cùng một tập, trừ lỗi dấu:

| Tập | Số dòng | Dòng sạch (`CleanBad`) | Dòng có số (`Bảo toàn số`) | Lượt thuật ngữ |
| --- | ---: | ---: | ---: | ---: |
| VI `light` | 1.000 | 556 | 200 | 181 |
| VI `heavy` | 1.000 | 68 | 200 | 181 |
| EN `light` | 500 | 423 | 138 | 76 |
| EN `heavy` | 500 | 36 | 138 | 76 |

### 2.2. Tỷ lệ sửa đúng theo loại lỗi (`fix_*_pct`)

Mỗi ô ghi $\mathrm{Fix}_L$ (%) kèm cỡ mẫu `n_L` là số dòng mang nhãn đó trên tập tương ứng. "—" nghĩa là không có dòng nào mang nhãn ($n = 0$). Xem giới hạn về cỡ mẫu ở mục 1.5 (6) trước khi diễn giải.

| Mô hình | Ngôn ngữ | Nhiễu | `DAU` (%) | `KT` (%) | `SO` (%) | `TACH` (%) | `MAT` (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (không sửa) | VI | light | 0,00 (n=5) | 0,00 (n=9) | — | — | 0,00 (n=2) |
| vietnamese-correction-v2 | VI | light | 0,00 (n=5) | 0,00 (n=9) | — | — | 0,00 (n=2) |
| vn-spell-correction-small | VI | light | 60,00 (n=5) | 0,00 (n=9) | — | — | 0,00 (n=2) |
| Qwen3.5-2B `basic` | VI | light | 40,00 (n=5) | 11,11 (n=9) | — | — | 0,00 (n=2) |
| Qwen3.5-2B `strict` | VI | light | 40,00 (n=5) | 11,11 (n=9) | — | — | 0,00 (n=2) |
| Baseline (không sửa) | VI | heavy | 0,00 (n=22) | 0,00 (n=27) | 0,00 (n=9) | 0,00 (n=13) | 0,00 (n=21) |
| vietnamese-correction-v2 | VI | heavy | 4,55 (n=22) | 3,70 (n=27) | 0,00 (n=9) | 7,69 (n=13) | 4,76 (n=21) |
| vn-spell-correction-small | VI | heavy | 0,00 (n=22) | 0,00 (n=27) | 0,00 (n=9) | 0,00 (n=13) | 0,00 (n=21) |
| Qwen3.5-2B `basic` | VI | heavy | 9,09 (n=22) | 3,70 (n=27) | 0,00 (n=9) | 7,69 (n=13) | 0,00 (n=21) |
| Qwen3.5-2B `strict` | VI | heavy | 9,09 (n=22) | 3,70 (n=27) | 0,00 (n=9) | 7,69 (n=13) | 0,00 (n=21) |
| Baseline (không sửa) | EN | light | — | 0,00 (n=4) | — | — | — |
| CoEdIT-Large | EN | light | — | 0,00 (n=4) | — | — | — |
| Qwen3.5-2B `basic` | EN | light | — | 0,00 (n=4) | — | — | — |
| Qwen3.5-2B `strict` | EN | light | — | 0,00 (n=4) | — | — | — |
| Baseline (không sửa) | EN | heavy | — | 0,00 (n=18) | 0,00 (n=3) | 0,00 (n=10) | 0,00 (n=17) |
| CoEdIT-Large | EN | heavy | — | 0,00 (n=18) | 0,00 (n=3) | 0,00 (n=10) | 0,00 (n=17) |
| Qwen3.5-2B `basic` | EN | heavy | — | 22,22 (n=18) | 0,00 (n=3) | 40,00 (n=10) | 23,53 (n=17) |
| Qwen3.5-2B `strict` | EN | heavy | — | 16,67 (n=18) | 0,00 (n=3) | 30,00 (n=10) | 17,65 (n=17) |

Baseline "không sửa" luôn có $\mathrm{Fix}_L = 0$, vì mọi dòng mang nhãn lỗi đều có `source` ≠ `target`; đây là kiểm tra nhất quán của quy trình gắn nhãn và chấm.
