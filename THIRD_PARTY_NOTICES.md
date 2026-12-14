# Thông báo bên thứ ba

Giấy phép MIT trong [LICENSE](LICENSE) áp dụng cho phần mã do Nhóm 09 phát triển. Mô hình, thư viện và mã kế thừa dưới đây có điều khoản riêng.

## Mô hình và thư viện

Giấy phép được đối chiếu ngày 15/12/2026 với model card trên Hugging Face và metadata của gói đã cài. Trọng số OCR (PP-OCR của RapidOCR, `vgg_transformer` của VietOCR) theo điều khoản của dự án gốc.

| Thành phần | Vai trò | Giấy phép | Nguồn xác minh |
|---|---|---|---|
| `google/byt5-base`, `google/byt5-small` | Mô hình nền seq2seq, phục hồi dấu, DSC | Apache-2.0 | Model card trên Hugging Face |
| `duc130406cp/fin-ocrfix-byt5-base` | Checkpoint ứng dụng (fine-tune từ ByT5-base) | Apache-2.0 | Model card của nhóm |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B` | LLM cỡ nhỏ, baseline zero-shot | Apache-2.0 | Model card trên Hugging Face |
| `facebook/mbart-large-50` | Đối chứng seq2seq | MIT | Model card trên Hugging Face |
| `grammarly/coedit-large` | Baseline ngữ pháp tiếng Anh | CC-BY-NC-4.0 (phi thương mại) | Model card trên Hugging Face |
| `bmd1905/vietnamese-correction-v2` | Baseline sửa lỗi tiếng Việt | Apache-2.0 | Model card trên Hugging Face |
| `nrl-ai/vn-spell-correction-small` | Baseline sửa lỗi tiếng Việt | Apache-2.0 | Model card trên Hugging Face |
| VietOCR (mã suy luận chép trong `src/ocr_engines.py`) | Nhận dạng dòng tiếng Việt | Apache-2.0 | Thông báo SPDX trong mã nguồn, github.com/pbcquoc/vietocr |
| RapidOCR | Tách dòng, OCR tiếng Anh | Apache-2.0 | Metadata gói Python |
| Tesseract, pytesseract | OCR sinh dữ liệu, dự phòng | Apache-2.0 | Metadata gói Python, github.com/tesseract-ocr/tesseract |
| PyMuPDF | Render PDF | AGPL-3.0 hoặc giấy phép thương mại Artifex | Metadata gói Python |
| ONNX Runtime | Suy luận RapidOCR | MIT | Metadata gói Python |
| FastAPI | API ứng dụng | MIT | Metadata gói Python |
| Next.js | Giao diện web | MIT | `demo/web/node_modules/next/license.md` |
| Transformers, PEFT, Hugging Face Hub, safetensors | Nạp, huấn luyện và suy luận mô hình | Apache-2.0 | Metadata gói Python |
| PyTorch | Tensor, CUDA, huấn luyện | BSD-3-Clause | Metadata gói Python |

## Ghi nhận VietOCR

Nguồn mã: [pbcquoc/vietocr](https://github.com/pbcquoc/vietocr). Thông báo trong `src/ocr_engines.py` ghi Apache-2.0 và các thay đổi: tách phần suy luận tối thiểu, giải mã greedy theo batch và bổ sung xác suất ký tự. Giữ thông báo này khi phân phối lại phần mã kế thừa.

## Dữ liệu

Dữ liệu có nguồn từ báo cáo tài chính công khai của doanh nghiệp, được sử dụng cho nghiên cứu và giáo dục. Nguồn báo cáo được ghi trong `data/sources.csv` và các tệp `data/v2/sources_*.csv`. Công khai truy cập không đồng nghĩa với chuyển giao bản quyền; MIT của mã nguồn không cấp phép lại báo cáo hoặc dữ liệu trích xuất.

Dữ liệu huấn luyện được tải từ [duc130406cp/fin-ocrfix-data](https://huggingface.co/datasets/duc130406cp/fin-ocrfix-data) bằng `python tools/download_data.py`. Kho dataset chỉ phục vụ nghiên cứu và học tập, theo cùng điều kiện với báo cáo nguồn.
