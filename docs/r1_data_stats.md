# R1 · Thống kê mô tả bộ dữ liệu chính thức

Tổng cộng **1,600 dòng gốc** (**3,200 bản ghi** gồm `light` và `heavy`) từ **10 doanh nghiệp** niêm yết năm 2024 (VI + EN).

## 1. Thống kê theo tập, ngôn ngữ và mức nhiễu

| Ngôn ngữ | Tập | Nhiễu | Số dòng | Có số | Khớp target | Rỗng | Từ TB | Ký tự TB | Thuật ngữ (lượt) | CER OCR | WER OCR | Lỗi dấu OCR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VI | `dev` | `light` | 50 | 10 (20.00%) | 29 (58.00%) | 0 | 17.4 | 76.9 | 8 | 1.20% | 5.07% | 1.23% |
| VI | `dev` | `heavy` | 50 | 10 (20.00%) | 2 (4.00%) | 0 | 17.4 | 76.9 | 8 | 10.43% | 35.71% | 14.35% |
| VI | `test` | `light` | 1000 | 200 (20.00%) | 556 (55.60%) | 0 | 17.2 | 77.0 | 181 | 1.31% | 5.59% | 1.19% |
| VI | `test` | `heavy` | 1000 | 200 (20.00%) | 68 (6.80%) | 3 | 17.2 | 77.0 | 181 | 11.51% | 38.37% | 14.74% |
| EN | `dev` | `light` | 50 | 10 (20.00%) | 40 (80.00%) | 0 | 14.6 | 91.9 | 7 | 0.28% | 1.79% | — |
| EN | `dev` | `heavy` | 50 | 10 (20.00%) | 1 (2.00%) | 1 | 14.6 | 91.9 | 7 | 10.10% | 39.15% | — |
| EN | `test` | `light` | 500 | 138 (27.60%) | 423 (84.60%) | 0 | 13.0 | 83.4 | 76 | 0.26% | 1.71% | — |
| EN | `test` | `heavy` | 500 | 138 (27.60%) | 36 (7.20%) | 1 | 13.0 | 83.4 | 76 | 9.19% | 38.05% | — |

## 2. Phân bố và CER OCR thô theo 10 doanh nghiệp (tập test)

| Mã | Doanh nghiệp | VI dev | VI test | EN dev | EN test | Tổng | VI light CER | VI heavy CER | EN light CER | EN heavy CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DHG** | Công ty Cổ phần Dược Hậu Giang | 10 | 200 | 10 | 100 | 320 | 4.37% | 18.20% | 0.28% | 13.64% |
| **FPT** | Công ty Cổ phần FPT | 8 | 202 | 8 | 100 | 318 | 0.41% | 2.23% | 0.21% | 2.54% |
| **GMD** | Công ty Cổ phần Gemadept | 10 | 200 | 10 | 100 | 320 | 0.98% | 11.69% | 0.41% | 9.64% |
| **HPG** | Công ty Cổ phần Tập đoàn Hòa Phát | 16 | 200 | 14 | 100 | 330 | 0.35% | 4.24% | 0.18% | 4.92% |
| **IMP** | Công ty Cổ phần Dược phẩm Imexpharm | 10 | 200 | 10 | 100 | 320 | 0.52% | 8.38% | 0.19% | 4.53% |
| **PNJ** | Công ty Cổ phần Vàng bạc Đá quý Phú Nhuận | 8 | 202 | 10 | 100 | 320 | 0.44% | 15.22% | 0.18% | 15.11% |
| **REE** | Công ty Cổ phần Cơ Điện Lạnh | 8 | 202 | 10 | 100 | 320 | 0.99% | 11.24% | 0.28% | 9.33% |
| **SAB** | Tổng Công ty Cổ phần Bia – Rượu – Nước giải khát Sài Gòn | 10 | 192 | 8 | 100 | 310 | 2.04% | 12.89% | 0.09% | 8.24% |
| **SSI** | Công ty Cổ phần Chứng khoán SSI | 10 | 202 | 10 | 100 | 322 | 2.27% | 15.31% | 0.64% | 9.70% |
| **VCB** | Ngân hàng TMCP Ngoại thương Việt Nam | 10 | 200 | 10 | 100 | 320 | 0.61% | 16.57% | 0.18% | 14.87% |
