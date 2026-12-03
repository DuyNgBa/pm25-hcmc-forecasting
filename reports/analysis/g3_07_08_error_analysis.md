# G3-07, G3-08. Phân tích lỗi (TV2 – Minh Trí)

Sinh bởi `python -m src.analysis.error_analysis`. Dữ liệu `v1.0`, tập **test** (03–06/2022), cấu hình chính của mỗi mô hình (S0, ablation c, 100% train), độ đo tính trên từng seed rồi lấy TB ± độ lệch chuẩn. Mọi mô hình dùng chung tập (trạm, gốc t, tầm) và y_true với persistence; chỉ giờ đo thật. Ngưỡng ô nhiễm cao: 35,4 µg/m³.

**Mô hình có trong phân tích:** GRU (3 seed), LSTM (3 seed), PatchTST (3 seed), Seq2Seq (3 seed), persistence.

**Đã loại / lưu ý:**

- GRU: bỏ 3 lần chạy không phải data=v1.0 (ghi ['None'])
- LSTM: bỏ 3 lần chạy không phải data=v1.0 (ghi ['None'])
- Seq2Seq: bỏ 6 lần chạy không phải data=v1.0 (ghi ['None'])
- PatchTST: có nhiều L [24, 48, 72], dùng L = 48 (L của các thí nghiệm ablation)

## G3-07a. Theo tầm dự báo

| model | horizon | MAE | RMSE | R2 | MAE_high | % tốt hơn persistence (MAE) | n |
|---|---|---|---|---|---|---|---|
| LSTM | 1 | 3.08 ± 0.02 | 5.22 ± 0.01 | 0.795 | 9.35 ± 0.08 | 1.7 | 10269 |
| GRU | 1 | 3.08 ± 0.03 | 5.23 ± 0.01 | 0.794 | 9.66 ± 0.27 | 1.6 | 10269 |
| PatchTST | 1 | 3.31 ± 0.08 | 5.66 ± 0.13 | 0.759 | 10.76 ± 0.76 | -5.6 | 10269 |
| Seq2Seq | 1 | 3.06 ± 0.02 | 5.23 ± 0.01 | 0.794 | 9.27 ± 0.30 | 2.3 | 20538 |
| persistence | 1 | 3.13 | 5.49 | 0.774 | 8.78 | 0.0 | 10269 |
| LSTM | 6 | 6.62 ± 0.12 | 9.72 ± 0.06 | 0.291 | 21.06 ± 0.66 | 16.5 | 10123 |
| GRU | 6 | 6.44 ± 0.12 | 9.71 ± 0.18 | 0.293 | 21.76 ± 0.98 | 18.8 | 10123 |
| PatchTST | 6 | 6.40 ± 0.09 | 9.72 ± 0.13 | 0.291 | 21.51 ± 1.07 | 19.2 | 10123 |
| Seq2Seq | 6 | 6.47 ± 0.03 | 9.62 ± 0.09 | 0.305 | 21.31 ± 0.99 | 18.4 | 20246 |
| persistence | 6 | 7.93 | 12.03 | -0.086 | 20.59 | 0.0 | 10123 |
| LSTM | 24 | 7.14 ± 0.05 | 10.58 ± 0.03 | 0.187 | 24.11 ± 0.44 | 11.4 | 9674 |
| GRU | 24 | 7.22 ± 0.15 | 10.82 ± 0.24 | 0.150 | 24.99 ± 1.33 | 10.4 | 9674 |
| PatchTST | 24 | 7.55 ± 0.09 | 11.25 ± 0.09 | 0.082 | 25.14 ± 1.17 | 6.3 | 9674 |
| Seq2Seq | 24 | 7.50 ± 0.40 | 10.87 ± 0.33 | 0.143 | 24.00 ± 1.83 | 6.9 | 19348 |
| persistence | 24 | 8.06 | 12.66 | -0.163 | 21.46 | 0.0 | 9674 |

## G3-07b. Theo loại khu vực

![](figures/g3_07_mae_by_area.png)

- GRU, t+1: khó nhất là **Công nghiệp (hcm_03)** (MAE 4.31), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 2.17).
- LSTM, t+1: khó nhất là **Công nghiệp (hcm_03)** (MAE 4.31), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 2.19).
- PatchTST, t+1: khó nhất là **Công nghiệp (hcm_03)** (MAE 4.56), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 2.27).
- Seq2Seq, t+1: khó nhất là **Công nghiệp (hcm_03)** (MAE 4.29), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 2.14).
- GRU, t+6: khó nhất là **Công nghiệp (hcm_03)** (MAE 8.61), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 4.69).
- LSTM, t+6: khó nhất là **Công nghiệp (hcm_03)** (MAE 8.94), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 4.95).
- PatchTST, t+6: khó nhất là **Công nghiệp (hcm_03)** (MAE 8.37), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 4.53).
- Seq2Seq, t+6: khó nhất là **Công nghiệp (hcm_03)** (MAE 8.59), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 4.69).
- GRU, t+24: khó nhất là **Dân cư (hcm_04)** (MAE 9.49), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 5.11).
- LSTM, t+24: khó nhất là **Công nghiệp (hcm_03)** (MAE 9.41), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 5.09).
- PatchTST, t+24: khó nhất là **Dân cư (hcm_04)** (MAE 10.03), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 5.32).
- Seq2Seq, t+24: khó nhất là **Công nghiệp (hcm_03)** (MAE 9.81), dễ nhất là **Giao thông (hcm_02, hcm_05)** (MAE 5.47).

Bảng đầy đủ: `g3_07_by_area.csv`, theo từng trạm: `g3_07_by_station.csv`.

✍️ Nhận xét: khu vực nào khó dự báo nhất và vì sao (giao thông biến động theo giờ cao điểm, công nghiệp có đỉnh đột ngột…); khoảng cách giữa các mô hình có đổi theo khu vực không. Lưu ý hcm_04/05/06 dùng chung một ô lưới Open-Meteo nên khác biệt giữa chúng không đến từ khí tượng.

## G3-08a. Giờ ô nhiễm cao (PM2.5 > 35,4 µg/m³)

![](figures/g3_08_high_pollution.png)

| model | horizon | số giờ > 35,4 | MAE_high | độ lệch ŷ − y | recall_exceed | precision_exceed | F1_exceed |
|---|---|---|---|---|---|---|---|
| LSTM | 1 | 861 | 9.35 ± 0.08 | -7.3 ± 0.2 | 0.60 | 0.80 | 0.69 |
| GRU | 1 | 861 | 9.66 ± 0.27 | -7.9 ± 0.6 | 0.57 | 0.80 | 0.67 |
| PatchTST | 1 | 861 | 10.76 ± 0.76 | -9.1 ± 1.2 | 0.56 | 0.81 | 0.66 |
| Seq2Seq | 1 | 1722 | 9.27 ± 0.30 | -6.7 ± 0.8 | 0.62 | 0.79 | 0.69 |
| persistence | 1 | 861 | 8.78 | -3.6 | 0.72 | 0.72 | 0.72 |
| LSTM | 6 | 845 | 21.06 ± 0.66 | -20.9 ± 0.7 | 0.12 | 0.53 | 0.19 |
| GRU | 6 | 845 | 21.76 ± 0.98 | -21.6 ± 1.1 | 0.12 | 0.60 | 0.20 |
| PatchTST | 6 | 845 | 21.51 ± 1.07 | -21.3 ± 1.2 | 0.14 | 0.57 | 0.23 |
| Seq2Seq | 6 | 1690 | 21.31 ± 0.99 | -21.1 ± 1.1 | 0.13 | 0.56 | 0.20 |
| persistence | 6 | 845 | 20.59 | -16.9 | 0.29 | 0.29 | 0.29 |
| LSTM | 24 | 815 | 24.11 ± 0.44 | -24.1 ± 0.4 | 0.05 | 0.48 | 0.09 |
| GRU | 24 | 815 | 24.99 ± 1.33 | -25.0 ± 1.4 | 0.06 | 0.45 | 0.10 |
| PatchTST | 24 | 815 | 25.14 ± 1.17 | -25.1 ± 1.2 | 0.08 | 0.35 | 0.13 |
| Seq2Seq | 24 | 1630 | 24.00 ± 1.83 | -23.8 ± 2.1 | 0.07 | 0.54 | 0.11 |
| persistence | 24 | 815 | 21.46 | -18.8 | 0.30 | 0.30 | 0.30 |

- GRU: độ lệch trên giờ > 35,4 là t+1 -7.9, t+6 -21.6, t+24 -25.0 µg/m³; recall vượt ngưỡng t+1 57%, t+6 12%, t+24 6%.
- LSTM: độ lệch trên giờ > 35,4 là t+1 -7.3, t+6 -20.9, t+24 -24.1 µg/m³; recall vượt ngưỡng t+1 60%, t+6 12%, t+24 5%.
- PatchTST: độ lệch trên giờ > 35,4 là t+1 -9.1, t+6 -21.3, t+24 -25.1 µg/m³; recall vượt ngưỡng t+1 56%, t+6 14%, t+24 8%.
- Seq2Seq: độ lệch trên giờ > 35,4 là t+1 -6.7, t+6 -21.1, t+24 -23.8 µg/m³; recall vượt ngưỡng t+1 62%, t+6 13%, t+24 7%.

✍️ Nhận xét: các mô hình có dự báo thấp có hệ thống ở giờ ô nhiễm cao không (độ lệch âm), nhất là ở t+24; mô hình nào cảnh báo vượt ngưỡng tốt nhất; số giờ > 35,4 trên test ít nên chênh lệch nhỏ có thể không có ý nghĩa.

## G3-08b. Giai đoạn giãn cách

Giãn cách (`is_lockdown = 1`): **09/07/2021 → 30/09/2021**, nằm trọn trong **train** (21.1% số giờ đo thật của train). **Không có tập val/test/fold nào chứa giai đoạn này**, nên không thể đo sai số dự báo trong giãn cách; phần này chỉ mô tả dữ liệu.

![](figures/g3_08_lockdown_timeline.png)

| phase | count | mean | median |
|---|---|---|---|
| 1_truoc_gian_cach | 13946 | 20.9 | 17.79 |
| 2_gian_cach | 6593 | 14.25 | 12.52 |
| 3_sau_gian_cach_den_het_train | 10775 | 25.61 | 21.4 |
| 4_val_test | 21015 | 21.21 | 17.78 |

Theo trạm: `g3_08_lockdown_descriptive.csv`.

✍️ Nhận xét: PM2.5 giảm bao nhiêu trong giãn cách; ảnh hưởng có thể có là mô hình học được một giai đoạn bất thường (21% số giờ train) – nêu ở mục Hạn chế (G3-18). Nếu cần định lượng: thí nghiệm bỏ giai đoạn giãn cách khỏi train (chạy trên Kaggle), không làm trong bản này.
