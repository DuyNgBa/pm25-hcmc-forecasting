# Kết quả LSTM / GRU / Seq2Seq (TV2 – Minh Trí)

> **KẾT QUẢ CHÍNH THỨC** (`data-v1.0`; khớp bản khoá `data/DATA_LOCK.json`: raw_fp `4f1e427bc83a`, hcm_fp `3906d51f94b7`, beijing_fp `659a5dc667f9`; đã qua `rnn_check` lúc 2026-12-03T17:47:15).

Bộ dữ liệu: `data_version=v1.0`, `data_fp=64e5f72caeab`, khí tượng `era5_seamless`; thiết bị {'cuda': 132}; 132 lần chạy.

Sinh tự động bởi `python -m src.models.rnn_report` từ `results/rnn.csv`. Đơn vị µg/m³, chỉ tính trên giờ đo thật,
tập gốc t chung với mọi mô hình của nhóm (cột n bằng nhau). ± = độ lệch chuẩn qua các seed.

## Ghi chú thiết kế: vì sao dùng kết nối phần dư (residual)

Lượt chạy đầu (v1) dự báo thẳng mức PM2.5. Mô hình overfit sau 2–3 epoch (train loss giảm mạnh, val loss tăng),
early stopping dừng sớm và LSTM trực tiếp **thua persistence ở t+1**. Bản v2 dự báo độ thay đổi so với PM2.5 tại t
(ŷ(t+k) = y(t) + Δk). Đầu vào giữ nguyên; HPO 30 lần thử được chạy LẠI cho v2. Kết quả v1 lưu ở
`results/archive/rnn_v1_no_residual/` (MAE, TB 3 seed):

| version                            | model   |   MAE_h1 |   MAE_h6 |   MAE_h24 |   MAE_avg24 |   best_epoch |
|:-----------------------------------|:--------|---------:|---------:|----------:|------------:|-------------:|
| v1 không residual                  | LSTM    |    4.408 |    6.495 |     6.983 |       6.651 |        2     |
| v1 không residual                  | Seq2Seq |    3.188 |    6.34  |     7.221 |       6.585 |        3.667 |
| v2 residual (dùng cho mọi kết quả) | GRU     |    3.072 |    6.429 |     7.149 |       6.619 |        2     |
| v2 residual (dùng cho mọi kết quả) | LSTM    |    3.239 |    7.116 |     7.815 |       7.255 |        5.333 |
| v2 residual (dùng cho mọi kết quả) | Seq2Seq |    3.11  |    6.687 |     7.582 |       6.943 |        3.5   |

v1 chạy trên `v0.9-dev` + khí tượng `best_match`; chỉ để minh hoạ lý do chọn residual.

Persistence trên cùng test: MAE t+1 = 3.13; t+6 = 7.93; t+24 = 8.06.

## RQ1 – Test chính (G2-34, G2-32: TB ± std 3 seed)

| model   | cell   |   horizon | MAE           | RMSE           | R2            | MAE_high       |   n_seeds |
|:--------|:-------|----------:|:--------------|:---------------|:--------------|:---------------|----------:|
| GRU     | gru    |         1 | 3.072 ± 0.032 | 5.194 ± 0.029  | 0.797 ± 0.002 | 9.431 ± 0.263  |         3 |
| GRU     | gru    |         6 | 6.429 ± 0.119 | 9.573 ± 0.308  | 0.312 ± 0.044 | 21.505 ± 0.78  |         3 |
| GRU     | gru    |        24 | 7.149 ± 0.223 | 10.69 ± 0.365  | 0.17 ± 0.056  | 25.013 ± 0.523 |         3 |
| LSTM    | lstm   |         1 | 3.239 ± 0.045 | 5.455 ± 0.077  | 0.776 ± 0.006 | 10.49 ± 0.493  |         3 |
| LSTM    | lstm   |         6 | 7.116 ± 0.187 | 10.631 ± 0.366 | 0.151 ± 0.058 | 22.477 ± 0.813 |         3 |
| LSTM    | lstm   |        24 | 7.815 ± 0.247 | 11.628 ± 0.43  | 0.018 ± 0.073 | 24.733 ± 0.756 |         3 |
| Seq2Seq | gru    |         1 | 3.097 ± 0.024 | 5.245 ± 0.004  | 0.793 ± 0.0   | 9.176 ± 0.693  |         3 |
| Seq2Seq | gru    |         6 | 6.453 ± 0.037 | 9.57 ± 0.167   | 0.313 ± 0.024 | 20.585 ± 0.52  |         3 |
| Seq2Seq | gru    |        24 | 7.353 ± 0.459 | 11.003 ± 0.647 | 0.119 ± 0.105 | 25.044 ± 0.662 |         3 |
| Seq2Seq | lstm   |         1 | 3.123 ± 0.069 | 5.394 ± 0.157  | 0.781 ± 0.013 | 10.153 ± 0.811 |         3 |
| Seq2Seq | lstm   |         6 | 6.92 ± 0.292  | 10.245 ± 0.387 | 0.212 ± 0.059 | 22.518 ± 0.881 |         3 |
| Seq2Seq | lstm   |        24 | 7.811 ± 0.191 | 11.583 ± 0.465 | 0.025 ± 0.077 | 24.595 ± 0.768 |         3 |

## RQ1 – So với baseline

| model   | cell   |   horizon |   MAE |   MAE_persistence |   MAE_hourly_mean |   skill_vs_persistence_pct |
|:--------|:-------|----------:|------:|------------------:|------------------:|---------------------------:|
| GRU     | gru    |         1 | 3.072 |             3.134 |             8.285 |                        2   |
| GRU     | gru    |         6 | 6.429 |             7.928 |             8.287 |                       18.9 |
| GRU     | gru    |        24 | 7.149 |             8.058 |             8.327 |                       11.3 |
| LSTM    | lstm   |         1 | 3.239 |             3.134 |             8.285 |                       -3.3 |
| LSTM    | lstm   |         6 | 7.116 |             7.928 |             8.287 |                       10.2 |
| LSTM    | lstm   |        24 | 7.815 |             8.058 |             8.327 |                        3   |
| Seq2Seq | gru    |         1 | 3.097 |             3.134 |             8.285 |                        1.2 |
| Seq2Seq | gru    |         6 | 6.453 |             7.928 |             8.287 |                       18.6 |
| Seq2Seq | gru    |        24 | 7.353 |             8.058 |             8.327 |                        8.7 |
| Seq2Seq | lstm   |         1 | 3.123 |             3.134 |             8.285 |                        0.4 |
| Seq2Seq | lstm   |         6 | 6.92  |             7.928 |             8.287 |                       12.7 |
| Seq2Seq | lstm   |        24 | 7.811 |             8.058 |             8.327 |                        3.1 |

## RQ1 – Rolling-origin 4 fold (G2-35), MAE

| model   |   horizon |   fold1 |   fold2 |   fold3 |   fold4 |   mean_4_fold |   persistence_mean_4_fold |
|:--------|----------:|--------:|--------:|--------:|--------:|--------------:|--------------------------:|
| GRU     |         1 |   4.787 |   4.001 |   2.9   |   3.286 |         3.744 |                     3.863 |
| GRU     |         6 |   9.231 |   8.526 |   6.163 |   6.492 |         7.603 |                     9.934 |
| GRU     |        24 |   9.42  |   8.648 |   7.07  |   7.011 |         8.037 |                     9.328 |
| LSTM    |         1 |   4.844 |   3.985 |   2.895 |   3.266 |         3.748 |                     3.863 |
| LSTM    |         6 |   9.594 |   8.537 |   6.131 |   6.423 |         7.671 |                     9.934 |
| LSTM    |        24 |   9.44  |   8.555 |   6.924 |   6.853 |         7.943 |                     9.328 |

## G2-46 – LSTM vs GRU: sai số (trực tiếp, ablation c, S0, test)

|   horizon | LSTM MAE      |   LSTM RMSE |   LSTM MAE_high |   LSTM số seed | GRU MAE       |   GRU RMSE |   GRU MAE_high |   GRU số seed |   GRU so với LSTM (MAE, %) |
|----------:|:--------------|------------:|----------------:|---------------:|:--------------|-----------:|---------------:|--------------:|---------------------------:|
|         1 | 3.239 ± 0.045 |       5.455 |          10.49  |              3 | 3.072 ± 0.032 |      5.194 |          9.431 |             3 |                       -5.1 |
|         6 | 7.116 ± 0.187 |      10.631 |          22.477 |              3 | 6.429 ± 0.119 |      9.573 |         21.505 |             3 |                       -9.7 |
|        24 | 7.815 ± 0.247 |      11.628 |          24.733 |              3 | 7.149 ± 0.223 |     10.69  |         25.013 |             3 |                       -8.5 |

## G2-46 – LSTM vs GRU: kích thước và chi phí

| model   |   L |   params |   n_seeds |   train_sec_TB |   epoch_tot_nhat_TB | thiet_bi   |   giay_moi_epoch | hidden/layers/dropout/lr/batch   |
|:--------|----:|---------:|----------:|---------------:|--------------------:|:-----------|-----------------:|:---------------------------------|
| GRU     |  24 |    58776 |         3 |            4.3 |                2    | cuda       |             0.43 | 128/1/0.163/0.00167/256          |
| LSTM    |  48 |   341528 |         3 |           22.8 |                5.33 | cuda       |             1.71 | 128/3/0.228/0.000763/512         |

## G2-47 – Seq2Seq vs dự báo trực tiếp (cùng cell, cùng siêu tham số)

| cell   |   horizon | direct MAE    |   direct số seed | seq2seq MAE   |   seq2seq số seed |   Seq2Seq so với trực tiếp (MAE, %) |   thời gian train Seq2Seq / trực tiếp |
|:-------|----------:|:--------------|-----------------:|:--------------|------------------:|------------------------------------:|--------------------------------------:|
| gru    |         1 | 3.072 ± 0.032 |                3 | 3.097 ± 0.024 |                 3 |                                 0.8 |                                  8.48 |
| gru    |         6 | 6.429 ± 0.119 |                3 | 6.453 ± 0.037 |                 3 |                                 0.4 |                                  8.48 |
| gru    |        24 | 7.149 ± 0.223 |                3 | 7.353 ± 0.459 |                 3 |                                 2.9 |                                  8.48 |
| lstm   |         1 | 3.239 ± 0.045 |                3 | 3.123 ± 0.069 |                 3 |                                -3.6 |                                  5.09 |
| lstm   |         6 | 7.116 ± 0.187 |                3 | 6.92 ± 0.292  |                 3 |                                -2.8 |                                  5.09 |
| lstm   |        24 | 7.815 ± 0.247 |                3 | 7.811 ± 0.191 |                 3 |                                -0   |                                  5.09 |

## RQ2 – Ablation (G2-36..39), MAE TB 3 seed

| model   | ablation   |   horizon |   mean |   std |   size |   improve_vs_a_pct |
|:--------|:-----------|----------:|-------:|------:|-------:|-------------------:|
| GRU     | a          |         1 |  3.02  | 0.014 |      3 |                0   |
| GRU     | a          |         6 |  6.215 | 0.039 |      3 |                0   |
| GRU     | a          |        24 |  6.837 | 0.025 |      3 |                0   |
| GRU     | b          |         1 |  3.05  | 0.018 |      3 |               -1   |
| GRU     | b          |         6 |  6.151 | 0.051 |      3 |                1   |
| GRU     | b          |        24 |  6.722 | 0.018 |      3 |                1.7 |
| GRU     | c          |         1 |  3.072 | 0.032 |      3 |               -1.7 |
| GRU     | c          |         6 |  6.429 | 0.119 |      3 |               -3.4 |
| GRU     | c          |        24 |  7.149 | 0.223 |      3 |               -4.6 |
| GRU     | d          |         1 |  3.091 | 0.031 |      3 |               -2.3 |
| GRU     | d          |         6 |  6.812 | 0.173 |      3 |               -9.6 |
| GRU     | d          |        24 |  7.386 | 0.272 |      3 |               -8   |
| LSTM    | a          |         1 |  3.045 | 0.007 |      3 |                0   |
| LSTM    | a          |         6 |  6.25  | 0.073 |      3 |                0   |
| LSTM    | a          |        24 |  6.825 | 0.023 |      3 |                0   |
| LSTM    | b          |         1 |  3.054 | 0.007 |      3 |               -0.3 |
| LSTM    | b          |         6 |  6.234 | 0.173 |      3 |                0.3 |
| LSTM    | b          |        24 |  6.883 | 0.224 |      3 |               -0.8 |
| LSTM    | c          |         1 |  3.239 | 0.045 |      3 |               -6.4 |
| LSTM    | c          |         6 |  7.116 | 0.187 |      3 |              -13.9 |
| LSTM    | c          |        24 |  7.815 | 0.247 |      3 |              -14.5 |
| LSTM    | d          |         1 |  3.149 | 0.059 |      3 |               -3.4 |
| LSTM    | d          |         6 |  7.307 | 0.528 |      3 |              -16.9 |
| LSTM    | d          |        24 |  7.928 | 0.601 |      3 |              -16.2 |

## RQ3 – Chiến lược dùng dữ liệu Bắc Kinh (G2-40..45), MAE

| model   | strategy   |   train_frac |   horizon |   MAE |
|:--------|:-----------|-------------:|----------:|------:|
| GRU     | S0         |         0.25 |         1 | 3.155 |
| GRU     | S0         |         0.25 |         6 | 7.094 |
| GRU     | S0         |         0.25 |        24 | 7.695 |
| GRU     | S0         |         0.5  |         1 | 3.08  |
| GRU     | S0         |         0.5  |         6 | 6.73  |
| GRU     | S0         |         0.5  |        24 | 7.452 |
| GRU     | S0         |         1    |         1 | 3.072 |
| GRU     | S0         |         1    |         6 | 6.429 |
| GRU     | S0         |         1    |        24 | 7.149 |
| GRU     | S1         |         1    |         1 | 3.237 |
| GRU     | S1         |         1    |         6 | 7.04  |
| GRU     | S1         |         1    |        24 | 8.312 |
| GRU     | S2_full    |         0.25 |         1 | 3.17  |
| GRU     | S2_full    |         0.25 |         6 | 7.272 |
| GRU     | S2_full    |         0.25 |        24 | 7.967 |
| GRU     | S2_full    |         0.5  |         1 | 3.13  |
| GRU     | S2_full    |         0.5  |         6 | 6.888 |
| GRU     | S2_full    |         0.5  |        24 | 7.667 |
| GRU     | S2_full    |         1    |         1 | 3.065 |
| GRU     | S2_full    |         1    |         6 | 6.59  |
| GRU     | S2_full    |         1    |        24 | 7.27  |
| GRU     | S2_head    |         0.25 |         1 | 3.149 |
| GRU     | S2_head    |         0.25 |         6 | 7.228 |
| GRU     | S2_head    |         0.25 |        24 | 7.541 |
| GRU     | S2_head    |         0.5  |         1 | 3.065 |
| GRU     | S2_head    |         0.5  |         6 | 6.61  |
| GRU     | S2_head    |         0.5  |        24 | 7.282 |
| GRU     | S2_head    |         1    |         1 | 3.021 |
| GRU     | S2_head    |         1    |         6 | 6.464 |
| GRU     | S2_head    |         1    |        24 | 7.112 |
| GRU     | S3         |         0.25 |         1 | 3.138 |
| GRU     | S3         |         0.25 |         6 | 6.934 |
| GRU     | S3         |         0.25 |        24 | 8.172 |
| GRU     | S3         |         0.5  |         1 | 3.123 |
| GRU     | S3         |         0.5  |         6 | 7.087 |
| GRU     | S3         |         0.5  |        24 | 7.552 |
| GRU     | S3         |         1    |         1 | 3.066 |
| GRU     | S3         |         1    |         6 | 6.31  |
| GRU     | S3         |         1    |        24 | 7.251 |
| LSTM    | S0         |         0.25 |         1 | 3.191 |
| LSTM    | S0         |         0.25 |         6 | 7.456 |
| LSTM    | S0         |         0.25 |        24 | 8.372 |
| LSTM    | S0         |         0.5  |         1 | 3.093 |
| LSTM    | S0         |         0.5  |         6 | 6.803 |
| LSTM    | S0         |         0.5  |        24 | 7.62  |
| LSTM    | S0         |         1    |         1 | 3.239 |
| LSTM    | S0         |         1    |         6 | 7.116 |
| LSTM    | S0         |         1    |        24 | 7.815 |
| LSTM    | S1         |         1    |         1 | 3.148 |
| LSTM    | S1         |         1    |         6 | 7.046 |
| LSTM    | S1         |         1    |        24 | 7.579 |
| LSTM    | S2_full    |         0.25 |         1 | 3.263 |
| LSTM    | S2_full    |         0.25 |         6 | 7.653 |
| LSTM    | S2_full    |         0.25 |        24 | 8.133 |
| LSTM    | S2_full    |         0.5  |         1 | 3.199 |
| LSTM    | S2_full    |         0.5  |         6 | 7.295 |
| LSTM    | S2_full    |         0.5  |        24 | 7.585 |
| LSTM    | S2_full    |         1    |         1 | 3.13  |
| LSTM    | S2_full    |         1    |         6 | 6.82  |
| LSTM    | S2_full    |         1    |        24 | 7.551 |
| LSTM    | S2_head    |         0.25 |         1 | 3.102 |
| LSTM    | S2_head    |         0.25 |         6 | 7.206 |
| LSTM    | S2_head    |         0.25 |        24 | 7.46  |
| LSTM    | S2_head    |         0.5  |         1 | 3.054 |
| LSTM    | S2_head    |         0.5  |         6 | 6.722 |
| LSTM    | S2_head    |         0.5  |        24 | 7.124 |
| LSTM    | S2_head    |         1    |         1 | 3.035 |
| LSTM    | S2_head    |         1    |         6 | 6.573 |
| LSTM    | S2_head    |         1    |        24 | 6.943 |
| LSTM    | S3         |         0.25 |         1 | 3.158 |
| LSTM    | S3         |         0.25 |         6 | 7.107 |
| LSTM    | S3         |         0.25 |        24 | 8.4   |
| LSTM    | S3         |         0.5  |         1 | 3.209 |
| LSTM    | S3         |         0.5  |         6 | 7.13  |
| LSTM    | S3         |         0.5  |        24 | 8.047 |
| LSTM    | S3         |         1    |         1 | 3.18  |
| LSTM    | S3         |         1    |         6 | 6.786 |
| LSTM    | S3         |         1    |        24 | 7.62  |

## G2-48 – Khí tượng thật tại t+h (c_oracle) vs thiết lập chính (c)

| model   |   horizon |     c |   c_oracle |
|:--------|----------:|------:|-----------:|
| GRU     |         1 | 3.072 |      3.09  |
| GRU     |         6 | 6.429 |      6.29  |
| GRU     |        24 | 7.149 |      6.495 |
| LSTM    |         1 | 3.239 |      3.081 |
| LSTM    |         6 | 7.116 |      6.257 |
| LSTM    |        24 | 7.815 |      6.698 |

## Chuẩn bị G3-10 – So với bài [2] (TB tầm 1..24). Lưu ý: KHÁC tập test và cách chia nên chỉ tham khảo

| source                                              | model        | ablation   |   MAE_avg24 |   RMSE_avg24 |
|:----------------------------------------------------|:-------------|:-----------|------------:|-------------:|
| Nhóm (test 03–06/2022)                              | GRU          | a          |       6.244 |        9.479 |
| Nhóm (test 03–06/2022)                              | GRU          | c          |       6.619 |        9.957 |
| Nhóm (test 03–06/2022)                              | LSTM         | a          |       6.279 |        9.551 |
| Nhóm (test 03–06/2022)                              | LSTM         | c          |       7.255 |       10.956 |
| Nhóm (test 03–06/2022)                              | Seq2Seq      | c          |       6.943 |       10.443 |
| Nhóm (test 03–06/2022)                              | persistence  | -          |       8.123 |       12.521 |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | CNN-LSTM     | chỉ PM2.5  |       6.65  |        8.86  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | Prophet      | chỉ PM2.5  |       5.89  |        8.47  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | SGDRegressor | chỉ PM2.5  |       5.75  |        7.74  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | XGBoost      | chỉ PM2.5  |       6.28  |        8.73  |
