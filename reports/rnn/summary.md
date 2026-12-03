# Kết quả LSTM / GRU / Seq2Seq (TV2 – Minh Trí)

> **KẾT QUẢ CHÍNH THỨC** (`data-v1.0`; khớp bản khoá `data/DATA_LOCK.json`: raw_fp `4f1e427bc83a`, hcm_fp `3906d51f94b7`, beijing_fp `659a5dc667f9`; đã qua `rnn_check` lúc 2026-12-03T22:43:20).

Bộ dữ liệu: `data_version=v1.0`, `data_fp=64e5f72caeab`, khí tượng `era5_seamless`; thiết bị {'cuda': 132}; 132 lần chạy.

Sinh tự động bởi `python -m src.models.rnn_report` từ `results/rnn.csv`. Đơn vị µg/m³, chỉ tính trên giờ đo thật,
tập gốc t chung với mọi mô hình của nhóm (cột n bằng nhau). ± = độ lệch chuẩn qua các seed.

## Ghi chú thiết kế: vì sao dùng kết nối phần dư (residual)

Lượt chạy đầu (v1) dự báo thẳng mức PM2.5. Mô hình overfit sau 2–3 epoch (train loss giảm mạnh, val loss tăng),
early stopping dừng sớm và LSTM trực tiếp **thua persistence ở t+1**. Bản v2 dự báo độ thay đổi so với PM2.5 tại t
(ŷ(t+k) = y(t) + Δk). Đầu vào giữ nguyên; HPO 30 lần thử được chạy LẠI cho v2. Kết quả v1 lưu ở
`results/archive/rnn_v1_no_residual/` (MAE, TB 3 seed):

| version                            | model        |   MAE_h1 |   MAE_h6 |   MAE_h24 |   MAE_avg24 |   best_epoch |
|:-----------------------------------|:-------------|---------:|---------:|----------:|------------:|-------------:|
| v1 không residual                  | LSTM         |    4.408 |    6.495 |     6.983 |       6.651 |        2     |
| v1 không residual                  | Seq2Seq      |    3.188 |    6.34  |     7.221 |       6.585 |        3.667 |
| v2 residual (dùng cho mọi kết quả) | GRU          |    3.083 |    6.439 |     7.217 |       6.644 |        2.333 |
| v2 residual (dùng cho mọi kết quả) | LSTM         |    3.081 |    6.621 |     7.136 |       6.755 |        2.667 |
| v2 residual (dùng cho mọi kết quả) | Seq2Seq-GRU  |    3.083 |    6.452 |     7.435 |       6.869 |        2     |
| v2 residual (dùng cho mọi kết quả) | Seq2Seq-LSTM |    3.044 |    6.479 |     7.57  |       6.788 |        2.333 |

v1 chạy trên `v0.9-dev` + khí tượng `best_match`; chỉ để minh hoạ lý do chọn residual.

Persistence trên cùng test: MAE t+1 = 3.13; t+6 = 7.93; t+24 = 8.06.

## RQ1 – Test chính (G2-34, G2-32: TB ± std 3 seed)

| model        | cell   |   horizon | MAE           | RMSE           | R2            | MAE_high       |   n_seeds |
|:-------------|:-------|----------:|:--------------|:---------------|:--------------|:---------------|----------:|
| GRU          | gru    |         1 | 3.083 ± 0.028 | 5.228 ± 0.011  | 0.794 ± 0.001 | 9.656 ± 0.265  |         3 |
| GRU          | gru    |         6 | 6.439 ± 0.125 | 9.705 ± 0.182  | 0.293 ± 0.027 | 21.761 ± 0.978 |         3 |
| GRU          | gru    |        24 | 7.217 ± 0.152 | 10.818 ± 0.243 | 0.15 ± 0.038  | 24.987 ± 1.334 |         3 |
| LSTM         | lstm   |         1 | 3.081 ± 0.016 | 5.217 ± 0.01   | 0.795 ± 0.001 | 9.354 ± 0.085  |         3 |
| LSTM         | lstm   |         6 | 6.621 ± 0.123 | 9.718 ± 0.058  | 0.291 ± 0.008 | 21.058 ± 0.658 |         3 |
| LSTM         | lstm   |        24 | 7.136 ± 0.051 | 10.581 ± 0.025 | 0.187 ± 0.004 | 24.107 ± 0.441 |         3 |
| Seq2Seq-GRU  | gru    |         1 | 3.083 ± 0.028 | 5.251 ± 0.029  | 0.792 ± 0.002 | 9.363 ± 0.67   |         3 |
| Seq2Seq-GRU  | gru    |         6 | 6.452 ± 0.072 | 9.576 ± 0.256  | 0.312 ± 0.036 | 20.492 ± 1.363 |         3 |
| Seq2Seq-GRU  | gru    |        24 | 7.435 ± 0.506 | 10.865 ± 0.496 | 0.142 ± 0.079 | 23.581 ± 1.864 |         3 |
| Seq2Seq-LSTM | lstm   |         1 | 3.044 ± 0.02  | 5.218 ± 0.013  | 0.795 ± 0.001 | 9.179 ± 0.121  |         3 |
| Seq2Seq-LSTM | lstm   |         6 | 6.479 ± 0.016 | 9.668 ± 0.12   | 0.299 ± 0.017 | 22.137 ± 1.015 |         3 |
| Seq2Seq-LSTM | lstm   |        24 | 7.57 ± 0.303  | 10.863 ± 0.19  | 0.143 ± 0.03  | 24.423 ± 1.988 |         3 |

## RQ1 – So với baseline

| model        | cell   |   horizon |   MAE |   MAE_persistence |   MAE_hourly_mean |   skill_vs_persistence_pct |
|:-------------|:-------|----------:|------:|------------------:|------------------:|---------------------------:|
| GRU          | gru    |         1 | 3.083 |             3.134 |             8.285 |                        1.6 |
| GRU          | gru    |         6 | 6.439 |             7.928 |             8.287 |                       18.8 |
| GRU          | gru    |        24 | 7.217 |             8.058 |             8.327 |                       10.4 |
| LSTM         | lstm   |         1 | 3.081 |             3.134 |             8.285 |                        1.7 |
| LSTM         | lstm   |         6 | 6.621 |             7.928 |             8.287 |                       16.5 |
| LSTM         | lstm   |        24 | 7.136 |             8.058 |             8.327 |                       11.4 |
| Seq2Seq-GRU  | gru    |         1 | 3.083 |             3.134 |             8.285 |                        1.6 |
| Seq2Seq-GRU  | gru    |         6 | 6.452 |             7.928 |             8.287 |                       18.6 |
| Seq2Seq-GRU  | gru    |        24 | 7.435 |             8.058 |             8.327 |                        7.7 |
| Seq2Seq-LSTM | lstm   |         1 | 3.044 |             3.134 |             8.285 |                        2.9 |
| Seq2Seq-LSTM | lstm   |         6 | 6.479 |             7.928 |             8.287 |                       18.3 |
| Seq2Seq-LSTM | lstm   |        24 | 7.57  |             8.058 |             8.327 |                        6.1 |

## RQ1 – Rolling-origin 4 fold (G2-35), MAE

| model   |   horizon |   fold1 |   fold2 |   fold3 |   fold4 |   mean_4_fold |   persistence_mean_4_fold |
|:--------|----------:|--------:|--------:|--------:|--------:|--------------:|--------------------------:|
| GRU     |         1 |   4.783 |   4.016 |   2.89  |   3.354 |         3.761 |                     3.863 |
| GRU     |         6 |   9.369 |   8.473 |   6.106 |   6.659 |         7.652 |                     9.934 |
| GRU     |        24 |   9.289 |   8.614 |   6.815 |   7.046 |         7.941 |                     9.328 |
| LSTM    |         1 |   4.819 |   3.991 |   2.927 |   3.265 |         3.751 |                     3.863 |
| LSTM    |         6 |   9.505 |   8.577 |   6.489 |   6.453 |         7.756 |                     9.934 |
| LSTM    |        24 |   9.308 |   8.5   |   7.039 |   6.911 |         7.939 |                     9.328 |

## G2-46 – LSTM vs GRU: sai số (trực tiếp, ablation c, S0, test)

|   horizon | LSTM MAE      |   LSTM RMSE |   LSTM MAE_high |   LSTM số seed | GRU MAE       |   GRU RMSE |   GRU MAE_high |   GRU số seed |   GRU so với LSTM (MAE, %) |
|----------:|:--------------|------------:|----------------:|---------------:|:--------------|-----------:|---------------:|--------------:|---------------------------:|
|         1 | 3.081 ± 0.016 |       5.217 |           9.354 |              3 | 3.083 ± 0.028 |      5.228 |          9.656 |             3 |                        0.1 |
|         6 | 6.621 ± 0.123 |       9.718 |          21.058 |              3 | 6.439 ± 0.125 |      9.705 |         21.761 |             3 |                       -2.7 |
|        24 | 7.136 ± 0.051 |      10.581 |          24.107 |              3 | 7.217 ± 0.152 |     10.818 |         24.987 |             3 |                        1.1 |

## G2-46 – LSTM vs GRU: kích thước và chi phí

| model   |   L |   params |   n_seeds |   train_sec_TB |   epoch_tot_nhat_TB | thiet_bi   |   giay_moi_epoch | hidden/layers/dropout/lr/batch   |
|:--------|----:|---------:|----------:|---------------:|--------------------:|:-----------|-----------------:|:---------------------------------|
| GRU     |  24 |    42072 |         3 |           5.07 |                2.33 | cuda       |             0.49 | 64/2/0.253/0.00249/256           |
| LSTM    |  24 |    55576 |         3 |           5.77 |                2.67 | cuda       |             0.54 | 64/2/0.123/0.000657/256          |

## G2-47 – Seq2Seq vs dự báo trực tiếp (cùng cell, cùng siêu tham số)

| cell   |   horizon | direct MAE    |   direct số seed | seq2seq MAE   |   seq2seq số seed |   Seq2Seq so với trực tiếp (MAE, %) |   thời gian train Seq2Seq / trực tiếp |
|:-------|----------:|:--------------|-----------------:|:--------------|------------------:|------------------------------------:|--------------------------------------:|
| gru    |         1 | 3.083 ± 0.028 |                3 | 3.083 ± 0.028 |                 3 |                                 0   |                                  9.84 |
| gru    |         6 | 6.439 ± 0.125 |                3 | 6.452 ± 0.072 |                 3 |                                 0.2 |                                  9.84 |
| gru    |        24 | 7.217 ± 0.152 |                3 | 7.435 ± 0.506 |                 3 |                                 3   |                                  9.84 |
| lstm   |         1 | 3.081 ± 0.016 |                3 | 3.044 ± 0.02  |                 3 |                                -1.2 |                                  9.84 |
| lstm   |         6 | 6.621 ± 0.123 |                3 | 6.479 ± 0.016 |                 3 |                                -2.1 |                                  9.84 |
| lstm   |        24 | 7.136 ± 0.051 |                3 | 7.57 ± 0.303  |                 3 |                                 6.1 |                                  9.84 |

## RQ2 – Ablation (G2-36..39), MAE TB 3 seed

| model   | ablation   |   horizon |   mean |   std |   size |   improve_vs_a_pct |
|:--------|:-----------|----------:|-------:|------:|-------:|-------------------:|
| GRU     | a          |         1 |  3.038 | 0.018 |      3 |                0   |
| GRU     | a          |         6 |  6.209 | 0.039 |      3 |                0   |
| GRU     | a          |        24 |  6.849 | 0.028 |      3 |                0   |
| GRU     | b          |         1 |  3.056 | 0.022 |      3 |               -0.6 |
| GRU     | b          |         6 |  6.168 | 0.053 |      3 |                0.7 |
| GRU     | b          |        24 |  6.723 | 0.016 |      3 |                1.8 |
| GRU     | c          |         1 |  3.083 | 0.028 |      3 |               -1.5 |
| GRU     | c          |         6 |  6.439 | 0.125 |      3 |               -3.7 |
| GRU     | c          |        24 |  7.217 | 0.152 |      3 |               -5.4 |
| GRU     | d          |         1 |  3.149 | 0.13  |      3 |               -3.7 |
| GRU     | d          |         6 |  6.798 | 0.409 |      3 |               -9.5 |
| GRU     | d          |        24 |  7.421 | 0.337 |      3 |               -8.4 |
| LSTM    | a          |         1 |  3.033 | 0.006 |      3 |                0   |
| LSTM    | a          |         6 |  6.154 | 0.029 |      3 |                0   |
| LSTM    | a          |        24 |  6.867 | 0.09  |      3 |                0   |
| LSTM    | b          |         1 |  3.032 | 0.028 |      3 |                0   |
| LSTM    | b          |         6 |  6.168 | 0.077 |      3 |               -0.2 |
| LSTM    | b          |        24 |  6.682 | 0.007 |      3 |                2.7 |
| LSTM    | c          |         1 |  3.081 | 0.016 |      3 |               -1.6 |
| LSTM    | c          |         6 |  6.621 | 0.123 |      3 |               -7.6 |
| LSTM    | c          |        24 |  7.136 | 0.051 |      3 |               -3.9 |
| LSTM    | d          |         1 |  3.154 | 0.036 |      3 |               -4   |
| LSTM    | d          |         6 |  7.217 | 0.213 |      3 |              -17.3 |
| LSTM    | d          |        24 |  7.511 | 0.075 |      3 |               -9.4 |

## RQ3 – Chiến lược dùng dữ liệu Bắc Kinh (G2-40..45), MAE

| model   | strategy   |   train_frac |   horizon |   MAE |
|:--------|:-----------|-------------:|----------:|------:|
| GRU     | S0         |         0.25 |         1 | 3.196 |
| GRU     | S0         |         0.25 |         6 | 7.126 |
| GRU     | S0         |         0.25 |        24 | 7.338 |
| GRU     | S0         |         0.5  |         1 | 3.127 |
| GRU     | S0         |         0.5  |         6 | 6.879 |
| GRU     | S0         |         0.5  |        24 | 7.696 |
| GRU     | S0         |         1    |         1 | 3.083 |
| GRU     | S0         |         1    |         6 | 6.439 |
| GRU     | S0         |         1    |        24 | 7.217 |
| GRU     | S1         |         1    |         1 | 3.182 |
| GRU     | S1         |         1    |         6 | 7.098 |
| GRU     | S1         |         1    |        24 | 8.187 |
| GRU     | S2_full    |         0.25 |         1 | 3.181 |
| GRU     | S2_full    |         0.25 |         6 | 7.392 |
| GRU     | S2_full    |         0.25 |        24 | 7.987 |
| GRU     | S2_full    |         0.5  |         1 | 3.122 |
| GRU     | S2_full    |         0.5  |         6 | 6.923 |
| GRU     | S2_full    |         0.5  |        24 | 7.658 |
| GRU     | S2_full    |         1    |         1 | 3.052 |
| GRU     | S2_full    |         1    |         6 | 6.449 |
| GRU     | S2_full    |         1    |        24 | 7.15  |
| GRU     | S2_head    |         0.25 |         1 | 3.146 |
| GRU     | S2_head    |         0.25 |         6 | 7.392 |
| GRU     | S2_head    |         0.25 |        24 | 7.79  |
| GRU     | S2_head    |         0.5  |         1 | 3.07  |
| GRU     | S2_head    |         0.5  |         6 | 6.878 |
| GRU     | S2_head    |         0.5  |        24 | 7.322 |
| GRU     | S2_head    |         1    |         1 | 3.053 |
| GRU     | S2_head    |         1    |         6 | 6.739 |
| GRU     | S2_head    |         1    |        24 | 7.084 |
| GRU     | S3         |         0.25 |         1 | 3.218 |
| GRU     | S3         |         0.25 |         6 | 7.412 |
| GRU     | S3         |         0.25 |        24 | 8.345 |
| GRU     | S3         |         0.5  |         1 | 3.102 |
| GRU     | S3         |         0.5  |         6 | 6.622 |
| GRU     | S3         |         0.5  |        24 | 7.493 |
| GRU     | S3         |         1    |         1 | 3.048 |
| GRU     | S3         |         1    |         6 | 6.227 |
| GRU     | S3         |         1    |        24 | 6.973 |
| LSTM    | S0         |         0.25 |         1 | 3.206 |
| LSTM    | S0         |         0.25 |         6 | 7.358 |
| LSTM    | S0         |         0.25 |        24 | 8.428 |
| LSTM    | S0         |         0.5  |         1 | 3.099 |
| LSTM    | S0         |         0.5  |         6 | 6.924 |
| LSTM    | S0         |         0.5  |        24 | 7.571 |
| LSTM    | S0         |         1    |         1 | 3.081 |
| LSTM    | S0         |         1    |         6 | 6.621 |
| LSTM    | S0         |         1    |        24 | 7.136 |
| LSTM    | S1         |         1    |         1 | 3.171 |
| LSTM    | S1         |         1    |         6 | 6.984 |
| LSTM    | S1         |         1    |        24 | 7.616 |
| LSTM    | S2_full    |         0.25 |         1 | 3.207 |
| LSTM    | S2_full    |         0.25 |         6 | 7.387 |
| LSTM    | S2_full    |         0.25 |        24 | 7.943 |
| LSTM    | S2_full    |         0.5  |         1 | 3.173 |
| LSTM    | S2_full    |         0.5  |         6 | 7.135 |
| LSTM    | S2_full    |         0.5  |        24 | 7.82  |
| LSTM    | S2_full    |         1    |         1 | 3.096 |
| LSTM    | S2_full    |         1    |         6 | 6.624 |
| LSTM    | S2_full    |         1    |        24 | 7.227 |
| LSTM    | S2_head    |         0.25 |         1 | 3.144 |
| LSTM    | S2_head    |         0.25 |         6 | 7.224 |
| LSTM    | S2_head    |         0.25 |        24 | 7.532 |
| LSTM    | S2_head    |         0.5  |         1 | 3.045 |
| LSTM    | S2_head    |         0.5  |         6 | 6.649 |
| LSTM    | S2_head    |         0.5  |        24 | 7.103 |
| LSTM    | S2_head    |         1    |         1 | 3.031 |
| LSTM    | S2_head    |         1    |         6 | 6.555 |
| LSTM    | S2_head    |         1    |        24 | 7.018 |
| LSTM    | S3         |         0.25 |         1 | 3.224 |
| LSTM    | S3         |         0.25 |         6 | 7.554 |
| LSTM    | S3         |         0.25 |        24 | 8.396 |
| LSTM    | S3         |         0.5  |         1 | 3.142 |
| LSTM    | S3         |         0.5  |         6 | 7.135 |
| LSTM    | S3         |         0.5  |        24 | 7.811 |
| LSTM    | S3         |         1    |         1 | 3.093 |
| LSTM    | S3         |         1    |         6 | 6.375 |
| LSTM    | S3         |         1    |        24 | 7.16  |

## G2-48 – Khí tượng thật tại t+h (c_oracle) vs thiết lập chính (c)

| model   |   horizon |     c |   c_oracle |
|:--------|----------:|------:|-----------:|
| GRU     |         1 | 3.083 |      3.069 |
| GRU     |         6 | 6.439 |      6.163 |
| GRU     |        24 | 7.217 |      6.668 |
| LSTM    |         1 | 3.081 |      3.041 |
| LSTM    |         6 | 6.621 |      6.111 |
| LSTM    |        24 | 7.136 |      6.492 |

## Chuẩn bị G3-10 – So với bài [2] (TB tầm 1..24). Lưu ý: KHÁC tập test và cách chia nên chỉ tham khảo

| source                                              | model        | ablation   |   MAE_avg24 |   RMSE_avg24 |
|:----------------------------------------------------|:-------------|:-----------|------------:|-------------:|
| Nhóm (test 03–06/2022)                              | GRU          | a          |       6.225 |        9.528 |
| Nhóm (test 03–06/2022)                              | GRU          | c          |       6.644 |       10.105 |
| Nhóm (test 03–06/2022)                              | LSTM         | a          |       6.244 |        9.535 |
| Nhóm (test 03–06/2022)                              | LSTM         | c          |       6.755 |       10.042 |
| Nhóm (test 03–06/2022)                              | Seq2Seq-GRU  | c          |       6.869 |       10.163 |
| Nhóm (test 03–06/2022)                              | Seq2Seq-LSTM | c          |       6.788 |       10.04  |
| Nhóm (test 03–06/2022)                              | persistence  | -          |       8.123 |       12.521 |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | CNN-LSTM     | chỉ PM2.5  |       6.65  |        8.86  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | Prophet      | chỉ PM2.5  |       5.89  |        8.47  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | SGDRegressor | chỉ PM2.5  |       5.75  |        7.74  |
| Bài [2] Table 5 (bộ con 3 tháng 2021, TB theo trạm) | XGBoost      | chỉ PM2.5  |       6.28  |        8.73  |
