# Thử sơ bộ trước khi chạy lại GĐ2: loss × embedding trạm (VAL, không dùng test)

Tạo lúc 03/12/2026 16:58 bằng `python -m src.models.rnn_pilot --summary`. S0, ablation (c), siêu tham số best.<cell> hiện tại, 3 seed. Điểm = (val MAE t+6 + t+24) / 2. Chọn tổ hợp đơn giản nhất trong khoảng 0.10 µg/m³ so với tổ hợp tốt nhất.

| cell | loss | emb | val MAE t+1 | t+6 | t+24 | TB 1..24 | điểm | seed | best epoch |
|---|---|---|---|---|---|---|---|---|---|
| gru | mse_log | 0 | 3.960 ± 0.067 | 8.052 ± 0.162 | 8.143 ± 0.107 | 7.887 ± 0.092 | 8.098 | 3 | 2 |
| gru | huber_ug | 4 | 3.906 ± 0.016 | 8.086 ± 0.123 | 8.314 ± 0.198 | 7.971 ± 0.048 | 8.200 | 3 | 4 |
| gru | mse_log | 4 | 3.963 ± 0.029 | 8.101 ± 0.223 | 8.414 ± 0.107 | 7.997 ± 0.133 | 8.258 | 3 | 3 |
| gru | huber_ug | 0 | 3.958 ± 0.019 | 8.168 ± 0.101 | 8.447 ± 0.200 | 8.091 ± 0.074 | 8.307 | 3 | 3 |
| lstm | mse_log | 4 | 3.972 ± 0.035 | 8.223 ± 0.071 | 8.269 ± 0.098 | 8.047 ± 0.071 | 8.246 | 3 | 3 |
| lstm | mse_log | 0 | 3.958 ± 0.024 | 8.313 ± 0.157 | 8.269 ± 0.184 | 8.051 ± 0.099 | 8.291 | 3 | 4 |
| lstm | huber_ug | 0 | 3.948 ± 0.004 | 8.252 ± 0.028 | 8.373 ± 0.119 | 8.071 ± 0.064 | 8.313 | 3 | 6 |
| lstm | huber_ug | 4 | 3.953 ± 0.033 | 8.361 ± 0.034 | 8.300 ± 0.163 | 8.157 ± 0.012 | 8.331 | 3 | 4 |

## Lựa chọn

- **gru**: loss = `mse_log`, station_emb = 0 (điểm 8.0976, cách cũ 8.0976; giữ cách cũ: không tổ hợp nào tốt hơn quá 0.10)
- **lstm**: loss = `mse_log`, station_emb = 0 (điểm 8.291, cách cũ 8.291; giữ cách cũ: không tổ hợp nào tốt hơn quá 0.10)
