# G2-49. Kiểm tra kết quả LSTM / GRU / Seq2Seq

Sinh bởi `python -m src.models.rnn_check` lúc 2026-12-03T22:43:20.

- Bộ dữ liệu: `data_version=v1.0`, `data_fp=64e5f72caeab`, khí tượng `era5_seamless`
- Lần chạy: 132 (cần 132 cho các nhóm rq1, rolling, rq2, seq2seq, rq3, curve, oracle), file dự đoán đọc được: 132
- Thiết bị: {'cuda': 132}
- Đối chiếu y_true với hcm_schema local: có
- Khớp bản dữ liệu nhóm đã khoá (`data/DATA_LOCK.json`): CÓ
- **Kết luận: ĐẠT** (0 lỗi, 0 cảnh báo)

## Độ phủ cấu hình

| group   | model        |   cần |   có |
|:--------|:-------------|------:|-----:|
| curve   | GRU          |    24 |   24 |
| curve   | LSTM         |    24 |   24 |
| oracle  | GRU          |     3 |    3 |
| oracle  | LSTM         |     3 |    3 |
| rolling | GRU          |    12 |   12 |
| rolling | LSTM         |    12 |   12 |
| rq1     | GRU          |     3 |    3 |
| rq1     | LSTM         |     3 |    3 |
| rq2     | GRU          |     9 |    9 |
| rq2     | LSTM         |     9 |    9 |
| rq3     | GRU          |    12 |   12 |
| rq3     | LSTM         |    12 |   12 |
| seq2seq | Seq2Seq-GRU  |     3 |    3 |
| seq2seq | Seq2Seq-LSTM |     3 |    3 |
