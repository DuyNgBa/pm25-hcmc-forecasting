# Hướng dẫn chạy GĐ2 (LSTM/GRU) trên Kaggle – TV2

Notebook: `notebooks/tridao/rnn_colab_kaggle.ipynb`. Dữ liệu `data-v1.0` đã chốt và có bản khoá `data/DATA_LOCK.json`. Nhánh: `Tridao-gd2`.

**Nguyên tắc:** mọi phần nặng (HPO, train, dự đoán) chạy trên **Kaggle GPU T4 x2**, không chạy trên máy local. Máy local chỉ dựng dữ liệu, chạy test, gộp kết quả, kiểm tra và tổng hợp bảng.

## 0. Chia việc

| | Tài khoản A | Tài khoản B |
|---|---|---|
| Ô 1 | `CELL = 'lstm'` | `CELL = 'gru'` |
| HPO (G2-33) | 30 lần thử LSTM: GPU 0 và GPU 1 mỗi GPU 15 lần | 30 lần thử GRU, tương tự |
| Thí nghiệm | 66 lần chạy LSTM + Seq2Seq-LSTM, chia đôi cho 2 GPU | 66 lần chạy GRU + Seq2Seq-GRU |
| Output | `rnn_results_lstm.zip`, `rnn_checkpoints_lstm.zip` | `rnn_results_gru.zip`, `rnn_checkpoints_gru.zip` |

Hai tài khoản **chạy cùng lúc**, không cần chờ nhau. Ước tính mỗi tài khoản 1–3 giờ GPU; bản cũ chạy trên CPU mất khoảng 5,5 giờ cho 60 lần chạy. Kaggle cho 30 giờ GPU/tuần mỗi tài khoản, mỗi phiên tối đa 12 giờ.

## 1. Chuẩn bị (mỗi tài khoản, một lần)

1. **Token GitHub chỉ đọc** (dùng chung cho 2 tài khoản được): GitHub → *Settings → Developer settings → Fine-grained tokens → Generate*. Chọn *Only select repositories* → `DuyNgBa/pm25-hcmc-forecasting`, *Contents: Read-only*, hạn 7–30 ngày. Nếu không chọn được repo, nhờ Duy duyệt token.
2. **Kaggle:** *Create → New Notebook → File → Import notebook* → chọn file `.ipynb` trên.
   - *Add-ons → Secrets* → `GITHUB_TOKEN` → bật cho notebook.
   - *Settings → Accelerator: **GPU T4 x2***; *Internet: On* (cần xác minh số điện thoại).
3. Sửa ô 1: `CELL = 'lstm'` (tài khoản A) hoặc `'gru'` (tài khoản B).

## 2. Chạy

*Save Version → **Save & Run All (Commit)*** để chạy nền, có thể tắt trình duyệt. Notebook **dừng ngay** nếu:
- không có GPU (chỉ có 1 GPU thì vẫn chạy nhưng lâu gấp đôi);
- thiếu token, sai nhánh, hoặc nhánh thiếu `data/DATA_LOCK.json` / `src/models/rnn_merge.py`;
- dữ liệu dựng trên Kaggle **khác bản khoá** `data/DATA_LOCK.json`;
- bất kỳ lệnh dựng dữ liệu, test, HPO hay thí nghiệm nào lỗi (log ở `logs/`);
- `best` sau HPO không gắn đúng `data_fp` hoặc chưa đủ 30 lần thử.

Theo dõi trong log: mỗi 2 phút (HPO) hoặc 10 phút (thí nghiệm) notebook in dòng cuối của log từng GPU.

**Bị ngắt giữa chừng:** tải `rnn_results_<cell>.zip` + `rnn_checkpoints_<cell>.zip` của phiên trước → tạo Dataset → *Add Input* → chạy lại. Notebook chỉ khôi phục kết quả của **đúng CELL** và chỉ bỏ qua lần chạy cùng dấu vân tay dữ liệu và cấu hình.

## 3. Gộp 2 tài khoản và kiểm tra (máy local, không train)

Tải `rnn_results_lstm.zip` và `rnn_results_gru.zip` về thư mục gốc repo, rồi chạy:

```powershell
$env:PYTHONUTF8 = "1"
python -m src.models.rnn_merge rnn_results_lstm.zip rnn_results_gru.zip --dry-run
python -m src.models.rnn_merge rnn_results_lstm.zip rnn_results_gru.zip
python -m src.models.rnn_check --require-gpu
python -m src.models.rnn_report
```

- `rnn_merge` tự cất `results/rnn.csv`, `rnn_runs.csv` cũ vào `results/archive/before_merge_<thời điểm>/`, ghép bảng, chép dự đoán và lịch sử HPO, ghi `best.lstm` + `best.gru` vào `configs/rnn.yaml`. Script dừng nếu 2 tài khoản chạy trên dữ liệu khác nhau hoặc khác bản khoá.
- `rnn_check` phải in **ĐẠT** (đủ 132 lần chạy).
- Đầu `reports/rnn/summary.md` phải ghi **"KẾT QUẢ CHÍNH THỨC"** thì mới chép số sang `reports/rnn/g2_50_muc_bao_cao_lstm_gru.md` mục 4.
- Sau khi có `best` chính thức, xoá 2 dòng chú thích "best hiện tại: … THỬ NGHIỆM" phía trên `best:` trong `configs/rnn.yaml`.
- `rnn_checkpoints_*.zip` (trọng số) giữ lại cho demo web G3-28. `rnn_preds_h24_*.zip` chỉ cần cho G3-10.
