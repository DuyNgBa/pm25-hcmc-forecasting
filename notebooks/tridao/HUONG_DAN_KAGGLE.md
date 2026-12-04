# Hướng dẫn chạy GĐ2 (LSTM/GRU) trên Kaggle – TV2

Notebook: `notebooks/tridao/rnn_colab_kaggle.ipynb`. Dữ liệu `data-v1.0` đã chốt và có bản khoá `data/DATA_LOCK.json`. Nhánh: `Tridao`.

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

1. **Không cần GitHub token**: repo `DuyNgBa/pm25-hcmc-forecasting` là public, notebook tự `git clone` nhánh `Tridao` qua HTTPS.
2. **Kaggle:** *Create → New Notebook → File → Import notebook* → chọn file `.ipynb` trên.
   - *Settings → Accelerator: **GPU T4 x2***; *Internet: On* (cần xác minh số điện thoại).
3. Sửa ô 1: `CELL = 'lstm'` (tài khoản A) hoặc `'gru'` (tài khoản B).

## 2. Chạy

*Save Version → **Save & Run All (Commit)*** để chạy nền, có thể tắt trình duyệt. Notebook **dừng ngay** nếu:
- không có GPU (chỉ có 1 GPU thì vẫn chạy nhưng lâu gấp đôi);
- clone GitHub lỗi (Internet tắt, repo chuyển private) mà không có repo trong *Add Input*, sai nhánh, hoặc nhánh thiếu `data/DATA_LOCK.json` / `src/models/rnn_merge.py`;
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

## 4. Tối ưu GĐ2 (03/12/2026): thử sơ bộ trước, rồi chạy lại toàn bộ

Phương án chốt: `đồ án/roadmap_toi_uu_GD2.md`. Có hai lượt Kaggle:

### Bước 3: thử sơ bộ (notebook `rnn_pilot_kaggle.ipynb`, khoảng 10–15 phút mỗi tài khoản)

1. Ở máy local: commit + push code tối ưu lên `Tridao` (xem lệnh trong tin nhắn / `handoff.md`).
2. Kaggle tài khoản A: *New Notebook → File → Import Notebook* → chọn `notebooks/tridao/rnn_pilot_kaggle.ipynb`.
   Ô đầu tiên: `CELL = 'lstm'`. *Settings*: *Internet: On*, *Accelerator: GPU T4 x2*.
3. Kaggle tài khoản B: làm giống hệt, nhưng `CELL = 'gru'`.
4. Cả hai: **Save Version → Save & Run All (Commit)**. Notebook tự: clone `Tridao` → dựng dữ liệu → so DATA_LOCK →
   pytest → 12 lần train (4 tổ hợp × 3 seed) trên 2 GPU → in bảng val → nén `rnn_pilot_<cell>.zip`.
5. Xong: mở version vừa chạy → tab *Output* → tải `rnn_pilot_lstm.zip` (A) và `rnn_pilot_gru.zip` (B)
   về `đồ án/kaggle_downloads/pilot/`.
6. Ở máy local (không train), trong thư mục repo:
   ```powershell
   $env:PYTHONUTF8 = "1"
   Expand-Archive ..\kaggle_downloads\pilot\rnn_pilot_lstm.zip -DestinationPath ..\kaggle_downloads\pilot\lstm -Force
   Expand-Archive ..\kaggle_downloads\pilot\rnn_pilot_gru.zip -DestinationPath ..\kaggle_downloads\pilot\gru -Force
   ```
   Rồi báo Claude: Claude gộp 2 file `results/pilot/rnn_pilot.csv`, chạy `python -m src.models.rnn_pilot --summary`
   và (khi Trí đồng ý) `--summary --apply` để ghi lựa chọn vào `configs/rnn.yaml -> hpo.fixed`.

Lỗi thường gặp: *"rnn_pilot chỉ chạy trên GPU"* → chưa bật GPU; *"Nhánh Tridao thiếu ['src/models/rnn_pilot.py']"* →
chưa push; *"Dữ liệu dựng trên Kaggle KHÁC bản nhóm đã khoá"* → nhánh/commit sai, đừng chạy tiếp.

### Bước 5: chạy lại toàn bộ (notebook chính `rnn_colab_kaggle.ipynb`, `FRESH = True`)

Sau khi `hpo.fixed` đã được ghi và push: chạy notebook chính như mục 2 (A = `lstm`, B = `gru`). HPO chạy lại với
vùng tìm mới (L 12/24/48, weight_decay, dropout ≤ 0,5) vì `hpo_fp` đổi; rồi 132 lần chạy. Mỗi lần chạy giờ lưu thêm
dự đoán **val** (`results/preds/<run_id>__val.parquet`) và cột `val_MAE_h1/h6/h24` trong `results/runs/rnn_runs.csv`.
Gộp và kiểm tra như mục 3.

**Lưu ý:** từ khi sửa `configs/rnn.yaml` (03/12/2026), `rnn_check` trên bảng cũ sẽ báo siêu tham số khác `best`; đó là
bình thường cho tới khi chạy lại. Bảng cũ vẫn nằm trong commit `9e7cce8`.
