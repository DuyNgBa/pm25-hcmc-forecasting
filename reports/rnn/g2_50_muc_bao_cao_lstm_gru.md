# Mạng hồi quy LSTM / GRU (G2-50 – TV2 Minh Trí)

> **Trạng thái (03/12/2026): HOÀN CHỈNH.** Mục 1–3 mô tả phương pháp, đúng với code trong `src/models/` và module chung `src/data/`. Mục 4 là kết quả **chính thức**: 132 lần chạy GPU trên `data-v1.0`, đã qua `rnn_check` (G2-49), bảng nằm trong commit `9e7cce8`. Phụ lục A chỉ còn giá trị lịch sử (bị thay bởi mục 4).
> Đơn vị µg/m³. Số thập phân dùng dấu phẩy.

## 1. Bài toán, dữ liệu và cách đánh giá

### 1.1. Đầu vào và đầu ra

Tại mỗi trạm s và mỗi **gốc dự báo t** (một giờ cụ thể):

- **Đầu vào** `x`: ma trận L × F gồm F đặc trưng tại các giờ t−L+1, …, t (L giờ gần nhất, tính cả t). L ∈ {24, 48, 72}, chọn bằng tối ưu siêu tham số (mục 2.4).
- **Đầu ra** `ŷ`: PM2.5 tại **cả 24 giờ tới** t+1, …, t+24, tính trong **một lần chạy** mô hình. Báo cáo chính ở t+1, t+6, t+24 (quy ước chung). Dự đoán đủ 24 tầm được lưu thêm để tính "TB tầm 1..24" khi so với bài [2] (G3-10).

Mỗi cửa sổ chỉ lấy trong **một trạm**, không vắt qua hai trạm hay hai thành phố (`src/data/windows.py`, có test).

### 1.2. Đặc trưng theo từng thiết lập ablation (RQ2)

| Thiết lập | Đặc trưng (F) | Số kênh |
|---|---|---|
| (a) | PM2.5 đã chuẩn hoá `pm25_z` + sin/cos giờ trong ngày + sin/cos thứ trong tuần | 5 |
| (b) | (a) + nhiệt độ, độ ẩm **cảm biến HealthyAir** + 2 kênh cờ "thiếu" cho hai cột này | 9 |
| (c) | (a) + 10 biến **Open-Meteo** (`era5_seamless`): nhiệt độ, độ ẩm, điểm sương, tốc độ gió, gió u, gió v, mưa, mưa 6 giờ, mưa 24 giờ, áp suất | 15 |
| (d) | (c) + PM2.5 (z) của 5 trạm gần nhất cùng giờ + 5 kênh cờ "thiếu" | 25 |
| (c-oracle), G2-48 | (c) + khí tượng **thật** tại t+1..t+24 (10 biến × 24 giờ), mô phỏng "dự báo thời tiết hoàn hảo" | 15 + khối tương lai |

Khi một đặc trưng phụ bị thiếu, giá trị được điền 0 (bằng mức trung bình sau chuẩn hoá) và kênh cờ tương ứng bằng 1. Chỉ **PM2.5 đầu vào** là bắt buộc: cửa sổ có PM2.5 thiếu ở bất kỳ giờ nào trong L giờ đầu vào thì bị bỏ (giờ nội suy ≤ 3 giờ của TV1 vẫn được dùng). Nhờ quy tắc này, **mọi thiết lập (a)–(d) có cùng tập cửa sổ**, nên so sánh giữa chúng là công bằng.

Thiết lập chính (RQ1, LSTM vs GRU, Seq2Seq, RQ3) dùng **(c)**.

### 1.3. Chia dữ liệu (theo thời gian, không xáo trộn)

| Tập | TP.HCM | Bắc Kinh (chỉ để pretrain, RQ3) |
|---|---|---|
| Train | 23/02/2021 – 31/12/2021 | 01/03/2013 – 29/02/2016 |
| Val | 01/2022 – 02/2022 | 01/03/2016 – 28/02/2017 |
| Test | 01/03/2022 – 21/06/2022 | không có (Bắc Kinh không bao giờ vào test) |

- Một cửa sổ thuộc tập X khi **mọi giờ mục tiêu** t+1..t+24 nằm trong X. Với **train**, cả L giờ đầu vào cũng phải nằm trong train. Với val/test, đầu vào được lấy lịch sử trước đó, giống như khi dự báo thật.
- **Rolling-origin** (G2-35): 4 fold mở rộng dần. Mỗi fold có val 1 tháng và test 2 tháng, phủ liên tục 11/2021 → 06/2022 (gồm cả đỉnh mùa khô mà test chính không có).
- **Đường cong dữ liệu** (G2-45): giữ 50% hoặc 25% train TP.HCM, lấy **đoạn liên tục cuối** của train (sát val), mô phỏng "trạm mới lắp".
- **Tập đánh giá chung:** val/test chỉ giữ các gốc t hợp lệ với L = 72. Vì vậy mọi mô hình của nhóm, mọi L và mọi ablation được chấm trên **đúng cùng tập giờ** với persistence.

Số cửa sổ trên `data-v1.0` (ablation c; khớp cột `n_train`, `n_test` trong `results/runs/rnn_runs.csv`):

| L | Train | Val | Test |
|---|---|---|---|
| 24 | 26.910 | 7.298 | 10.326 |
| 48 | 23.240 | 7.298 | 10.326 |
| 72 | 20.264 | 7.298 | 10.326 |

L nhỏ thì có nhiều cửa sổ train hơn (cần ít giờ lịch sử liên tục hơn), còn val/test luôn giống nhau. HPO chọn L = 24 cho cả hai cell (mục 2.5), nên mọi kết quả ở mục 4 dùng hàng L = 24. Bắc Kinh (L = 24): 305.261 cửa sổ train, 101.719 cửa sổ val.

Với L = 24: đường cong dữ liệu có 13.437 cửa sổ train (50%) và 8.815 (25%); số này lớn hơn 1/2 và 1/4 của 26.910 vì đoạn liên tục ít bị gián đoạn bởi giờ thiếu. Rolling-origin có 17.368 / 22.839 / 31.226 / 38.591 cửa sổ train và 5.890 / 7.298 / 5.965 / 4.361 cửa sổ test ở fold 1 → 4.

### 1.4. Chuẩn hoá và chống rò rỉ

- **PM2.5:** z = (log(1 + PM2.5) − μ_s) / σ_s, trong đó μ_s và σ_s tính **riêng cho từng trạm** s, **chỉ trên giờ đo thật của tập train**. Log nén đuôi phải (PM2.5 lệch phải mạnh). Z-score theo trạm bỏ mức nền riêng của trạm, nên mô hình học **hình dạng biến động**. Đây cũng là phần có thể chuyển giao giữa Bắc Kinh (TB ~80) và TP.HCM (TB ~21).
- **Khí tượng:** chuẩn hoá theo từng thành phố, trên train. Nhiệt độ, độ ẩm, điểm sương, áp suất, tốc độ gió dùng z-score. Gió u/v chỉ chia độ lệch chuẩn (giữ dấu = hướng gió). Mưa dùng log(1 + x) rồi chia độ lệch chuẩn (0 mm vẫn là 0).
- **Fit lại cho từng lần chia:** mỗi fold rolling-origin và mỗi mức 50%/25% đều fit lại scaler trên train của chính nó. Toàn bộ nằm trong một hàm chung `prepare()` của nhóm, nên không thể vô tình fit trên toàn bộ dữ liệu.
- **Không nhìn trước:** đặc trưng cuộn (mưa 6/24 giờ…) chỉ dùng giờ ≤ t (test G1-39). Trạm lân cận chỉ lấy giá trị cùng giờ trong cửa sổ đầu vào. Khí tượng tương lai chỉ có ở thiết lập phụ G2-48.
- **Đổi ngược:** dự đoán z được đổi về µg/m³ bằng exp(z·σ_s + μ_s) − 1 rồi mới tính độ đo.

### 1.5. Độ đo

MAE, RMSE, R² và MAE trên giờ ô nhiễm cao (> 35,4 µg/m³), tính trên µg/m³ và **chỉ trên giờ đo thật** (bỏ giờ thiếu và giờ nội suy). Mỗi kết quả kèm số giờ `n`; `n` phải bằng `n` của persistence ở cùng tập và cùng tầm (`src/models/rnn_check.py` kiểm tra). Ngoài ra có độ chính xác và macro-F1 của mức AQI quy đổi (hàm chung `src/eval/`).

## 2. Mô hình và huấn luyện

### 2.1. Dự báo trực tiếp nhiều bước: LSTM (G2-29), GRU (G2-30)

```
x (L × F) → RNN nhiều lớp (LSTM hoặc GRU) → trạng thái ẩn ở giờ t (h_L) → Dropout → Linear(hidden → 24) → Δ(1..24)
ŷ(t+k) = y(t) + Δk          (y(t) = PM2.5 dạng z tại gốc t, k = 1..24)
```

- Encoder là LSTM hoặc GRU nhiều lớp, có dropout giữa các lớp (khi số lớp > 1). Chỉ dùng trạng thái ẩn ở bước cuối.
- Một lớp tuyến tính sinh **cả 24 tầm cùng lúc**, nên không có tích luỹ sai số giữa các tầm.
- GRU có 3 cổng và LSTM có 4 cổng, nên với cùng kích thước thì GRU ít tham số hơn khoảng 25%. Kích thước thực tế do HPO chọn riêng cho từng cell.

### 2.2. Encoder–decoder (Seq2Seq, G2-31)

```
Encoder RNN đọc x → trạng thái (h, c)
Decoder RNN (cùng loại cell, cùng số lớp, cùng hidden) chạy 24 bước:
   đầu vào bước k = dự báo bước k−1 (bước đầu = y(t)) [+ khí tượng thật tại t+k nếu là c-oracle]
   ŷ(t+k) = ŷ(t+k−1) + δk,   δk = Linear(hidden → 1)
```

- Khi train dùng **teacher forcing**: ở mỗi bước, với xác suất p, đầu vào bước sau là **giá trị thật** thay cho dự báo (nếu giá trị thật có; thiếu thì vẫn dùng dự báo). p giảm tuyến tính từ 0,5 về 0 trong nửa đầu số epoch tối đa. Khi đánh giá thì không dùng teacher forcing.
- Seq2Seq dùng lại **bộ siêu tham số của dự báo trực tiếp cùng cell** (không tối ưu riêng). Nhờ vậy G2-47 so được "cách sinh đầu ra" khi mọi yếu tố khác giữ nguyên.

### 2.3. Kết nối phần dư (residual)

Cả hai kiến trúc dự báo **độ thay đổi so với PM2.5 tại t** thay vì mức tuyệt đối. Vì y ở dạng z = (log(1+x) − μ)/σ, một Δ trong không gian z tương ứng với một **tỉ lệ** tăng/giảm của (1 + PM2.5). Nếu mô hình chưa học được gì (Δ = 0), dự báo đúng bằng persistence. Mô hình chỉ phải học **phần lệch khỏi persistence**, nên khó overfit hơn. Đầu vào không đổi, nên so sánh với mô hình khác của nhóm vẫn công bằng.

Lý do chọn: ở lượt chạy thử đầu tiên (v1, không residual), mô hình overfit sau 2–3 epoch. Trên **val**, MAE tốt nhất qua 30 lần thử là 8,04 (v1) so với 7,93 (residual, LSTM). Kết quả v1 được giữ ở `results/archive/rnn_v1_no_residual/`. Lựa chọn này dựa trên **val**, không dựa trên test.

### 2.4. Hàm mất mát, mask và vòng huấn luyện (G2-28)

- **Loss:** MSE trong không gian z, **chỉ tính trên các mục tiêu có giá trị** (mask = mục tiêu không thiếu). Cửa sổ được giữ khi trong 24 giờ tới có **ít nhất 1 giờ đo thật**; các giờ mục tiêu thiếu không đóng góp vào loss.
  - **Nhãn chỉ đo thật** (`configs/rnn.yaml` → `target_mask: real`, chốt 03/12/2026): giờ PM2.5 **nội suy** (khoảng trống ≤ 3 giờ, nội suy tuyến tính hai phía) **không** được dùng làm mục tiêu khi train, early stopping và HPO, giống nhãn khi đánh giá. Trên `data-v1.0` điều này bỏ 0,41% mục tiêu train và 0,19% mục tiêu val. Số cửa sổ không đổi, nên tập đánh giá vẫn trùng với persistence, LightGBM và PatchTST. Giờ nội suy ở quá khứ (≤ t) vẫn được dùng làm **đầu vào**.
  - Hạn chế còn lại, chung cho **mọi** mô hình của nhóm (kể cả persistence): khi PM2.5 tại gốc t là giá trị nội suy (0,5% gốc test), đầu vào chứa thông tin của giá trị đo ở t+1..t+3. Ảnh hưởng tới MAE persistence ≤ 0,015 µg/m³. Không sửa ở module chung vì `data-v1.0` đã khoá và các thành viên khác đã chạy xong trên tập gốc t này.
- **Tối ưu:** AdamW (weight decay 1e-5), learning rate và batch size do HPO chọn, cắt gradient ở chuẩn 1,0. Learning rate giảm một nửa khi loss val không giảm trong 3 epoch.
- **Early stopping:** sau mỗi epoch, tính cùng loss có mask trên **val** (tập gốc t chung). Dừng khi val không cải thiện quá 1e-4 trong **8 epoch** liên tiếp (tối đa 60 epoch), rồi **nạp lại trọng số của epoch tốt nhất**. Checkpoint tốt nhất được lưu ở `checkpoints/rnn/`.
- **Seed:** 42, 43, 44 cho **mọi** nhóm thí nghiệm (66 lần chạy mỗi cell, 132 tổng cộng). Seed cố định cả Python, NumPy, PyTorch và bật chế độ cuDNN tất định; trên GPU vẫn có thể lệch rất nhỏ giữa các lần chạy.

### 2.5. Tối ưu siêu tham số (G2-33)

Optuna, sampler TPE (seed 42), **30 lần thử trên val** cho mỗi cell, ablation (c), chiến lược S0, seed 42. Mục tiêu là **MAE trên val (µg/m³), gộp 24 tầm, chỉ giờ đo thật**. Tập test không được dùng ở bước này. Mỗi lần thử train tối đa 40 epoch, early stopping 6 epoch.

| Siêu tham số | Không gian tìm |
|---|---|
| L (giờ lịch sử) | {24, 48, 72} |
| hidden | {32, 64, 128} |
| Số lớp | {1, 2, 3} |
| dropout | [0; 0,4] |
| learning rate | [3e-4; 3e-3], thang log |
| batch size | {128, 256, 512} |

Bộ tốt nhất được ghi vào `configs/rnn.yaml` → `best`, **kèm dấu vân tay dữ liệu** (`data_fp`). Mọi thí nghiệm sau đó tự dùng bộ này. Ablation (a), (b), (d) dùng lại bộ của (c) (không tối ưu riêng, giữ ngân sách chung 30 lần thử).

Bộ tốt nhất trên `data-v1.0` (`hpo_fp = f406a22587d1`, 2 worker × 15 lần thử trên 2 GPU T4):

| Cell | L | hidden | Số lớp | dropout | learning rate | batch | Số tham số (c) | MAE val (1 seed) |
|---|---|---|---|---|---|---|---|---|
| LSTM | 24 | 64 | 2 | 0,123 | 6,57e-4 | 256 | 55.576 | 7,901 |
| GRU | 24 | 64 | 2 | 0,253 | 2,49e-3 | 256 | 42.072 | 7,713 |

Hai cell hội tụ về cùng kiến trúc: lịch sử 24 giờ, mạng nhỏ. Lịch sử dài hơn (48, 72 giờ) không giúp, một phần vì có ít cửa sổ train hơn (mục 1.3). Lịch sử trong các lần thử: `results/hpo/*_trials.csv`.

### 2.6. Các chiến lược dùng dữ liệu Bắc Kinh (RQ3, G2-40 → G2-45)

Chỉ áp dụng cho dự báo trực tiếp, ablation (c). Cả hai thành phố dùng chung lược đồ và chung nguồn khí tượng Open-Meteo.

| Chiến lược | Cách làm trong code |
|---|---|
| S0 | Chỉ train trên TP.HCM (thiết lập chính) |
| S1 zero-shot | Train trên Bắc Kinh (tối đa 15 epoch, early stopping 3 epoch theo val Bắc Kinh), test thẳng trên TP.HCM |
| S2 fine-tune toàn bộ | Lấy mô hình S1, train tiếp mọi tham số trên train TP.HCM với learning rate × 0,3 |
| S2 chỉ lớp cuối | Như trên nhưng đóng băng encoder, chỉ train lớp Linear cuối |
| S3 train chung | Gộp cửa sổ hai thành phố, thêm kênh `is_hcm` (1 = TP.HCM). Mỗi epoch lấy mẫu có hoàn lại 50% TP.HCM, 50% Bắc Kinh, số mẫu = 2 × số cửa sổ train TP.HCM. Early stopping theo val TP.HCM |

Đường cong dữ liệu chạy S0, S2 toàn bộ, S2 chỉ lớp cuối và S3 ở 50% và 25% train TP.HCM. Pretrain Bắc Kinh mất khoảng 21–23 giây trên T4.

**Hạn chế đã biết:** S2 chỉ lớp cuối dùng chung learning rate × 0,3 và tối đa 60 epoch. Với LSTM, cả 9 lần chạy đều đạt epoch tốt nhất = 60, tức **chưa hội tụ** (mục 4.6). Checkpoint pretrain Bắc Kinh được dùng chung giữa S1, S2 và đường cong dữ liệu. Tên file checkpoint gắn với dấu vân tay dữ liệu và cấu hình huấn luyện, nên không dùng nhầm checkpoint của dữ liệu cũ.

### 2.7. Tái lập và chống dùng nhầm kết quả cũ

- Mỗi lần chạy có `run_id` tính từ cấu hình **và** `data_version` + **dấu vân tay nội dung dữ liệu** (`data_fp`, băm hai bảng lược đồ chung TP.HCM và Bắc Kinh) + dấu vân tay mục huấn luyện của `configs/rnn.yaml`. Dữ liệu đổi (kể cả khi quên đổi `data_version`) thì `run_id` đổi. Khi đó kết quả, checkpoint pretrain và lần thử Optuna cũ **không** bị dùng lại.
- `rnn_experiments` **dừng** nếu `best` trong `configs/rnn.yaml` được tối ưu trên dữ liệu khác.
- `rnn_report` chỉ tổng hợp **một** bộ dữ liệu. Nó chỉ ghi "chính thức" khi dữ liệu của mọi lần chạy **khớp bản khoá của nhóm** `data/DATA_LOCK.json` (so `raw_fp`, `hcm_fp`, `beijing_fp`, `data_version = v1.0`) **và** `rnn_check` đạt. Chỉ ghi `v1.0` trong config thì chưa đủ.
- `rnn_check` (G2-49) kiểm tra: đủ cấu hình/seed/tầm; file dự đoán đúng format; **cùng tập (trạm, gốc t, tầm) và cùng y_true từng dòng với persistence**; y_true = PM2.5 đo thật tại t+h trong dữ liệu; độ đo tính lại từ dự đoán khớp bảng kết quả.

## 3. Đề xuất, quy ước chung và lựa chọn riêng của TV2

| Nội dung | Đề xuất (PDF v1) | Quy ước chung trong code chung (TV3 + recheck của nhóm trưởng) | Lựa chọn của TV2 (chốt 03/12/2026) |
|---|---|---|---|
| Chia dữ liệu | train 23/02–31/12/2021, val 01–02/2022, test 03–06/2022 + rolling-origin | Như đề xuất; test kết thúc 21/06/2022; 4 fold cụ thể (`configs/data.yaml`) | – |
| Cửa sổ | L = 24, thử thêm 48 và 72 | L ∈ {24, 48, 72}, H = 24; tập đánh giá chung theo L = 72 | Chọn L bằng HPO trong {24, 48, 72} |
| Đầu ra DL | Dự báo cả chuỗi 1–24 giờ cùng lúc | Báo cáo t+1, t+6, t+24 | Lưu thêm đủ 24 tầm (`*_h24.parquet`) để so với bài [2] |
| Chuẩn hoá | Fit trên train | log1p + z-score theo trạm; khí tượng theo thành phố | – |
| Khí tượng | Open-Meteo dùng chung 2 thành phố | `models=era5_seamless` (recheck 22/11/2026) | – |
| Ngân sách HPO | "Ví dụ 30 lần thử trên val" | 30 lần thử trên val (PatchTST cũng vậy) | 30 lần thử Optuna TPE cho mỗi cell, mục tiêu MAE val TB 24 tầm, tối ưu trên (c), dùng lại cho a/b/d, Seq2Seq, rolling, RQ3. Chạy 2 worker song song trên 2 GPU (sampler seed 42 và 43, mỗi worker 15 lần thử) |
| Seed | – | `seed = 42`; mô hình học sâu thêm 43, 44 (README) | **3 seed (42/43/44) cho mọi nhóm** (RQ1, rolling-origin, RQ2, Seq2Seq, RQ3, đường cong dữ liệu, G2-48), giống PatchTST (TV3) và LightGBM (TV1) |
| Nhãn khi train | – | Nhãn đánh giá chỉ dùng giờ đo thật (README) | Loss train, early stopping, HPO cũng chỉ dùng giờ đo thật (`target_mask: real`) |
| Đường cong dữ liệu (G2-45) | 100/50/25% | – | S0, S2_full, S2_head, S3 × 50%, 25% (100% lấy từ RQ1/RQ3), giống PatchTST |
| Thiết lập chính | – | – | Ablation (c), S0 |
| Kiến trúc | LSTM, GRU; so seq2seq với dự báo trực tiếp | – | Kết nối phần dư cho mọi mô hình RNN |
| RQ3 | S0–S3; fine-tune toàn bộ hoặc chỉ lớp cuối; 100/50/25% | – | Pretrain 15 epoch; fine-tune lr × 0,3; S3 cân bằng 50/50 |
| Dữ liệu cuối | – | `data-v1.0` (G1-66) | Mọi số trong báo cáo lấy từ lần chạy GPU trên `data-v1.0` |

**Các lựa chọn đã chốt ngày 03/12/2026 (trước lần chạy chính thức):**
1. **Seed:** 3 seed cho mọi nhóm thí nghiệm (66 lần chạy mỗi cell, 132 tổng cộng), để so ± độ lệch chuẩn được với PatchTST và LightGBM, vốn đều chạy 3 seed ở mọi thiết lập.
2. **PM2.5 nội suy:** chọn phương án **C** của bản đề xuất (`đồ án/de_xuat_chinh_sach_noi_suy.md`): RNN chỉ học trên nhãn đo thật, **giữ nguyên** tập gốc t của module chung. Không chọn B (bỏ gốc t nội suy) vì `data-v1.0` đã khoá, baseline và kết quả của TV1/TV3 đã chạy xong trên tập gốc t hiện tại; đổi tập gốc t sẽ làm `n` lệch với cả nhóm. Rò rỉ 0,5% gốc t được ghi là hạn chế chung.
3. **Thiết lập chính:** ablation (c), S0. HPO 30 lần thử trên (c), dùng lại cho mọi thí nghiệm khác.
4. **Bản khoá dữ liệu:** `data/DATA_LOCK.json` (`data_fp = 64e5f72caeab`), dựng lại từ code tại tag `data-v1.0`; baseline khớp tuyệt đối bản của TV1.

## 4. Kết quả

Mọi số trong mục này lấy từ lần chạy chính thức trên GPU (Kaggle, Tesla T4): 132 lần chạy (66 mỗi cell; dự đoán test/fold của cả 132 lần chạy được commit ở `results/preds/`, nhật ký ở `results/runs/rnn_runs.csv`), `data-v1.0`, `data_fp = 64e5f72caeab`, khí tượng `era5_seamless`. Đầu `reports/rnn/summary.md` ghi **"KẾT QUẢ CHÍNH THỨC"**, `rnn_check` (G2-49) **đạt** (mục 4.8). Bảng nằm trong commit `9e7cce8`.

Quy ước đọc bảng: MAE (µg/m³) trên **test chính 01/03–21/06/2022**, chỉ giờ đo thật, TB ± độ lệch chuẩn qua 3 seed (42/43/44). "Skill" = (MAE persistence − MAE mô hình) / MAE persistence; skill dương nghĩa là tốt hơn persistence. Mọi mô hình được chấm trên đúng cùng tập (trạm, gốc t, tầm) với persistence (cùng `n`), nên chênh lệch trong bảng **không** do khác tập giờ.

### 4.1. RQ1: RNN so với baseline (G2-32, G2-34, G2-35)

**Test chính** (`rq1_test.csv`, `rq1_vs_baseline.csv`, ablation c, S0):

| Mô hình | MAE t+1 | MAE t+6 | MAE t+24 | MAE TB 24 tầm | Skill t+1 / t+6 / t+24 |
|---|---|---|---|---|---|
| Persistence | 3,134 | 7,928 | 8,058 | 8,123 | – |
| Trung bình theo giờ (hourly mean) | ~8,3 | ~8,3 | ~8,3 | – | âm ở mọi tầm |
| **GRU trực tiếp** | 3,083 ± 0,028 | **6,439 ± 0,125** | 7,217 ± 0,152 | **6,644** | 1,6% / **18,8%** / 10,4% |
| **LSTM trực tiếp** | 3,081 ± 0,016 | 6,621 ± 0,123 | **7,136 ± 0,051** | 6,755 | 1,7% / 16,5% / **11,4%** |
| Seq2Seq-GRU | 3,083 | 6,452 | 7,435 ± 0,506 | 6,869 | 1,6% / 18,6% / 7,7% |
| Seq2Seq-LSTM | 3,044 | 6,479 | 7,570 ± 0,303 | 6,788 | 2,9% / 18,3% / 6,1% |

RMSE của GRU: 5,23 / 9,71 / 10,82; R²: 0,794 / 0,293 / 0,150 (LSTM: R² 0,795 / 0,291 / 0,187).

Nhận xét:

1. **Ở t+1, RNN gần như chỉ ngang persistence** (hơn 1,6–1,7%, tức khoảng 0,05 µg/m³). Đây là điều dự kiến: PM2.5 có tự tương quan rất cao theo giờ, nên "giữ nguyên giá trị hiện tại" đã là dự báo rất mạnh cho 1 giờ tới. Kết nối phần dư (mục 2.3) giúp mô hình **không thua** persistence. Bản v1 không residual có LSTM t+1 = 4,41, thua rõ.
2. **Lợi thế thật nằm ở t+6 và t+24**: giảm 16–19% MAE ở t+6 và 10–11% ở t+24. Persistence xấu đi nhanh theo tầm (3,13 → 7,93 → 8,06), còn RNN học được chu kỳ ngày (sin/cos giờ) và xu hướng hồi về mức nền, nên xấu đi chậm hơn.
3. R² thấp ở t+6/t+24 (0,15–0,29) cho thấy mô hình bắt được **mức trung bình và chu kỳ** nhưng không bắt được phần lớn dao động. Trên dự đoán test, độ lệch chuẩn của ŷ chỉ khoảng **một nửa** độ lệch chuẩn của y ở t+6/t+24: dự báo bị "làm mượt", là hệ quả tự nhiên của loss MSE khi tương lai khó đoán (dự báo gần kỳ vọng có điều kiện). Hệ quả này được thấy rõ ở giờ ô nhiễm cao (mục 4.7).

**Rolling-origin, 4 fold** (`rq1_rolling.csv`, TB 4 fold, mỗi fold 3 seed):

| Fold | Train đến | Test | Số cửa sổ test | Persistence t+1 / t+6 / t+24 | GRU t+1 |
|---|---|---|---|---|---|
| 1 | 30/09/2021 | 11–12/2021 | 5.890 | 4,97 / 11,98 / 11,83 | 4,78 |
| 2 | 30/11/2021 | 01–02/2022 | 7.298 | 4,15 / 11,80 / 9,23 | 4,02 |
| 3 | 31/01/2022 | 03–04/2022 | 5.965 | 2,97 / 7,67 / 7,71 | 2,89 |
| 4 | 31/03/2022 | 05–06/2022 | 4.361 | 3,36 / 8,28 / 8,55 | 3,35 |

| TB 4 fold | MAE t+1 | MAE t+6 | MAE t+24 | Skill t+1 / t+6 / t+24 |
|---|---|---|---|---|
| Persistence | 3,863 | 9,934 | 9,328 | – |
| GRU | 3,761 | 7,652 | 7,941 | 2,6% / 23,0% / 14,9% |
| LSTM | 3,751 | 7,756 | 7,939 | 2,9% / 21,9% / 14,9% |

- Ở t+6 và t+24, **cả GRU lẫn LSTM thắng persistence ở cả 4 fold**. Kết luận RQ1 vì vậy không phụ thuộc vào một giai đoạn test cụ thể.
- Ở t+1, RNN vẫn hơn ở mọi fold nhưng khoảng cách rất nhỏ. Fold 4 (mùa mưa 05–06/2022) gần như hoà: 3,354 so với 3,360.
- Skill rolling **cao hơn** test chính (23% so với 19% ở t+6) vì fold 1–2 phủ mùa khô 11/2021–02/2022: PM2.5 cao và biến động mạnh, persistence sai nhiều (MAE t+6 khoảng 12). Test chính 03–06/2022 là giai đoạn chuyển sang mùa mưa, PM2.5 thấp và êm hơn, nên mọi mô hình có MAE nhỏ hơn và khoảng cách cũng nhỏ hơn.

### 4.2. LSTM hay GRU (G2-46)

| | GRU | LSTM |
|---|---|---|
| Số tham số | **42.072** | 55.576 (+32%) |
| Thời gian train TB (S0, T4) | **5,07 s** | 5,77 s |
| Epoch tốt nhất TB | 2,33 | 2,67 |
| Thời gian mỗi epoch | 0,49 s | – |
| MAE test t+1 / t+6 / t+24 | 3,083 / 6,439 / 7,217 | 3,081 / 6,621 / 7,136 |
| Chênh lệch GRU so với LSTM | +0,1% / **−2,7%** / +1,1% | – |

- Hai cell **không khác nhau có ý nghĩa**: chênh lệch ở cả 3 tầm đều nhỏ hơn hoặc cỡ độ lệch chuẩn giữa các seed (0,12–0,15 ở t+6/t+24). GRU nhỉnh hơn ở t+6, LSTM nhỉnh hơn ở t+24. Trên rolling-origin, hai cell cũng gần như trùng nhau (t+24: 7,941 so với 7,939).
- HPO chọn cùng kiến trúc cho hai cell (L = 24, hidden 64, 2 lớp), nên số tham số chênh nhau đúng do số cổng (GRU 3 cổng, LSTM 4 cổng).
- **Lựa chọn khuyến nghị: GRU.** Cùng độ chính xác, ít tham số hơn khoảng 24%, train nhanh hơn khoảng 12%. Chuỗi đầu vào chỉ dài 24 giờ, nên ô nhớ riêng của LSTM (vốn hữu ích cho phụ thuộc rất dài) không đem lại lợi thế.
- Mô hình rất nhỏ và hội tụ rất sớm (epoch tốt nhất 2–3, dừng sau khoảng 10–11 epoch): dữ liệu TP.HCM chỉ có khoảng 27 nghìn cửa sổ train, và phần tín hiệu học được nằm chủ yếu ở mức nền và chu kỳ ngày.

### 4.3. Seq2Seq so với dự báo trực tiếp (G2-47)

| Cell | Cách sinh đầu ra | t+1 | t+6 | t+24 | Thời gian train |
|---|---|---|---|---|---|
| GRU | Trực tiếp | 3,083 | 6,439 | **7,217 ± 0,152** | 5,1 s |
| GRU | Seq2Seq | 3,083 | 6,452 | 7,435 ± 0,506 | 53,3 s (TB hai cell) |
| LSTM | Trực tiếp | 3,081 | 6,621 | **7,136 ± 0,051** | 5,8 s |
| LSTM | Seq2Seq | **3,044** | **6,479** | 7,570 ± 0,303 | 53,3 s (TB hai cell) |

Seq2Seq train lâu gấp **9,8 lần** dự báo trực tiếp (decoder chạy tuần tự 24 bước).

- **Có dấu hiệu tích luỹ sai số ở tầm xa:** ở t+24, Seq2Seq kém hơn 3,0% (GRU) và 6,1% (LSTM). Độ lệch chuẩn giữa seed tăng 3–6 lần (0,3–0,5 so với 0,05–0,15): decoder tự hồi quy dùng dự báo của bước trước làm đầu vào, nên một seed lệch sớm thì lệch dần tới t+24.
- Ở tầm gần, Seq2Seq-LSTM tốt hơn trực tiếp (−1,2% ở t+1, −2,1% ở t+6). Seq2Seq-GRU thì ngang.
- Seq2Seq dùng lại siêu tham số của dự báo trực tiếp (mục 2.2), nên so sánh này cô lập đúng "cách sinh đầu ra". Hạn chế là Seq2Seq có thể đạt tốt hơn nếu được tối ưu riêng; trong ngân sách 30 lần thử chung của nhóm, phần này không làm.
- **Kết luận:** với bài toán 24 giờ, dự báo trực tiếp vừa ổn định hơn ở t+24, vừa rẻ hơn gần 10 lần. Đây là kiến trúc dùng cho mọi thí nghiệm còn lại.

### 4.4. RQ2: thông tin nào giúp (ablation a/b/c/d, G2-36 → G2-39)

| Thiết lập | GRU t+1 / t+6 / t+24 | LSTM t+1 / t+6 / t+24 | TB 24 tầm GRU / LSTM |
|---|---|---|---|
| (a) chỉ PM2.5 + thời gian | 3,038 / 6,209 / 6,849 | 3,033 / **6,154** / 6,867 | 6,225 / 6,244 |
| (b) (a) + khí tượng cảm biến HealthyAir | 3,056 / **6,168** / **6,723** | **3,032** / 6,168 / **6,682** | **6,181 / 6,186** |
| (c) (a) + khí tượng Open-Meteo | 3,083 / 6,439 / 7,217 | 3,081 / 6,621 / 7,136 | 6,644 / 6,755 |
| (d) (c) + 5 trạm lân cận | 3,149 / 6,798 / 7,421 | 3,154 / 7,217 / 7,511 | 6,862 / 7,235 |

(b) và (a) gần như bằng nhau, là hai thiết lập tốt nhất. Khi so (a) với (c) và (d), kết quả **ngược với giả thuyết ban đầu**:

1. **Khí tượng Open-Meteo hiện tại (c) không giúp, còn làm kém đi**: so với (a), (c) kém 3,7–7,6% ở t+6 và 3,9–5,4% ở t+24, ở cả hai cell. Mức kém lớn hơn độ lệch chuẩn giữa seed, nên không phải do ngẫu nhiên. Giải thích hợp lý nhất:
   - Open-Meteo `era5_seamless` là dữ liệu **tái phân tích ô lưới khoảng 9–25 km**, không phải đo tại trạm. Mọi trạm trong thành phố gần như nhận cùng chuỗi khí tượng, nên 10 kênh này thêm ít thông tin riêng cho từng trạm.
   - Với khoảng 27 nghìn cửa sổ train, thêm 10 kênh làm mô hình dễ học các tương quan giả giữa khí tượng và PM2.5 trong train (chỉ gồm 10 tháng của năm 2021), rồi không còn đúng trên test 2022.
   - Bằng chứng ủng hộ: khí tượng **đo tại cảm biến** (b) không gây hại, còn nhỉnh hơn (a) 1,8–2,7% ở t+24. Vấn đề nằm ở **độ phân giải và độ khớp** của nguồn khí tượng, không phải ở việc khí tượng vô ích.
2. **Trạm lân cận (d) làm kém thêm** so với (c): +5,6–9,0% ở t+6, +2,8–5,3% ở t+24. Năm trạm gần nhất thường có PM2.5 tương quan cao với trạm đích, nên thêm thông tin mới ít, nhưng lại có nhiều giờ thiếu (đã điền 0 kèm cờ). Mô hình phải học thêm 10 kênh nhiễu trên cùng lượng dữ liệu nhỏ.
3. **Vì sao thiết lập chính vẫn là (c)?** Thiết lập chính được chốt **trước** khi có kết quả (mục 3, quy ước nhóm: khí tượng Open-Meteo là nguồn chung cho cả hai thành phố, cần cho RQ3), và HPO chạy trên (c). Không đổi thiết lập chính sau khi nhìn test, để tránh chọn theo test. Báo cáo nêu rõ (a)/(b) tốt hơn (c) trên dữ liệu này.

### 4.5. Khí tượng tương lai (G2-48)

| Cell | Thiết lập | t+1 | t+6 | t+24 | TB 24 tầm |
|---|---|---|---|---|---|
| GRU | (c) | 3,083 | 6,439 | 7,217 | 6,644 |
| GRU | (c-oracle) | 3,069 | 6,163 | 6,668 | 6,250 |
| LSTM | (c) | 3,081 | 6,621 | 7,136 | 6,755 |
| LSTM | (c-oracle) | 3,041 | 6,111 | **6,492** | **6,156** |

- Biết **khí tượng thật** ở 24 giờ tới giúp rõ so với (c): −4,3% / −7,7% ở t+6 và −7,6% / −9,0% ở t+24 (GRU / LSTM). Lợi ích tăng theo tầm, đúng như kỳ vọng: tầm càng xa thì PM2.5 càng phụ thuộc vào thời tiết sắp tới (mưa rửa trôi, gió) hơn là giá trị hiện tại.
- So với (a) (không có khí tượng), oracle tốt hơn ở t+24 (−2,6% GRU, −5,5% LSTM), còn TB 24 tầm gần như ngang (6,25 / 6,16 so với 6,23 / 6,24). Nghĩa là: thông tin khí tượng tương lai **có giá trị**, nhưng phần lớn chỉ đủ bù lại cái giá của việc thêm khí tượng Open-Meteo vào đầu vào.
- Đây là **chặn trên**: khi triển khai thật chỉ có khí tượng **dự báo** (có sai số), nên lợi ích thật sẽ thấp hơn con số này. Đáng thử nếu có API dự báo thời tiết tốt, nhưng không nên kỳ vọng hơn vài phần trăm.

### 4.6. RQ3: dữ liệu Bắc Kinh và đường cong dữ liệu (G2-40 → G2-45)

**Đủ 100% train TP.HCM** (`rq3_transfer.csv`, TB 3 seed):

| Chiến lược | GRU t+1 / t+6 / t+24 | LSTM t+1 / t+6 / t+24 |
|---|---|---|
| S0 chỉ TP.HCM | 3,083 / 6,439 / 7,217 | 3,081 / 6,621 / 7,136 |
| S1 zero-shot (chỉ Bắc Kinh) | 3,182 / 7,098 ± 0,139 / 8,187 ± 0,219 | 3,171 / 6,984 / 7,616 |
| S2 fine-tune toàn bộ | 3,052 / 6,449 / 7,150 | 3,096 / 6,624 / 7,227 |
| S2 chỉ lớp cuối | 3,053 / 6,739 / 7,084 | **3,031** / 6,555 / **7,018** |
| S3 train chung | **3,048 / 6,227 ± 0,065 / 6,973 ± 0,033** | 3,093 / **6,375** / 7,160 |

1. **S1 zero-shot kém S0** (+10,2% / +13,4% ở t+6 / t+24 với GRU; +5,5% / +6,7% với LSTM) và thua persistence ở t+1. Tuy vậy, mô hình **chưa từng thấy dữ liệu TP.HCM** vẫn thắng persistence ở t+6 (7,10 và 6,98 so với 7,93), và LSTM còn thắng ở t+24. Nhờ chuẩn hoá log + z-score theo trạm (mục 1.4), "hình dạng biến động" của PM2.5 Bắc Kinh có phần chuyển giao được sang TP.HCM dù mức nền khác nhau khoảng 4 lần.
2. **S3 train chung tốt nhất với GRU**: −3,3% ở t+6, −3,4% ở t+24 so với S0, và **ổn định nhất** (độ lệch chuẩn 0,03–0,07, thấp hơn S0 2–4 lần). Dữ liệu Bắc Kinh đóng vai trò điều chuẩn: mô hình thấy nhiều kiểu biến động hơn nên ít phụ thuộc vào seed. Với LSTM, S3 giúp ở t+6 (−3,7%) nhưng không giúp ở t+24 (+0,3%).
3. **S2** cho lợi ích nhỏ. Fine-tune toàn bộ gần bằng S0 (±1%): với learning rate × 0,3, mô hình hội tụ chỉ sau 1–10 epoch và gần như "quên" pretrain. Chỉ lớp cuối giúp LSTM nhẹ (−1,0% / −1,7%).
4. **Lợi ích nói chung nhỏ** (≤ 3–4%), cỡ 1–3 lần độ lệch chuẩn giữa seed. Kết luận thận trọng: với đủ 10 tháng dữ liệu TP.HCM, Bắc Kinh **giúp ít nhưng có thật** khi train chung (S3), chủ yếu bằng cách làm mô hình ổn định hơn.

**Đường cong dữ liệu** (100% / 50% / 25% train TP.HCM; 50% và 25% là **đoạn liên tục cuối** của train, sát val; số cửa sổ train 26.910 / 13.437 / 8.815). Hình: `reports/rnn/figures/rq3_curve.png`.

| Cell | Chiến lược | 50%: t+6 / t+24 | 25%: t+6 / t+24 |
|---|---|---|---|
| GRU | S0 | 6,879 / 7,696 | **7,126 / 7,338** |
| GRU | S2 toàn bộ | 6,923 / 7,658 | 7,392 / 7,987 |
| GRU | S2 lớp cuối | 6,878 / **7,322** | 7,392 / 7,790 |
| GRU | S3 | **6,622** / 7,493 | 7,412 / 8,345 |
| LSTM | S0 | 6,924 / 7,571 | 7,358 / 8,428 |
| LSTM | S2 toàn bộ | 7,135 / 7,820 | 7,387 / 7,943 |
| LSTM | S2 lớp cuối | **6,649 / 7,103** | **7,224 / 7,532** |
| LSTM | S3 | 7,135 / 7,811 | 7,554 / 8,396 |

- **Giảm dữ liệu làm kém đi rõ** ở S0: LSTM t+24 từ 7,14 (100%) lên 7,57 (50%) và 8,43 (25%), xấp xỉ persistence (8,06).
- **Bắc Kinh giúp nhiều hơn khi ít dữ liệu**, nhất là S2 chỉ lớp cuối với LSTM: −4,0% / −6,2% ở 50% và −1,8% / **−10,6%** ở 25% (t+6 / t+24). LSTM S2 lớp cuối với **50%** dữ liệu (6,65 / 7,10) ngang LSTM S0 với **100%** (6,62 / 7,14): pretrain Bắc Kinh "bù" được khoảng một nửa lượng dữ liệu TP.HCM. Ở đây encoder đóng băng giữ nguyên kiến thức từ Bắc Kinh, còn lớp cuối (rất ít tham số) đủ học lại từ ít dữ liệu. Đây là đúng kịch bản "trạm mới lắp" mà RQ3 đặt ra.
- **GRU không cho kết quả nhất quán như vậy**. Ở 25%, GRU S0 lại tốt nhất, và GRU S0 ở 25% (t+24 = 7,34) còn tốt hơn ở 50% (7,70). Kết quả không đơn điệu này có thể do đoạn 25% là 2,5 tháng cuối 2021, sát val và giống giai đoạn test hơn; thêm vào đó, độ lệch chuẩn giữa seed ở mức 25% lớn (S3 tới 0,72). Vì vậy **không kết luận** được thứ tự giữa các chiến lược ở 25% với GRU.
- S3 kém ở mức dữ liệu nhỏ: khi TP.HCM chỉ còn 8–13 nghìn cửa sổ, việc lấy mẫu 50/50 làm mô hình bị Bắc Kinh lấn át.

**Hạn chế của S2 chỉ lớp cuối với LSTM:** cả 9 lần chạy (3 mức dữ liệu × 3 seed) đều dừng ở **epoch tốt nhất = 60, đúng mức tối đa**, tức là **chưa hội tụ** (với GRU, epoch tốt nhất là 18–48). Chỉ train lớp cuối với learning rate × 0,3 làm việc học rất chậm. Con số S2 lớp cuối của LSTM vì vậy là **chặn dưới** của chiến lược này; train thêm có thể tốt hơn. Bản tối ưu v3 (mục 4.9) có lr riêng và 100 epoch cho bước này; ở đó S2 lớp cuối hội tụ (epoch tốt nhất 48–64), nhưng v3 không được dùng làm bảng chính vì lý do nêu ở mục 4.9.

### 4.7. Giờ ô nhiễm cao, mức AQI và theo khu vực (G3-07/08)

**Giờ ô nhiễm cao (PM2.5 > 35,4 µg/m³, test, ablation c):**

| | LSTM | GRU | Persistence |
|---|---|---|---|
| Recall t+1 / t+6 / t+24 | 0,60 / 0,12 / 0,053 | 0,57 / 0,12 / 0,058 | **0,72 / 0,29 / 0,30** |
| Sai số trung bình (bias) t+6 | −20,9 | −21,6 | −16,9 |
| MAE trên giờ cao t+24 | 24,1 | 25,0 | **21,5** |

- Đây là **điểm yếu lớn nhất** của mô hình: RNN thắng persistence về MAE tổng thể nhưng **thua ở các đỉnh ô nhiễm**. Ở t+24, mô hình chỉ báo đúng khoảng 5% số giờ vượt 35,4, còn persistence (lặp lại giá trị hôm trước) là 30%.
- Nguyên nhân là hiện tượng làm mượt ở mục 4.1: loss MSE trên log PM2.5 kéo dự báo về kỳ vọng có điều kiện, mà giờ ô nhiễm cao vừa hiếm vừa khó đoán trước 6–24 giờ. Mô hình đánh đổi đỉnh để giảm sai số trung bình. Dự báo đỉnh thấp hơn thật khoảng 21 µg/m³ ở t+6.

**Mức AQI quy đổi (test):**

| | Accuracy t+1 / t+6 / t+24 | Macro-F1 t+1 / t+6 / t+24 |
|---|---|---|
| GRU | 0,884 / **0,776** / **0,754** | 0,553 / 0,264 / 0,228 |
| LSTM | 0,883 / 0,771 / 0,754 | – |
| Persistence | **0,886** / 0,735 / 0,717 | **0,586 / 0,341 / 0,329** |

Accuracy của RNN cao hơn ở t+6/t+24 vì đoán đúng nhiều hơn ở mức AQI phổ biến nhất; macro-F1 thấp hơn vì gần như không đoán các mức hiếm (ô nhiễm). Nếu mục tiêu là **cảnh báo** ô nhiễm, mô hình hiện tại chưa đủ, và persistence vẫn là baseline khó vượt.

**Theo khu vực** (skill so với persistence, ablation c):

- t+1: khu công nghiệp +4,0%; khu giao thông – dân cư −0,3% đến −0,6% (trạm `hcm_06`); trạm `hcm_05` −1,3%. Ở tầm 1 giờ, RNN không hơn persistence ở mọi nơi.
- t+6: skill 14–22% ở mọi khu vực; cao nhất là GRU ở khu công nghiệp (22,5%).
- t+24: skill 6,5–14%; thấp nhất ở khu giao thông (6,5–6,8%), nơi PM2.5 phụ thuộc vào lưu lượng xe theo giờ, khó đoán hơn từ lịch sử và khí tượng ô lưới.
- Để đối chiếu: PatchTST (TV3) thua persistence ở t+1 ở **mọi** khu vực.

Chi tiết và hình: `reports/analysis/` (G3-07/08).

### 4.8. Kiểm tra dự đoán (G2-49)

`python -m src.models.rnn_check --require-gpu` **đạt 132/132** (2026-12-03T15:28:14, báo cáo `reports/rnn/g2_49_check.md`):

- đủ mọi cấu hình × 3 seed × 3 tầm báo cáo, cả 132 lần chạy trên GPU;
- mỗi file dự đoán có **cùng tập (trạm, gốc t, tầm) và cùng y_true từng dòng** với persistence;
- y_true khớp PM2.5 đo thật tại t+h trong bảng dữ liệu chung;
- MAE/RMSE tính lại từ file dự đoán khớp bảng kết quả;
- dữ liệu của mọi lần chạy khớp bản khoá `data/DATA_LOCK.json`.

### 4.9. Các lần thử tối ưu thêm (03/12/2026): không cải thiện được bảng chính

Sau khi có bảng chính, mình thử tối ưu thẳng bảng chính theo một quy trình chốt trước (`đồ án/roadmap_toi_uu_GD2.md`). **Cổng chấp nhận** đặt trước khi chạy và chỉ dùng **val**: phải giảm MAE val ít nhất **0,25 µg/m³** ở t+6 hoặc t+24, và không được kém đi trên rolling-origin. Nếu không qua cổng thì giữ bảng cũ.

**Bước 1: thử sơ bộ** (`rnn_pilot.py`, ablation c, S0, 3 seed, chấm trên val). Thử 2 × 2 tổ hợp: loss (MSE trên log, hoặc Huber trên µg/m³ với δ = 5) × embedding trạm (không có, hoặc 4 chiều). Điểm = TB MAE val t+6 và t+24.

| Tổ hợp | GRU | LSTM |
|---|---|---|
| MSE log, không embedding (đang dùng) | **8,10** | 8,29 |
| MSE log, embedding 4 | 8,26 | **8,25** |
| Huber µg/m³, không embedding | 8,31 | 8,31 |
| Huber µg/m³, embedding 4 | 8,20 | 8,33 |

Mọi chênh lệch nhỏ hơn ngưỡng 0,10. Theo quy tắc "chọn tổ hợp đơn giản nhất trong ngưỡng", **giữ MSE log, không embedding** cho cả hai cell.

**Bước 2: chạy lại toàn bộ (v3)** với HPO mở rộng (thêm L = 12/48, weight decay, dropout tới 0,5) và learning rate riêng cho S2 lớp cuối. Cả 132 lần chạy qua `rnn_check`, nhưng **không qua cổng**. MAE val, ablation c, S0, TB 3 seed (t+1 / t+6 / t+24):

| Cell | Bảng chính | v3 |
|---|---|---|
| LSTM | 3,96 / 8,31 / 8,27 | 4,01 / 8,29 / 8,41 |
| GRU | 3,96 / 8,05 / 8,14 | 4,01 / 8,24 / 8,38 |

- HPO v3 tìm được bộ có **val tốt hơn trên 1 seed** (LSTM 7,81 với L = 48, hidden 128, 3 lớp, 342 nghìn tham số; GRU 7,71). Nhưng khi chạy 3 seed thì kém hơn bảng chính. Đây là "lời nguyền của người thắng" (winner's curse): bộ tốt nhất qua 30 lần thử 1 seed thường tốt một phần nhờ may mắn với seed đó.
- Trên test, LSTM v3 thua persistence ở t+1 (3,24 so với 3,13).
- **Quyết định: giữ bảng chính `9e7cce8`.** Kết quả v3 được lưu lại để đối chiếu ở `results/archive/opt_v3_20261203/` (chi tiết: `đồ án/ket_qua_toi_uu_v3.md`).

Hai hướng khác được kiểm tra nhanh trên dự đoán có sẵn rồi bỏ: **ensemble 3 seed** chỉ giảm MAE 1–2%; **hiệu chỉnh bias** giảm ≤ 1% (phần dư có trung vị âm, chủ yếu do đỉnh). Kết luận: với khoảng 27 nghìn cửa sổ train và chỉ PM2.5 + khí tượng ô lưới, bảng chính đã gần trần của họ mô hình RNN nhỏ này. Muốn cải thiện thật cần **thông tin mới** (khí tượng dự báo, dữ liệu dài hơn) hoặc mục tiêu khác cho đỉnh ô nhiễm, không phải tinh chỉnh thêm siêu tham số.

### 4.10. Tham chiếu bài [2] (G3-10)

| Nguồn | Mô hình | MAE TB 24 tầm | RMSE TB 24 tầm |
|---|---|---|---|
| Bài [2] | SGD | 5,75 | 7,74 |
| Bài [2] | Prophet | 5,89 | 8,47 |
| Bài [2] | XGBoost | 6,28 | 8,73 |
| Bài [2] | CNN-LSTM | 6,65 | 8,86 |
| Nhóm (test 03–06/2022) | GRU (a) | 6,225 | 9,528 |
| Nhóm | LSTM (a) | 6,244 | 9,535 |
| Nhóm | GRU (c) | 6,644 | 10,105 |
| Nhóm | LSTM (c) | 6,755 | 10,042 |

**Không so trực tiếp được**: bài [2] dùng giai đoạn test, cách chia và tiền xử lý khác; tập test của nhóm có thêm quy tắc chỉ chấm giờ đo thật và tập gốc t chung. Bảng chỉ cho thấy MAE của nhóm **cùng bậc** với các mô hình trong bài [2] (CNN-LSTM 6,65 so với GRU (c) 6,64). RMSE của nhóm cao hơn, phù hợp với điểm yếu ở giờ ô nhiễm cao (mục 4.7), vì RMSE phạt nặng sai số lớn.

### 4.11. Trả lời câu hỏi nghiên cứu (phần LSTM/GRU)

- **RQ1. RNN có tốt hơn baseline không?** Có ở tầm 6 và 24 giờ: giảm 16–19% MAE ở t+6 và 10–11% ở t+24 so với persistence trên test chính, 22–23% và 15% trên rolling-origin, và thắng ở cả 4 fold. Ở t+1 chỉ hơn khoảng 2%, gần như ngang. Mô hình vẫn yếu ở giờ ô nhiễm cao. GRU và LSTM ngang nhau; GRU được khuyến nghị vì gọn hơn. Dự báo trực tiếp tốt hơn Seq2Seq ở t+24 và rẻ hơn gần 10 lần.
- **RQ2. Thông tin nào giúp?** Lịch sử PM2.5 + thời gian (a) đã gần tốt nhất. Khí tượng đo tại cảm biến (b) nhỉnh hơn một chút. Khí tượng Open-Meteo hiện tại (c) và trạm lân cận (d) **làm kém đi** trên dữ liệu này. Khí tượng tương lai thật giúp 4–9% so với (c), nhưng chỉ là chặn trên.
- **RQ3. Dữ liệu Bắc Kinh có giúp không?** Với đủ dữ liệu TP.HCM: ít (≤ 3–4%), tốt nhất là train chung S3 với GRU, chủ yếu làm mô hình ổn định hơn. Khi ít dữ liệu: rõ hơn với LSTM fine-tune lớp cuối (−6% ở 50%, −11% ở 25% tại t+24), tương đương bù khoảng một nửa lượng dữ liệu. Kết quả ở 25% còn dao động lớn giữa seed và giữa cell, nên cần thận trọng.

## Phụ lục A. Kết quả THỬ NGHIỆM ngày 22/11/2026 (ĐÃ BỊ THAY bởi mục 4, chỉ giữ làm lịch sử)

> Không trích số trong phụ lục này. Một số nhận định ở đây không còn đúng trên `data-v1.0`; ví dụ trên dữ liệu chính thức, (c) kém (a)/(b) rõ hơn độ lệch giữa seed (mục 4.4).

Chạy ngày 22/11/2026 trên CPU, `data v0.9-dev`, khí tượng Open-Meteo `best_match` (trước khi nhóm cố định `era5_seamless`). `rnn_check` đạt trên bộ này (đủ 60 lần chạy, y_true khớp persistence và khớp PM2.5 đo thật). Khi thử lại 1 lần GRU seed 42 với khí tượng mới, ablation (c) kém đi 1–2% ở t+6/t+24 còn (b) gần như không đổi. Vì vậy các số dưới đây **sẽ thay đổi**, và các nhận định về khí tượng/Bắc Kinh phải chờ dữ liệu mới. Bảng đầy đủ: `reports/rnn/summary.md` (đầu file có ghi "KẾT QUẢ THỬ NGHIỆM").

| Mô hình (ablation c, test, TB 3 seed) | MAE t+1 | MAE t+6 | MAE t+24 |
|---|---|---|---|
| Persistence | 3,13 | 7,93 | 8,06 |
| GRU trực tiếp | 3,05 | 6,25 | 6,90 |
| LSTM trực tiếp | 3,11 | 6,52 | 7,06 |
| Seq2Seq-GRU | 3,03 | 6,26 | 7,40 |
| Seq2Seq-LSTM | 3,06 | 6,51 | 7,24 |

Quan sát trên bộ thử nghiệm, **cần kiểm chứng lại**, chưa phải kết luận: RNN hơn persistence rõ ở t+6/t+24 nhưng rất ít ở t+1; Seq2Seq kém hơn ở t+24 với dao động giữa seed lớn hơn; các thiết lập (a)/(b)/(c) chênh nhau cỡ độ lệch giữa seed; (d) kém hơn; RQ3 chỉ có 1 seed.

## Tái lập

GPU (khuyến nghị): `notebooks/tridao/rnn_colab_kaggle.ipynb`. Hoặc chạy tay:
`python -m src.models.hpo_rnn --cell lstm` và `--cell gru` → `python -m src.models.rnn_experiments --group all --device cuda` → `python -m src.models.rnn_check --require-gpu` → `python -m src.models.rnn_report`.
