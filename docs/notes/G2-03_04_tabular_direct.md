# G2-03, G2-04: Đặc trưng bảng và dự báo trực tiếp (TV1)

## G2-03. Đặc trưng bảng (`src/features/tabular.py`)

Mỗi mẫu ứng với một trạm `s` tại gốc thời gian `t`. Mọi đặc trưng chỉ dùng thông tin **tại t hoặc trước t**, tính bên trong từng trạm.

| Nhóm | Đặc trưng | Ablation |
|---|---|---|
| PM2.5 hiện tại và quá khứ | `pm25_lag_0` (giờ t), `pm25_lag_1, 2, 3, 6, 12, 24` | a, b, c, d |
| Thống kê trượt | Trung bình và độ lệch chuẩn của 3, 6, 12, 24 giờ gần nhất (gồm giờ t) | a, b, c, d |
| Xu hướng | `pm25_diff_1` = y(t) − y(t−1); `pm25_diff_24` = y(t) − y(t−24) | a, b, c, d |
| Thời gian tại gốc t | `hour_sin/cos`, `dow_sin/cos`, `is_lockdown` | a, b, c, d |
| Trạm | `station_code` (mô hình cây dùng số; mô hình tuyến tính chuyển sang one-hot) | a, b, c, d |
| Thời gian của giờ cần dự báo | `target_hour_sin/cos`, `target_dow_sin/cos`, `target_is_sunday` của t+h (thêm riêng cho từng tầm) | a, b, c, d |
| Khí tượng gốc HealthyAir | `temp_ha_s`, `rh_ha_s` tại t, t−1, t−3 (để NaN khi thiếu) | b |
| Khí tượng Open-Meteo | Nhiệt độ, độ ẩm, điểm sương, tốc độ gió, gió u/v, áp suất tại t, t−1, t−3, t−6; mưa giờ t, mưa tích luỹ 6h và 24h; gió trung bình 6 giờ | c, d |
| Trạm lân cận | PM2.5 của 5 trạm gần nhất tại t và t−1, kèm cờ thiếu | d |

- Giá trị PM2.5 và khí tượng dùng bản đã chuẩn hoá của pipeline chung (`pm25_z`, `<biến>_s`, scaler fit trên train).
- Đặc trưng chủ nhật được thêm theo kết quả EDA G1-21 (chủ nhật thấp hơn thứ 2–6 khoảng 7–17%).
- Không dùng tháng: dữ liệu chỉ có khoảng 16 tháng, tháng dễ trùng với từng giai đoạn cụ thể.

**Tập mẫu:**
- Train: mọi gốc t có PM2.5 đủ 25 giờ (t−24..t), cả input và mục tiêu nằm trong train.
- Val/test: dùng đúng **tập đánh giá chung** của pipeline (gốc hợp lệ với L = 72), nên số mẫu `n` giống hệt baseline và các mô hình DL.
- Nhãn chỉ gồm giá trị đo thật (`is_imputed == 0`), cả khi train lẫn khi đánh giá.

## G2-04. Dự báo trực tiếp (`src/models/direct.py`)

- `DirectForecaster` huấn luyện **một mô hình riêng cho mỗi tầm** h ∈ {1, 6, 24}. Mô hình tầm h học ánh xạ từ đặc trưng tại t sang PM2.5 (đã chuẩn hoá) tại t+h.
- Dự đoán được đổi ngược về µg/m³ bằng `inverse_pm25` của pipeline chung, rồi chấm bằng hàm đánh giá chung.
- Tham số `linear=True` (cho Ridge): điền NaN bằng 0 kèm cột cờ thiếu, và one-hot mã trạm. Mô hình cây để nguyên NaN.
- Tham số `fit_params` cho phép truyền tập val vào lúc fit (early stopping của LightGBM/XGBoost ở G2-07, G2-08).
- `run_direct(...)` chạy trọn một thí nghiệm: chuẩn bị dữ liệu, huấn luyện, dự đoán, ghi `results/<model>.csv` và `results/preds/`. Có tuỳ chọn chạy thêm 4 fold rolling-origin (G2-11) và lấy mẫu con train (RQ3).
