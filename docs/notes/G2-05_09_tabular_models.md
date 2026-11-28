# G2-05 → G2-09: Ridge, Random Forest, LightGBM, XGBoost và tối ưu siêu tham số (TV1)

## Thiết lập chung
- Đặc trưng: `src/features/tabular.py` (G2-03). Mặc định ablation **c** (PM2.5 + thời gian + Open-Meteo).
- Dự báo trực tiếp: 1 mô hình riêng cho mỗi tầm t+1, t+6, t+24 (`src/models/direct.py`, G2-04).
- Mục tiêu học: PM2.5 đã log1p + z-score theo trạm (scaler fit trên train). Dự đoán được đổi ngược về µg/m³ trước khi tính độ đo.
- Chỉ học và chấm trên giờ đo thật. Val/test dùng đúng tập gốc t chung của nhóm (cùng `n` với baseline).
- Seed 42 cho mọi mô hình.

| Mô hình | Xử lý đầu vào | Early stopping |
|---|---|---|
| Ridge | điền 0 + cờ `_isna`, one-hot trạm | — |
| Random Forest | như Ridge (bản sklearn cũ không nhận NaN) | — |
| LightGBM | giữ NaN, `station_code` dạng số | 100 vòng theo MSE trên val |
| XGBoost | giữ NaN, `station_code` dạng số | 100 vòng theo MSE trên val |

Siêu tham số mặc định: `configs/gbm.yaml`.

## G2-09 — Tối ưu siêu tham số
- Optuna, TPE sampler seed 42, **30 trial** cho mỗi mô hình (cùng ngân sách với PatchTST của TV3).
- Trial 0 là bộ mặc định, nên bộ tốt nhất không thể tệ hơn mặc định trên val.
- Mục tiêu: MAE (µg/m³) trên **val**, trung bình 3 tầm. Không nhìn tập test.
- Không gian tìm kiếm: `configs/gbm.yaml` → `hpo.space`.
- Đầu ra: `configs/gbm_best_<model>_<ablation>.yaml` (bộ tốt nhất) và `results/hpo_<model>_<ablation>.csv` (log 30 trial).
- Khi có file best, các lần train sau tự dùng nó (cột notes ghi `hp=best`). Thêm `--default` để dùng bộ mặc định.

## Lệnh
```
python -m src.models.gbm --model ridge --val          # xem nhanh trên val, không ghi
python -m src.models.gbm --model ridge --folds        # G2-05: test + 4 fold -> results/ridge.csv
python -m src.models.gbm --model rf --folds           # G2-06
python -m src.models.gbm --model lightgbm --folds     # G2-07 (bộ mặc định)
python -m src.models.gbm --model xgboost --folds      # G2-08 (bộ mặc định)
python -m src.models.gbm --model lightgbm --hpo       # G2-09
python -m src.models.gbm --model xgboost --hpo        # G2-09
```
