# G2-10 → G2-20: Thí nghiệm của TV1 (Ridge, RF, LightGBM, XGBoost)

Chạy toàn bộ: `python -m src.models.run_tv1 --fresh`. Bảng và hình: `reports/tv1/tv1_results.md`, `reports/tv1/figures/`.

## Quyết định chung
- **Không dùng mã trạm (`station_code`) làm đặc trưng.** PM2.5 đã z-score theo từng trạm nên mức nền riêng của trạm đã được loại bỏ. Bỏ mã trạm giúp RQ1, RQ2 và RQ3 dùng **cùng một bộ đặc trưng (lược đồ chung)**. Nhờ đó S0 của RQ3 chính là kết quả RQ1 (đúng yêu cầu G2-16), và mô hình train trên Bắc Kinh dùng thẳng được cho TP.HCM.
- **Tên mô hình** trong `results/*.csv` khớp với `src/aggregate_results.py`: `Ridge`, `RandomForest`, `LightGBM`, `XGBoost`. Lần chạy với siêu tham số mặc định (để so trước/sau HPO) mang tên riêng `LightGBM_default`, `XGBoost_default`, để không bị gộp chung khi tính trung bình qua seed.
- **3 seed (42, 43, 44)** cho RF, LightGBM, XGBoost, giống cấu hình chính của PatchTST. Ridge là tất định nên chỉ chạy 1 seed.
- Mọi thí nghiệm của RQ1, RQ2 chạy trên **test + 4 fold rolling-origin**. RQ3 chạy trên test (giống TV3).

## RQ1 (G2-10, G2-11)
- G2-09 (HPO, 30 trial trên val) chạy lại với bộ đặc trưng không có mã trạm.
- G2-10: test 03–06/2022, ablation c, 3 tầm.
- G2-11: 4 fold (expanding window). Mỗi fold fit lại scaler, early stopping trên val của fold, giữ nguyên siêu tham số đã chọn. Báo cáo MAE trung bình ± độ lệch chuẩn qua fold, số fold mô hình tốt nhất, số fold thắng persistence.

## RQ2 (G2-12 → G2-15)
- Mô hình: LightGBM (mô hình chính, 3 seed) và Ridge (đối chứng tuyến tính).
- Ablation a, b, c, d dùng **cùng bộ siêu tham số tốt nhất của c**, để khác biệt chỉ đến từ đặc trưng (notes ghi `hp=best_c`).
- d dùng PM2.5 5 trạm gần nhất tại t và t−1, kèm cờ thiếu.

## RQ3 (G2-16 → G2-20) — LightGBM, ablation c
| Chiến lược | Cách làm | Early stopping |
|---|---|---|
| S0 | Chỉ train TP.HCM (= RQ1) | val TP.HCM |
| S1 | Train trên Bắc Kinh, dự báo thẳng TP.HCM | val Bắc Kinh (không nhìn TP.HCM) |
| S2 | Pretrain Bắc Kinh, train tiếp trên TP.HCM bằng `init_model` (thêm cây) | val TP.HCM |
| S3 | Train chung 2 thành phố, thêm cờ `is_hcm`, trọng số mẫu để TP.HCM chiếm 50% tổng trọng số | val TP.HCM |

- G2-20: S0, S2, S3 với 100% / 50% / 25% train TP.HCM (đoạn liên tục **cuối** của train, `prepare(train_frac=...)`). S1 không phụ thuộc lượng dữ liệu TP.HCM nên chỉ chạy 1 lần.
- Đặc trưng khí tượng chuẩn hoá theo từng thành phố, PM2.5 theo từng trạm (log1p + z-score), nên hai thành phố cùng thang đo.
- Không dùng b, d cho RQ3: Bắc Kinh không có cảm biến HealthyAir, và "trạm lân cận" khác nghĩa giữa hai thành phố.

## G2-21 → G2-25
- **G2-21 (`c_oracle`)**: c + khí tượng Open-Meteo thật tại t+h (`<biến>_fut`) và TB mưa, tốc độ gió trong (t, t+h] (`<biến>_futmean`). LightGBM (3 seed) và Ridge, test + 4 fold, cùng siêu tham số của c. Không dùng trong thiết lập chính.
- **G2-22 → G2-24 (SHAP)**: TreeSHAP có sẵn trong LightGBM (`pred_contrib=True`), không cần thư viện `shap`. Mô hình LightGBM ablation c, seed 42, tính trên tối đa 5.000 giờ có nhãn thật của test TP.HCM. G2-24 so sánh mô hình train trên TP.HCM với mô hình train trên Bắc Kinh (= S1), giải thích trên cùng dữ liệu test TP.HCM, kèm mô hình Bắc Kinh trên val Bắc Kinh.
- **G2-25**: mọi lần chạy đều lưu `results/preds/<run_id>__<eval_set>.parquet`. `python -m src.models.run_tv1 --stages preds` kiểm tra định dạng và tập (trạm, gốc t, tầm) so với baseline, rồi ghi danh sách file test vào `results/preds/tv1_test_files.txt` để commit (file `.parquet` bị `.gitignore` chặn nên phải `git add -f`).
