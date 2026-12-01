# [Bản nháp] Phương pháp TV1: Ridge, Random Forest, LightGBM, XGBoost (G2-26)

*Người viết: Duy Ngô. Mọi con số lấy từ `reports/tv1/tv1_results.md` và `reports/tv1/shap_summary.md` (sinh tự động từ `results/*.csv`). Nếu chạy lại thí nghiệm thì cập nhật bảng theo hai file đó.*

## 1. Mô tả phương pháp

**Ý tưởng.** Bài toán chuỗi thời gian được đưa về dạng hồi quy trên bảng. Mỗi dòng là một cặp (trạm s, gốc t). Các cột đặc trưng tóm tắt lịch sử đến thời điểm t. Nhãn là PM2.5 tại t+h, ở thang chuẩn hoá z = (log(1+x) − μ_s)/σ_s.

**Dự báo trực tiếp (direct).** Mỗi tầm h ∈ {1, 6, 24} có một mô hình riêng, tổng cộng 3 mô hình cho mỗi cấu hình. Cách này tránh tích luỹ sai số như dự báo đệ quy. Mỗi mô hình cũng được dùng đặc trưng thời gian của chính giờ cần dự báo t+h.

**Bốn mô hình.**

| Mô hình | Vai trò | Xử lý giá trị thiếu | Ghi chú |
|---|---|---|---|
| Ridge | Mốc tuyến tính | Điền 0 + cột cờ `_isna` | α = 1 |
| Random Forest | Cây, bagging | Như Ridge | 300 cây, `min_samples_leaf` = 5, `max_features` = 0,5 |
| LightGBM | Cây, boosting theo lá (mô hình chính) | Giữ NaN | Early stopping 100 vòng trên val |
| XGBoost | Cây, boosting theo độ sâu | Giữ NaN | Early stopping 100 vòng trên val |

**Đặc trưng** (`src/features/tabular.py`, chỉ dùng thông tin đến thời điểm t):

| Nhóm | Đặc trưng | Ablation |
|---|---|---|
| PM2.5 | Giá trị tại t; lag 1, 2, 3, 6, 12, 24 giờ; TB và độ lệch chuẩn trượt 3/6/12/24 giờ; chênh lệch 1 giờ và 24 giờ | a, b, c, d |
| Thời gian của gốc t | sin/cos giờ, sin/cos thứ, cờ giãn cách | a, b, c, d |
| Thời gian của giờ dự báo t+h | sin/cos giờ, sin/cos thứ, cờ chủ nhật | a, b, c, d |
| Khí tượng cảm biến HealthyAir | Nhiệt độ, độ ẩm tại t, t−1, t−3 | b |
| Khí tượng Open-Meteo | Nhiệt độ, độ ẩm, điểm sương, gió (tốc độ, u, v), áp suất tại t, t−1, t−3, t−6; mưa hiện tại, tổng 6 giờ, tổng 24 giờ; TB tốc độ gió 6 giờ | c, d |
| Trạm lân cận | PM2.5 của 5 trạm còn lại tại t và t−1, kèm cờ thiếu | d |

Số đặc trưng đưa vào mỗi mô hình: 27 (a), 33 (b), 59 (c), 74 (d). Mô hình **không dùng mã trạm**: PM2.5 đã được z-score theo từng trạm, và bỏ mã trạm giúp bộ đặc trưng giống hệt nhau giữa TP.HCM và Bắc Kinh (cần cho RQ3).

**Siêu tham số.** Optuna (TPE, seed 42), 30 trial cho mỗi mô hình. Mục tiêu là MAE trung bình 3 tầm trên val (01–02/2022). Trial 0 là bộ mặc định.

| | Bộ tốt nhất | Val MAE: mặc định → tốt nhất |
|---|---|---|
| LightGBM | `num_leaves` 29, `learning_rate` 0,023, `min_child_samples` 24, `subsample` 0,58, `colsample_bytree` 0,96, `reg_lambda` 1,19 | 6,661 → 6,590 |
| XGBoost | `max_depth` 4, `learning_rate` 0,012, `min_child_weight` 1,2, `subsample` 0,66, `colsample_bytree` 0,63, `gamma` 1,66 | 6,633 → 6,596 |

**Quy trình đánh giá.**
- RF, LightGBM và XGBoost chạy 3 seed (42, 43, 44) và báo cáo TB ± độ lệch chuẩn. Ridge là tất định nên chạy 1 lần.
- Đánh giá trên test (03–06/2022) và 4 fold rolling-origin (11/2021 → 06/2022). Ở mỗi fold, scaler được fit lại và early stopping dùng val của fold đó.
- Mọi mô hình được chấm trên cùng tập gốc t với baseline (cùng `n`).

## 2. RQ1: So sánh mô hình (ablation c)

**Bảng 1.** MAE (µg/m³) trên test và trung bình 4 fold rolling-origin.

| Mô hình | Test t+1 | Test t+6 | Test t+24 | Rolling t+1 | Rolling t+6 | Rolling t+24 |
|---|---|---|---|---|---|---|
| Persistence | 3,13 | 7,93 | 8,06 | 3,86 | 9,93 | 9,33 |
| TB theo giờ | 8,29 | 8,29 | 8,33 | 9,48 | 9,45 | 9,41 |
| Ridge | **2,99** | **6,13** | **7,02** | **3,68** | **7,40** | 7,90 |
| Random Forest | 3,02 | 6,37 | **7,02** | 3,70 | 7,52 | 7,86 |
| LightGBM | 3,04 | 6,28 | 7,04 | 3,69 | 7,46 | 7,88 |
| XGBoost | 3,03 | 6,27 | 7,03 | 3,72 | 7,47 | **7,84** |

Độ lệch chuẩn qua seed ≤ 0,03 µg/m³. Độ lệch chuẩn qua 4 fold khoảng 0,9 (t+1) đến 1,6 (t+6) µg/m³.

**Nhận xét.**
1. **Cả 4 mô hình đều vượt hai baseline ở mọi tầm và mọi fold** (thắng persistence 4/4 fold ở cả 3 tầm). Lợi ích lớn nhất ở t+6: MAE trên test giảm khoảng 20–23% so với persistence (7,93 → 6,13–6,37). Ở t+6, persistence có R² âm (−0,09) vì sau 6 giờ chu kỳ ngày đêm đã đổi pha. Mô hình học được chu kỳ này qua đặc trưng giờ của t+h.
2. **Bốn mô hình gần như ngang nhau.** Chênh lệch giữa chúng dưới 2%, nhỏ hơn nhiều so với độ biến thiên giữa các fold. Ridge thấp nhất ở t+1 và t+6, mô hình cây nhỉnh hơn ở t+24 trên rolling. Ridge đạt MAE thấp nhất ở 3/4 fold với t+1, nhưng XGBoost thắng 2/4 fold ở t+6. Như vậy quan hệ giữa lịch sử PM2.5 và giá trị tương lai chủ yếu là tuyến tính sau khi lấy log và chuẩn hoá theo trạm; phần phi tuyến mô hình cây khai thác thêm được rất ít.
3. **Mô hình cây có lợi hơn ở mùa khô.** Ở fold1 (11–12/2021, ô nhiễm cao), t+6, LightGBM và XGBoost đạt 9,15 và 9,11, so với 9,40 của Ridge. Ở các fold mùa mưa (fold3, fold4), Ridge ngang hoặc tốt hơn.
4. **Tối ưu siêu tham số hầu như không mang lại lợi ích ngoài val.** Bộ tốt nhất giảm MAE trên val khoảng 1%, nhưng trên test và rolling thì ngang bộ mặc định (ví dụ LightGBM rolling t+24: 7,88 so với 7,86). Val (01–02/2022) là đỉnh mùa khô, nên siêu tham số chọn theo val không tổng quát sang các mùa khác.
5. **Hạn chế chung: dự báo thấp hơn thực tế ở giờ ô nhiễm cao.** Trên giờ có PM2.5 > 35,4 µg/m³, MAE_high của mọi mô hình bằng hoặc cao hơn persistence (t+24: 23,8–24,8 so với 21,5). Macro-F1 theo mức AQI cũng thấp hơn persistence (t+6: 0,20–0,25 so với 0,34). Nguyên nhân là mô hình tối thiểu sai số bình phương trên thang log nên dự báo kéo về mức trung bình và hiếm khi vượt ngưỡng AQI. Nếu mục tiêu là cảnh báo giờ ô nhiễm, cần cân nhắc hàm mất mát khác (quantile, trọng số cho giờ cao) hoặc chuyển sang bài toán phân loại.

## 3. RQ2: Ablation đặc trưng

**Bảng 2.** Thay đổi MAE so với ablation a (âm là tốt hơn). Rolling = TB 4 fold. Mọi ablation dùng cùng bộ siêu tham số tốt nhất của c.

| | LightGBM t+1 | t+6 | t+24 | Ridge t+1 | t+6 | t+24 |
|---|---|---|---|---|---|---|
| b, test | −0,2% | −1,4% | −0,9% | −0,2% | −0,5% | −1,2% |
| b, rolling | +0,2% | −0,7% | −1,1% | −0,2% | −0,8% | −1,3% |
| c, test | +0,1% | −0,6% | +1,4% | −0,6% | −1,6% | +1,1% |
| c, rolling | −0,8% | −2,1% | −1,5% | −0,3% | −0,7% | −0,1% |
| d, test | −1,2% | −1,2% | +4,3% | −1,5% | −1,5% | +2,0% |
| d, rolling | −1,9% | −2,4% | −0,9% | −3,1% | −1,0% | +0,4% |

**Nhận xét.**
1. **Mọi nhóm đặc trưng bổ sung chỉ cải thiện tối đa khoảng 3%.** Gần như toàn bộ khả năng dự báo đến từ lịch sử PM2.5 và đặc trưng thời gian (ablation a).
2. **Trạm lân cận (d) giúp nhiều nhất ở tầm ngắn** (Ridge rolling t+1: −3,1%; LightGBM t+6: −2,4%). Ô nhiễm lan giữa các trạm trong vài giờ nên PM2.5 trạm bên cạnh là tín hiệu sớm. Ở t+24, lợi ích biến mất, và trên test còn làm kết quả tệ hơn (LightGBM: +4,3%).
3. **Khí tượng Open-Meteo (c) giúp ở mùa khô nhưng không giúp ở test.** Trên rolling, c giảm MAE của LightGBM 1,5–2,1% ở t+6 và t+24, chủ yếu nhờ fold1 (t+24: 9,69 → 9,23). Trên test (03–06/2022, đầu mùa mưa), c làm t+24 tệ hơn (+1,4%). Ảnh hưởng của thời tiết lên PM2.5 phụ thuộc mùa, và dữ liệu train chỉ có khoảng 10 tháng nên mô hình chưa học được quan hệ này ổn định.
4. **Khí tượng cảm biến HealthyAir (b) ổn định hơn Open-Meteo ở t+24** (test −0,9% đến −1,2%, rolling −1,1% đến −1,3%, ở cả 2 mô hình). Cảm biến đo đúng vị trí trạm, còn Open-Meteo (ERA5) là lưới khoảng 25 km. Tuy vậy b không có gió và mưa, và chỉ dùng được ở những nơi có cảm biến.
5. **Kết luận giống nhau ở Ridge và LightGBM**, nên các xu hướng trên đến từ dữ liệu chứ không phải từ mô hình. Do mức chênh nhỏ (1–3%), chỉ nên kết luận "nhỉnh hơn", không nên nói "tốt hơn hẳn".

## 4. RQ3: Học chuyển giao từ Bắc Kinh (LightGBM, ablation c)

| Chiến lược | Cách làm |
|---|---|
| S0 | Chỉ train trên TP.HCM (giống RQ1) |
| S1 | Train trên Bắc Kinh (early stopping trên val Bắc Kinh), dự báo thẳng TP.HCM |
| S2 | Pretrain trên Bắc Kinh, train tiếp trên TP.HCM bằng `init_model` (cây mới được thêm vào sau cây của Bắc Kinh) |
| S3 | Train chung hai thành phố, thêm cờ `is_hcm`, trọng số mẫu để TP.HCM chiếm 50% tổng trọng số |

Lượng dữ liệu TP.HCM gồm 100%, 50% hoặc 25% train, lấy đoạn liên tục cuối cùng của train. Mỗi cấu hình chạy 3 seed.

**Bảng 3.** MAE trên test (µg/m³), kèm chênh lệch so với S0 cùng lượng dữ liệu.

| | t+1 | t+6 | t+24 |
|---|---|---|---|
| S0 100% | 3,04 | 6,28 | 7,04 |
| S0 50% | 3,12 | 6,39 | 7,34 |
| S0 25% | 3,29 | 7,17 | 7,72 |
| S1 (zero-shot) | 3,37 (+11,1%) | 7,12 (+13,3%) | 7,41 (+5,3%) |
| S2 100% | 3,08 (+1,5%) | 6,30 (+0,3%) | 7,10 (+1,0%) |
| S2 50% | 3,14 (+0,6%) | 6,53 (+2,2%) | 7,32 (−0,3%) |
| S2 25% | 3,31 (+0,9%) | 7,42 (+3,6%) | 7,79 (+0,8%) |
| S3 100% | 3,03 (−0,3%) | 6,20 (−1,3%) | 7,12 (+1,2%) |
| S3 50% | 3,10 (−0,6%) | 6,35 (−0,6%) | 7,37 (+0,4%) |
| S3 25% | 3,25 (−1,0%) | **6,83 (−4,8%)** | 7,89 (+2,2%) |

**Nhận xét.**
1. **Mô hình chỉ học trên Bắc Kinh (S1) vẫn dùng được cho TP.HCM.** S1 kém S0 (+5% đến +13%), nhưng vẫn tốt hơn persistence ở t+6 và t+24 (7,12 so với 7,93; 7,41 so với 8,06). Ở t+24, S1 còn tốt hơn S0 khi S0 chỉ có 25% dữ liệu (7,41 so với 7,72). Như vậy nhờ chuẩn hoá log + z-score theo trạm, động lực "hình dạng" của PM2.5 có phần chung giữa hai thành phố.
2. **Train chung (S3) có lợi nhất khi TP.HCM ít dữ liệu**, rõ nhất ở t+6 với 25% dữ liệu (−4,8%). Lợi ích giảm dần khi có nhiều dữ liệu TP.HCM hơn (−0,6% ở 50%, −1,3% ở 100%).
3. **Pretrain rồi train tiếp (S2) không có lợi với LightGBM.** Với boosting, cây của Bắc Kinh được giữ nguyên, và cây mới chỉ học phần sai số còn lại trên TP.HCM. Mô hình không thể "quên" những gì học sai từ Bắc Kinh như khi fine-tune toàn bộ trọng số ở mạng nơ-ron. Đây là điểm khác biệt cần so sánh với S2 của LSTM/GRU (TV2) và PatchTST (TV3).
4. **Ở t+24, thêm Bắc Kinh làm kết quả tệ hơn** (S3 +0,4% đến +2,2%). Một giả thuyết là chu kỳ dài hạn khác nhau giữa hai thành phố: Bắc Kinh có mùa sưởi, TP.HCM có mùa mưa. Giả thuyết này chưa được kiểm chứng trực tiếp. Mục 6 (SHAP) so sánh mô hình học trên hai thành phố.

## 5. Thiết lập phụ: khí tượng thực tại t+h (G2-21)

*[Điền sau khi chạy `python -m src.models.run_tv1 --stages oracle report`, lấy từ mục G2-21 trong `reports/tv1/tv1_results.md`.]*

Thiết lập `c_oracle` = c + khí tượng Open-Meteo thật tại giờ được dự báo t+h, cùng TB mưa và tốc độ gió trong (t, t+h]. Đây là giới hạn trên khi có dự báo thời tiết hoàn hảo, không dùng trong thiết lập chính.

## 6. Giải thích mô hình bằng SHAP (G2-22 → G2-24)

*[Điền sau khi chạy `python -m src.models.run_tv1 --stages shap`, lấy từ `reports/tv1/shap_summary.md` và các hình `reports/tv1/figures/shap_*.png`.]*

- Hình: `shap_bar.png`, `shap_beeswarm_h{1,6,24}.png` (G2-22); `shap_dependence.png` (G2-23); `shap_bj_vs_hcm.png` (G2-24).

## 7. Hạn chế

- Dữ liệu train TP.HCM chỉ khoảng 10 tháng (02–12/2021), chưa đủ một chu kỳ mùa. Val (01–02/2022) và test (03–06/2022) rơi vào các mùa khác nhau, nên siêu tham số và hiệu quả của khí tượng phụ thuộc mùa.
- Mô hình dự báo thấp ở các giờ ô nhiễm cao (Mục 2, ý 5).
- Mô hình cây chạy đa luồng nên kết quả lệch khoảng 0,01–0,05 µg/m³ giữa các máy. Kết quả chính thức được chạy trên cùng một máy.
- RQ3 chỉ làm với LightGBM. S2 dùng `init_model`, khác bản chất với fine-tune của mạng nơ-ron.
