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
4. **Ở t+24, thêm Bắc Kinh làm kết quả tệ hơn** (S3 +0,4% đến +2,2%). Một giả thuyết là chu kỳ dài hạn khác nhau giữa hai thành phố: Bắc Kinh có mùa sưởi, TP.HCM có mùa mưa. Giả thuyết này chưa được kiểm chứng trực tiếp. Mục 6.3 (SHAP) ủng hộ giả thuyết này.

## 5. Thiết lập phụ: khí tượng thực tại t+h (G2-21)

Thiết lập `c_oracle` lấy ablation c rồi thêm khí tượng Open-Meteo thật tại giờ được dự báo t+h (nhiệt độ, độ ẩm, điểm sương, gió, áp suất, mưa), cùng TB mưa và tốc độ gió trong khoảng (t, t+h]. Thiết lập này giả sử có dự báo thời tiết hoàn hảo, nên là **giới hạn trên** của lợi ích từ dự báo thời tiết. Nó không dùng trong thiết lập chính. Siêu tham số giữ nguyên như c.

**Bảng 4.** MAE (µg/m³) khi dùng khí tượng tương lai thật. LightGBM: TB 3 seed.

| Mô hình | Tầm | Test c | Test c_oracle | Đổi | Rolling c | Rolling c_oracle | Đổi |
|---|---|---|---|---|---|---|---|
| LightGBM | t+1 | 3,04 | 3,02 | −0,6% | 3,69 | 3,67 | −0,3% |
| LightGBM | t+6 | 6,28 | 5,93 | −5,6% | 7,46 | 7,19 | −3,6% |
| LightGBM | t+24 | 7,04 | **6,44** | **−8,5%** | 7,88 | 7,51 | −4,7% |
| Ridge | t+1 | 2,99 | 2,97 | −0,6% | 3,68 | 3,68 | −0,1% |
| Ridge | t+6 | 6,13 | 5,81 | −5,3% | 7,40 | 7,23 | −2,2% |
| Ridge | t+24 | 7,02 | 6,50 | −7,5% | 7,90 | 7,55 | −4,4% |

**Nhận xét.**
1. **Lợi ích tăng theo tầm dự báo.** Ở t+1, khí tượng tương lai gần như không giúp (dưới 1%), vì PM2.5 hiện tại đã quyết định gần hết. Ở t+24, MAE giảm 7,5–8,5% trên test và 4,4–4,7% trên rolling. Đây là mức cải thiện lớn nhất trong mọi thí nghiệm của TV1, lớn hơn nhiều so với việc thêm khí tượng quá khứ (ablation c so với a: ≤ 2%).
2. Kết quả này cho thấy giới hạn của mô hình chính ở tầm xa **không nằm ở mô hình mà ở thông tin**: thời tiết trong 24 giờ tới quyết định một phần đáng kể PM2.5. Trong thực tế, có thể thay khí tượng thật bằng dự báo thời tiết số (ví dụ Open-Meteo Forecast API). Lợi ích thực tế sẽ thấp hơn con số trên, vì dự báo thời tiết có sai số.
3. **Mô hình cây tận dụng thông tin này tốt hơn Ridge một chút.** Ở t+24, LightGBM giảm 8,5% so với 7,5% của Ridge, và lần đầu vượt Ridge trên test (6,44 so với 6,50). Điều này cho thấy tác động của thời tiết lên PM2.5 có phần phi tuyến, ví dụ hiệu ứng theo ngưỡng của mưa và gió.

## 6. Giải thích mô hình bằng SHAP (G2-22 → G2-24)

SHAP được tính bằng TreeSHAP có sẵn trong LightGBM (`pred_contrib`), cho mô hình LightGBM ablation c (seed 42), trên 5.000 giờ có nhãn đo thật của tập test TP.HCM. Đơn vị SHAP là thang z của PM2.5. Giá trị dương nghĩa là đặc trưng đẩy dự báo lên.

### 6.1. Tầm quan trọng toàn cục (G2-22; Hình `shap_bar.png`, `shap_beeswarm_h{1,6,24}.png`)

**Bảng 5.** Tỉ trọng tổng |SHAP| theo nhóm đặc trưng (%).

| Nhóm | t+1 | t+6 | t+24 |
|---|---|---|---|
| PM2.5 hiện tại & lag | **66,9** | 15,3 | **23,4** |
| PM2.5 thống kê trượt | 7,5 | **28,2** | 20,1 |
| PM2.5 chênh lệch | 6,0 | 4,0 | 1,1 |
| Thời gian của gốc t | 1,3 | 10,5 | 11,1 |
| Thời gian của giờ dự báo t+h | 2,7 | 5,6 | 3,8 |
| Nhiệt độ / độ ẩm / điểm sương | 3,9 | 11,9 | 13,3 |
| Gió | 7,5 | 16,6 | 17,0 |
| Áp suất | 2,9 | 5,3 | 6,6 |
| Mưa | 1,3 | 2,7 | 3,8 |

**Nhận xét.**
1. **Tầm ngắn chủ yếu dựa vào giá trị hiện tại.** Ở t+1, riêng `pm25_lag_0` có TB |SHAP| = 0,72, gấp hơn 10 lần đặc trưng đứng thứ hai (`pm25_diff_1`, 0,07). Điều này giải thích vì sao persistence đã rất mạnh ở t+1.
2. **Càng xa, mô hình càng dựa vào mức nền và bối cảnh.** Ở t+6, đặc trưng quan trọng nhất là trung bình 24 giờ (`pm25_roll_mean_24`), không còn là giá trị hiện tại. Mô hình dự báo theo xu hướng "quay về mức trung bình của ngày". Tỉ trọng của khí tượng (nhiệt độ, độ ẩm, gió, áp suất, mưa) tăng từ khoảng 16% ở t+1 lên khoảng 40% ở t+24.
3. **Các mối liên hệ có ý nghĩa vật lý** (Hình beeswarm t+6): độ ẩm cao làm giảm dự báo, áp suất cao làm tăng dự báo (khí quyển ổn định, ít khuếch tán), giờ gốc t vào ban đêm (`hour_cos` cao) làm tăng dự báo.
4. **Lưu ý về `is_lockdown`**: đặc trưng này đứng thứ 4 ở t+6 và t+24, dù trên test luôn bằng 0. Mô hình học được rằng giai đoạn giãn cách năm 2021 có PM2.5 thấp, nên khi không giãn cách nó cộng thêm một lượng gần như cố định. Đây là hiệu ứng "mức nền theo giai đoạn", không phải tín hiệu dự báo theo giờ.

### 6.2. Biểu đồ phụ thuộc: gió, mưa, giờ trong ngày (G2-23; Hình `shap_dependence.png`)

- **Giờ trong ngày.** Ở t+1, đóng góp của giờ dự báo có hai đỉnh: khoảng 5–7h (đỉnh lớn nhất lúc 6h, +0,076) và 18h (+0,031). Đáy rơi vào 11–14h (≈ −0,044). Đỉnh buổi sáng xuất hiện sớm hơn một chút so với giờ cao điểm giao thông 7–9h. Lý do là ban đêm và sáng sớm lớp khí quyển sát mặt đất ổn định, bụi tích tụ; khi mặt trời lên, lớp xáo trộn dày lên và pha loãng bụi vào buổi trưa. Ở t+6, mô hình phân biệt rõ ban ngày 10–15h (dự báo thấp) với ban đêm (dự báo cao). Ở t+24, đóng góp của giờ dự báo gần như bằng 0, vì t+24 trùng giờ với t, thông tin này đã có trong đặc trưng giờ của gốc t.
- **Gió.** Ở t+1 và t+6, gió mạnh làm giảm dự báo (khoảng +0,06 đến +0,09 khi gió yếu, khoảng −0,04 đến −0,06 khi gió mạnh), đúng với cơ chế khuếch tán. Ở t+24, quan hệ **đảo chiều**: gió mạnh tại t lại làm tăng dự báo (đến +0,20). Đây nhiều khả năng là tương quan theo mùa, không phải nhân quả. Ở TP.HCM, gió mạnh đi cùng gió mùa Đông Bắc của mùa khô, cũng là mùa PM2.5 cao. Mô hình dùng gió như một dấu hiệu nhận biết mùa.
- **Mưa.** Ảnh hưởng nhỏ hơn gió. Ở t+1, mưa 24h nhiều làm giảm nhẹ dự báo (rửa trôi bụi). Ở t+6, sau mưa rất lớn (> 20 mm) dự báo lại tăng (đến +0,18). Một cách giải thích là sau đợt mưa, PM2.5 đang ở mức thấp bất thường và mô hình dự báo nó hồi lên mức bình thường. Vì có ít giờ mưa lớn, các điểm ở cuối đường cong này kém tin cậy.
- SHAP mô tả **mô hình dùng đặc trưng như thế nào**, không chứng minh quan hệ nhân quả. Các quan hệ ngược trực giác ở trên cần được đọc theo hướng đó.

### 6.3. Mô hình train trên Bắc Kinh so với TP.HCM (G2-24; Hình `shap_bj_vs_hcm.png`)

So sánh mô hình train trên TP.HCM với mô hình train trên Bắc Kinh (chính là mô hình S1 ở RQ3). Cả hai được giải thích trên cùng dữ liệu test TP.HCM. Mô hình Bắc Kinh được giải thích thêm trên val Bắc Kinh để đối chiếu.

| | t+1 | t+6 | t+24 |
|---|---|---|---|
| Spearman giữa hai bảng xếp hạng tầm quan trọng | 0,39 | 0,29 | 0,52 |
| Số đặc trưng chung trong top 10 | 4 | 4 | 4 |

**Nhận xét.**
1. **Hai mô hình giống nhau ở tầm ngắn, khác nhau ở tầm xa.** Ở t+1, cả hai đều dựa chủ yếu vào PM2.5 hiện tại và lag (64,8–70,3%). Đây là phần động lực chung giữa hai thành phố, giải thích vì sao S1 vẫn dùng được ở RQ3. Ở t+6 và t+24, thứ hạng tầm quan trọng chỉ tương quan yếu (Spearman 0,29–0,52), và chỉ 4/10 đặc trưng hàng đầu trùng nhau.
2. **Mô hình Bắc Kinh dựa nhiều vào khí tượng hơn.** Gió chiếm 25–27% ở t+6 và t+24, so với 17% ở mô hình TP.HCM. Mô hình TP.HCM dựa nhiều hơn vào mức nền PM2.5 (thống kê trượt 20–28%, so với 7–10%) và vào thời gian (gốc t 10–11%, so với khoảng 5%). Ở Bắc Kinh, các đợt ô nhiễm nặng hình thành và tan đi theo hệ thống thời tiết (gió Bắc, front lạnh). Ở TP.HCM, biến động chủ yếu theo chu kỳ ngày và mức nền theo mùa.
3. **Lý giải vì sao Bắc Kinh làm hại t+24 ở RQ3.** Khi áp mô hình Bắc Kinh vào TP.HCM ở t+24, nhóm mưa chiếm tới **21%** tổng |SHAP|, gần gấp đôi chính nó trên dữ liệu Bắc Kinh (11,4%) và gấp 5,5 lần mô hình TP.HCM (3,8%). TP.HCM có lượng mưa lớn hơn nhiều so với những gì mô hình Bắc Kinh thấy khi train, nên mô hình phải ngoại suy ra ngoài miền dữ liệu đã học và cho dự báo lệch. Điều này ủng hộ giả thuyết ở Mục 4: quan hệ giữa thời tiết và PM2.5 không chuyển giao tốt giữa hai khí hậu, còn quan hệ giữa PM2.5 quá khứ và tương lai thì chuyển giao được.

## 7. Hạn chế

- Dữ liệu train TP.HCM chỉ khoảng 10 tháng (02–12/2021), chưa đủ một chu kỳ mùa. Val (01–02/2022) và test (03–06/2022) rơi vào các mùa khác nhau, nên siêu tham số và hiệu quả của khí tượng phụ thuộc mùa.
- Mô hình dự báo thấp ở các giờ ô nhiễm cao (Mục 2, ý 5).
- Mô hình cây chạy đa luồng nên kết quả lệch khoảng 0,01–0,05 µg/m³ giữa các máy. Kết quả chính thức được chạy trên cùng một máy.
- RQ3 chỉ làm với LightGBM. S2 dùng `init_model`, khác bản chất với fine-tune của mạng nơ-ron.
- SHAP tính cho 1 seed và trên tập test (03–06/2022). Mức độ quan trọng của khí tượng có thể khác ở mùa khô.
