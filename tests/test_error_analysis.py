"""G3-07/08: chỉ số giờ ô nhiễm cao và chọn cấu hình chính (không cần dữ liệu thật)."""
import numpy as np
import pandas as pd

from src.analysis.error_analysis import exceed_scores, main_runs


def test_exceed_scores_counts_and_bias():
    yt = np.array([10, 40, 50, 60, np.nan, 20.0])
    yp = np.array([12, 30, 55, 70, 80, 40.0])
    r = exceed_scores(yt, yp)
    assert r["n_high"] == 3                       # 40, 50, 60 (bỏ NaN)
    assert np.isclose(r["recall_exceed"], 2 / 3)  # 55, 70 vượt; 30 thì không
    assert np.isclose(r["precision_exceed"], 2 / 3)  # dự báo vượt: 55, 70, 40 (y=20)
    assert np.isclose(r["bias_high"], (-10 + 5 + 10) / 3)


def test_main_runs_keeps_v10_and_ablation_L():
    rows = []
    for L in (24, 48):
        for s in (42, 43):
            rows.append(dict(model="M", run_id=f"M_{L}_{s}", strategy="S0", ablation="c", train_frac=1.0,
                             eval_set="test", L=L, seed=s, notes="data=v1.0"))
    rows.append(dict(model="M", run_id="M_a", strategy="S0", ablation="a", train_frac=1.0, eval_set="test", L=48,
                     seed=42, notes="data=v1.0"))
    rows.append(dict(model="Old", run_id="O", strategy="S0", ablation="c", train_frac=1.0, eval_set="test", L=24,
                     seed=42, notes="data=v0.9-dev"))
    runs, notes = main_runs(pd.DataFrame(rows), None)
    assert set(runs["run_id"]) == {"M_48_42", "M_48_43"}
    assert any("Old" in n for n in notes)
