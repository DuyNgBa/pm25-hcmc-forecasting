from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.gbm import gbm_config
from src.utils import ROOT

OUT = ROOT / "reports" / "tv1"
FILES = ["baselines", "ridge", "rf", "lightgbm", "xgboost"]
ORDER = ["persistence", "hourly_mean", "Ridge", "RandomForest", "LightGBM", "XGBoost", "LightGBM_default",
         "XGBoost_default"]
COLORS = {"Ridge": "#257de0", "RandomForest": "#f47230", "LightGBM": "#00b894", "XGBoost": "#f2a600",
          "persistence": "#8a8a8a"}
ABL_COLORS = {"a": "#257de0", "b": "#f47230", "c": "#00b894", "d": "#f2a600"}
ABL_NAME = {"a": "a: PM2.5 + thời gian", "b": "b: + cảm biến HealthyAir", "c": "c: + Open-Meteo",
            "d": "d: + 5 trạm lân cận"}
FOLDS = ["fold1", "fold2", "fold3", "fold4"]
METRICS = ["MAE", "RMSE", "R2", "MAE_high", "AQI_acc", "AQI_macroF1"]


def load() -> pd.DataFrame:
    parts = []
    for f in FILES:
        p = ROOT / "results" / f"{f}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["station"] == "ALL"].copy()
    df["ablation"] = df["ablation"].replace("-", "c")
    return df


def seed_mean(d: pd.DataFrame, keys) -> pd.DataFrame:
    g = d.groupby(keys)
    m = g[METRICS].mean()
    s = g[METRICS].std().fillna(0.0).add_suffix("_std")
    return pd.concat([m, s, g["seed"].nunique().rename("n_seeds"), g["n"].first()], axis=1).reset_index()


def cell(m, s) -> str:
    if pd.isna(m):
        return "—"
    return f"{m:.2f} ± {s:.2f}" if s and s > 0 else f"{m:.2f}"


def order_models(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["_o"] = d["model"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return d.sort_values(["_o", "model"]).drop(columns="_o")


def main_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["strategy"] == "S0") & (df["train_frac"] == 1.0)]


def rq1_test(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    d = main_rows(df)
    d = d[(d["eval_set"] == "test") & (d["ablation"] == "c")]
    s = order_models(seed_mean(d, ["model", "horizon"]))
    lines = ["## RQ1 — Tập test (03–06/2022), ablation c\n",
             "Giá trị = TB ± độ lệch chuẩn qua seed (mô hình có 1 seed chỉ ghi TB). Đơn vị µg/m³ (trừ R2, AQI).\n"]
    for metric in METRICS:
        t = s.assign(v=[cell(m, sd) for m, sd in zip(s[metric], s[f"{metric}_std"])]).pivot_table(
            index="model", columns="horizon", values="v", aggfunc="first", sort=False)
        t.columns = [f"t+{h}" for h in t.columns]
        lines += [f"\n### {metric}\n", t.to_markdown()]
    return s, "\n".join(lines) + "\n"


def rq1_rolling(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    d = main_rows(df)
    d = d[d["eval_set"].isin(FOLDS) & (d["ablation"] == "c")]
    per_fold = seed_mean(d, ["model", "eval_set", "horizon"])
    agg = per_fold.groupby(["model", "horizon"]).agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                                                     RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                                                     n_folds=("eval_set", "nunique")).reset_index()
    pers = per_fold[per_fold["model"] == "persistence"].set_index(["eval_set", "horizon"])["MAE"]
    per_fold["beat_pers"] = [m < pers.get((e, h), np.inf) for m, e, h in
                             zip(per_fold["MAE"], per_fold["eval_set"], per_fold["horizon"])]
    best = per_fold[~per_fold["model"].isin(["persistence", "hourly_mean"]) &
                    ~per_fold["model"].str.endswith("_default")]
    best = best.loc[best.groupby(["eval_set", "horizon"])["MAE"].idxmin()]
    wins = best.groupby(["model", "horizon"]).size().rename("so_fold_tot_nhat").reset_index()
    agg = order_models(agg.merge(wins, on=["model", "horizon"], how="left").fillna({"so_fold_tot_nhat": 0}))
    lines = ["## RQ1 — Rolling-origin (4 fold, 11/2021 → 06/2022), ablation c\n",
             "MAE TB ± độ lệch chuẩn **qua 4 fold** (mỗi fold đã lấy TB qua seed).\n"]
    t = agg.assign(v=[cell(m, s) for m, s in zip(agg["MAE_mean"], agg["MAE_std"])]).pivot_table(
        index="model", columns="horizon", values="v", aggfunc="first", sort=False)
    t.columns = [f"t+{h}" for h in t.columns]
    lines += ["\n### MAE qua 4 fold\n", t.to_markdown()]
    w = agg.pivot_table(index="model", columns="horizon", values="so_fold_tot_nhat", aggfunc="first", sort=False)
    w.columns = [f"t+{h}" for h in w.columns]
    lines += ["\n### Số fold mô hình đạt MAE thấp nhất\n", w.fillna(0).astype(int).to_markdown()]
    pf = order_models(per_fold).pivot_table(index="model", columns=["horizon", "eval_set"], values="MAE",
                                            aggfunc="first", sort=False)
    pf.columns = [f"t+{h} {e}" for h, e in pf.columns]
    lines += ["\n### MAE từng fold\n", pf.round(2).to_markdown()]
    bp = per_fold[~per_fold["model"].isin(["persistence"])].groupby(["model", "horizon"])["beat_pers"].sum()
    bp = bp.unstack()
    bp.columns = [f"t+{h}" for h in bp.columns]
    lines += ["\n### Số fold thắng persistence (trên 4)\n", bp.astype(int).to_markdown()]
    return per_fold, "\n".join(lines) + "\n"


def rq2(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    models = [{"lightgbm": "LightGBM", "ridge": "Ridge", "xgboost": "XGBoost", "rf": "RandomForest"}[m]
              for m in gbm_config()["rq2"]["models"]]
    d = main_rows(df)
    d = d[d["model"].isin(models) & d["ablation"].isin(list("abcd"))]
    test = seed_mean(d[d["eval_set"] == "test"], ["model", "ablation", "horizon"])
    rf = seed_mean(d[d["eval_set"].isin(FOLDS)], ["model", "ablation", "eval_set", "horizon"])
    roll = rf.groupby(["model", "ablation", "horizon"]).agg(MAE_roll=("MAE", "mean"),
                                                            MAE_roll_std=("MAE", "std")).reset_index()
    t = test.merge(roll, on=["model", "ablation", "horizon"], how="left")
    base = t[t["ablation"] == "a"].set_index(["model", "horizon"])
    t["delta_test_pct"] = [100 * (m / base["MAE"].get((mo, h), np.nan) - 1)
                           for m, mo, h in zip(t["MAE"], t["model"], t["horizon"])]
    t["delta_roll_pct"] = [100 * (m / base["MAE_roll"].get((mo, h), np.nan) - 1)
                           for m, mo, h in zip(t["MAE_roll"], t["model"], t["horizon"])]
    lines = ["## RQ2 — Ablation đặc trưng (a → b → c → d)\n",
             "a: PM2.5 quá khứ + thời gian · b: a + nhiệt độ/độ ẩm cảm biến HealthyAir · "
             "c: a + khí tượng Open-Meteo · d: c + PM2.5 5 trạm lân cận. Cùng siêu tham số (bộ tốt nhất của c).\n"]
    for mo in models:
        g = t[t["model"] == mo].sort_values(["horizon", "ablation"])
        if g.empty:
            continue
        g = g.assign(test=[cell(m, s) for m, s in zip(g["MAE"], g["MAE_std"])],
                     roll=[cell(m, s) for m, s in zip(g["MAE_roll"], g["MAE_roll_std"])],
                     d_test=g["delta_test_pct"].map("{:+.1f}%".format),
                     d_roll=g["delta_roll_pct"].map("{:+.1f}%".format))
        out = g[["horizon", "ablation", "test", "d_test", "roll", "d_roll"]].rename(columns={
            "horizon": "tầm", "test": "MAE test", "d_test": "so với a (test)", "roll": "MAE rolling (TB 4 fold)",
            "d_roll": "so với a (rolling)"})
        lines += [f"\n### {mo}\n", out.to_markdown(index=False)]
    return t, "\n".join(lines) + "\n"


def rq3(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    tc = gbm_config()["transfer"]
    name = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}[tc["model"]]
    d = df[(df["model"] == name) & (df["eval_set"] == "test") & (df["ablation"] == tc["ablation"])
           & df["strategy"].isin(["S0", "S1", "S2", "S3"])]
    s = seed_mean(d, ["strategy", "train_frac", "horizon"])
    if s.empty:
        return s, "## RQ3\n\nChưa có kết quả.\n"
    s = s.assign(v=[cell(m, sd) for m, sd in zip(s["MAE"], s["MAE_std"])])
    t = s.pivot_table(index=["strategy", "train_frac"], columns="horizon", values="v", aggfunc="first")
    t.columns = [f"t+{h}" for h in t.columns]
    s0 = s[s["strategy"] == "S0"].set_index(["train_frac", "horizon"])["MAE"]
    s["vs_S0_pct"] = [100 * (m / s0.get((f, h), np.nan) - 1) for m, f, h in
                      zip(s["MAE"], s["train_frac"], s["horizon"])]
    dlt = s[s["strategy"] != "S0"].pivot_table(index=["strategy", "train_frac"], columns="horizon",
                                                values="vs_S0_pct", aggfunc="first")
    dlt.columns = [f"t+{h}" for h in dlt.columns]
    lines = [f"## RQ3 — Học chuyển giao từ Bắc Kinh ({name}, ablation {tc['ablation']}, test TP.HCM)\n",
             "S0: chỉ TP.HCM · S1: zero-shot (train Bắc Kinh) · S2: pretrain Bắc Kinh + train tiếp bằng init_model · "
             f"S3: train chung, cờ is_hcm, TP.HCM chiếm {tc['hcm_share']:.0%} trọng số.\n",
             "\n### MAE (µg/m³), TB ± độ lệch chuẩn qua seed\n", t.to_markdown(),
             "\n### Chênh lệch MAE so với S0 cùng lượng dữ liệu (âm = tốt hơn; S1 so với S0 100%)\n",
             (dlt.round(1).astype(str) + "%").to_markdown()]
    return s, "\n".join(lines) + "\n"


def oracle_section(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    d = main_rows(df)
    d = d[d["ablation"].isin(["c", "c_oracle"]) & d["model"].isin(["LightGBM", "Ridge", "XGBoost", "RandomForest"])]
    if not (d["ablation"] == "c_oracle").any():
        return pd.DataFrame(), "## G2-21 — Khí tượng thực tại t+h\n\nChưa có kết quả.\n"
    models = sorted(set(d.loc[d["ablation"] == "c_oracle", "model"]))
    d = d[d["model"].isin(models)]
    test = seed_mean(d[d["eval_set"] == "test"], ["model", "ablation", "horizon"])
    pf = seed_mean(d[d["eval_set"].isin(FOLDS)], ["model", "ablation", "eval_set", "horizon"])
    roll = pf.groupby(["model", "ablation", "horizon"])["MAE"].mean().rename("MAE_roll").reset_index()
    t = test.merge(roll, on=["model", "ablation", "horizon"])
    w = t.pivot_table(index=["model", "horizon"], columns="ablation", values=["MAE", "MAE_roll"])
    out = pd.DataFrame({
        "MAE test c": w[("MAE", "c")], "MAE test c_oracle": w[("MAE", "c_oracle")],
        "đổi (test)": (100 * (w[("MAE", "c_oracle")] / w[("MAE", "c")] - 1)).map("{:+.1f}%".format),
        "MAE rolling c": w[("MAE_roll", "c")], "MAE rolling c_oracle": w[("MAE_roll", "c_oracle")],
        "đổi (rolling)": (100 * (w[("MAE_roll", "c_oracle")] / w[("MAE_roll", "c")] - 1)).map("{:+.1f}%".format),
    }).round(3).reset_index().rename(columns={"horizon": "tầm"})
    lines = ["## G2-21 — Thiết lập phụ: khí tượng thực tại t+h (giới hạn trên)\n",
             "c_oracle = c + khí tượng Open-Meteo thật tại giờ được dự báo t+h (nhiệt, ẩm, điểm sương, gió, áp suất, "
             "mưa) và TB mưa/tốc độ gió trong (t, t+h]. Giả sử có dự báo thời tiết hoàn hảo; không dùng trong "
             "thiết lập chính. Cùng siêu tham số với c.\n", out.to_markdown(index=False)]
    return t, "\n".join(lines) + "\n"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)


def fig_rolling(per_fold: pd.DataFrame, test: pd.DataFrame) -> None:
    models = [m for m in ["persistence", "Ridge", "RandomForest", "LightGBM", "XGBoost"]
              if m in set(per_fold["model"])]
    sets = FOLDS + ["test"]
    allp = pd.concat([per_fold[["model", "eval_set", "horizon", "MAE"]],
                      test.assign(eval_set="test")[["model", "eval_set", "horizon", "MAE"]]])
    hs = sorted(allp["horizon"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 3.6))
    for ax, h in zip(np.atleast_1d(axes), hs):
        for m in models:
            g = allp[(allp["model"] == m) & (allp["horizon"] == h)].set_index("eval_set").reindex(sets)
            ax.plot(range(len(sets)), g["MAE"], marker="o", ms=5, lw=2 if m != "persistence" else 1.2,
                    ls="-" if m != "persistence" else "--", color=COLORS[m], label=m)
        ax.set_xticks(range(len(sets)), ["F1\n11–12/21", "F2\n01–02/22", "F3\n03–04/22", "F4\n05–06/22", "Test\n03–06/22"],
                      fontsize=8)
        ax.set_title(f"t+{h}h", fontsize=10)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("MAE (µg/m³)")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("RQ1 — MAE theo từng fold rolling-origin và tập test (ablation c)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "rq1_rolling.png", dpi=150)
    plt.close(fig)


def fig_ablation(t: pd.DataFrame) -> None:
    for mo, g in t.groupby("model"):
        hs = sorted(g["horizon"].unique())
        abls = [a for a in "abcd" if a in set(g["ablation"])]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        wdt = 0.8 / len(abls)
        for i, a in enumerate(abls):
            ga = g[g["ablation"] == a].set_index("horizon").reindex(hs)
            x = np.arange(len(hs)) + (i - (len(abls) - 1) / 2) * wdt
            ax.bar(x, ga["MAE"], width=wdt * 0.92, color=ABL_COLORS[a], label=ABL_NAME[a],
                   yerr=ga["MAE_std"].where(ga["MAE_std"] > 0), error_kw={"lw": 1, "capsize": 2})
        ax.set_xticks(range(len(hs)), [f"t+{h}h" for h in hs])
        ax.set_ylabel("MAE test (µg/m³)")
        ax.set_title(f"RQ2 — {mo}: ảnh hưởng của từng nhóm đặc trưng", fontsize=11)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _style(ax)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"rq2_ablation_{mo}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    df = load()
    test, md1 = rq1_test(df)
    per_fold, md2 = rq1_rolling(df)
    t2, md3 = rq2(df)
    t3, md4 = rq3(df)
    t4, md5 = oracle_section(df)
    test.to_csv(OUT / "rq1_test.csv", index=False, float_format="%.4f")
    per_fold.to_csv(OUT / "rq1_rolling_per_fold.csv", index=False, float_format="%.4f")
    t2.to_csv(OUT / "rq2_ablation.csv", index=False, float_format="%.4f")
    t3.to_csv(OUT / "rq3_transfer.csv", index=False, float_format="%.4f")
    if not t4.empty:
        t4.to_csv(OUT / "oracle_meteo.csv", index=False, float_format="%.4f")
    head = ["# Kết quả TV1 (Duy Ngô) — Ridge, Random Forest, LightGBM, XGBoost\n",
            "Sinh tự động bởi `python -m src.models.report_tv1` từ `results/*.csv` (station = ALL). "
            "SHAP (G2-22 → G2-24): `reports/tv1/shap_summary.md`.\n"]
    (OUT / "tv1_results.md").write_text("\n".join(head + [md1, md2, md3, md4, md5]), encoding="utf-8")
    if not per_fold.empty:
        fig_rolling(per_fold, test)
    if not t2.empty:
        fig_ablation(t2)
    print("Đã ghi reports/tv1/tv1_results.md, các file csv và reports/tv1/figures/*.png")


if __name__ == "__main__":
    main()
