"""G3-07, G3-08 (TV2 – Minh Trí): phân tích lỗi theo tầm dự báo, loại khu vực, giờ ô nhiễm cao, giai đoạn giãn cách.

    python -m src.analysis.error_analysis                     # mọi mô hình có dự đoán v1.0 trong results/preds/
    python -m src.analysis.error_analysis --models PatchTST LSTM GRU LightGBM

Không train. Chỉ đọc results/*.csv (để biết run_id của cấu hình chính) + results/preds/<run_id>__test.parquet,
và dựng lại persistence trong bộ nhớ (không ghi đè results/baselines.csv).

Cấu hình so sánh của mỗi mô hình ("cấu hình chính"): test, S0, ablation (c), 100% train, L chính của mô hình
(L dùng cho các thí nghiệm ablation a/b/d của chính mô hình đó), mọi seed có sẵn. Độ đo tính trên TỪNG seed rồi lấy
trung bình ± độ lệch chuẩn. Chỉ nhận kết quả ghi "data=v1.0", và mỗi lần chạy phải có ĐÚNG tập (trạm, gốc t, tầm) và
y_true như persistence; lần chạy nào lệch thì bị loại và được liệt kê trong báo cáo.

Đầu ra: reports/analysis/
  g3_07_08_error_analysis.md            báo cáo (bảng + câu mô tả tự sinh; ✍️ chỗ cần Trí viết nhận xét)
  g3_07_by_horizon.csv                  MAE/RMSE/R²/MAE_high theo tầm, % tốt hơn persistence
  g3_07_by_area.csv, g3_07_by_station.csv
  g3_08_high_pollution.csv              giờ PM2.5 > 35,4: MAE, độ lệch (ŷ − y), recall/precision/F1 vượt ngưỡng
  g3_08_lockdown_descriptive.csv        PM2.5 trước / trong / sau giãn cách (mô tả, vì không tập đánh giá nào chứa giãn cách)
  figures/g3_07_mae_by_area.png, g3_08_high_pollution.png, g3_08_lockdown_timeline.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval.metrics import HIGH_THRESHOLD, add_area_type, regression_scores, wide_to_long  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

OUT = ROOT / "reports" / "analysis"
KEY = ["station_id", "time_origin", "horizon"]
HORIZONS = (1, 6, 24)
DATA_VERSION = "v1.0"
SKIP_FILES = {"results_template.csv", "beijing_reference.csv", "baselines.csv"}

# Màu theo MÔ HÌNH (cố định, không theo thứ hạng). Đã kiểm tra bằng validate_palette.js (CVD ΔE ≥ 11,8).
MODEL_COLOR = {"LSTM": "#257de0", "GRU": "#f47230", "PatchTST": "#00b894", "LightGBM": "#f2a600",
               "Seq2Seq-LSTM": "#ee7fac", "Seq2Seq-GRU": "#b5446e", "XGBoost": "#6a4ce2", "RandomForest": "#008a17", "Ridge": "#9b9b9b"}
PERSIST_COLOR = "#7a7a7a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e5e1"
AREA_VI = {"urban_background": "Nền đô thị (hcm_01)", "traffic": "Giao thông (hcm_02, hcm_05)",
           "industrial": "Công nghiệp (hcm_03)", "residential": "Dân cư (hcm_04)",
           "traffic_residential": "Giao thông – dân cư (hcm_06)"}


# ------------------------------------------------------------------ nạp dữ liệu
def load_results(cfg) -> pd.DataFrame:
    parts = []
    for p in sorted((ROOT / cfg["paths"]["results_dir"]).glob("*.csv")):
        if p.name in SKIP_FILES or p.name.startswith("hpo_"):
            continue
        d = pd.read_csv(p)
        if {"run_id", "model", "strategy", "ablation", "eval_set"} <= set(d.columns):
            parts.append(d.assign(source=p.name))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def data_version_of(notes) -> str | None:
    m = re.search(r"data=([^;\s]+)", str(notes))
    return m.group(1) if m else None


def main_runs(res: pd.DataFrame, models: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    """(model, run_id, seed, L) của cấu hình chính + danh sách ghi chú về những gì bị loại."""
    notes = []
    d = res[(res["eval_set"] == "test") & (res["strategy"] == "S0") & (res["ablation"] == "c")
            & (res["train_frac"].astype(float) == 1.0)]
    if models:
        d = d[d["model"].isin(models)]
    dv = d["notes"].map(data_version_of)
    stale = d[dv != DATA_VERSION]
    for m, g in stale.groupby("model"):
        notes.append(f"{m}: bỏ {g['run_id'].nunique()} lần chạy không phải data={DATA_VERSION} "
                     f"(ghi {sorted(set(g['notes'].map(data_version_of).astype(str)))})")
    d = d[dv == DATA_VERSION]
    rows = []
    for m, g in d.groupby("model"):
        ab = res[(res["model"] == m) & res["ablation"].isin(["a", "b", "d"]) & (res["eval_set"] == "test")]
        L = int(ab["L"].mode().iloc[0]) if len(ab) else int(g["L"].mode().iloc[0])
        gg = g[g["L"] == L].drop_duplicates("run_id")
        if g["L"].nunique() > 1:
            notes.append(f"{m}: có nhiều L {sorted(int(x) for x in g['L'].unique())}, dùng L = {L} (L của các thí nghiệm ablation)")
        rows += [{"model": m, "run_id": r.run_id, "seed": int(r.seed), "L": L} for r in gg.itertuples()]
    return pd.DataFrame(rows), notes


def persistence_preds(cfg) -> pd.DataFrame:
    """Persistence trên tập gốc t chung (giống src.baselines, L_ref = 72) – dựng trong bộ nhớ, không ghi file."""
    from src.baselines import FEATS, L_REF, persistence
    from src.data.pipeline import prepare

    P = prepare("hcm", cfg=cfg, save_scaler=False)
    ws = P.windows("test", FEATS, L=L_REF)
    return wide_to_long(ws.meta(), ws.y_true_ug(), persistence(ws), HORIZONS, model="persistence",
                        config="persistence")


def load_preds(runs: pd.DataFrame, ref: pd.DataFrame, cfg) -> tuple[pd.DataFrame, list[str]]:
    """Nạp dự đoán; chỉ giữ lần chạy có đúng tập khoá và y_true như persistence."""
    notes, parts = [], []
    pdir = ROOT / cfg["paths"]["preds_dir"] if "preds_dir" in cfg["paths"] else ROOT / "results" / "preds"
    r = ref.set_index(KEY)["y_true"].sort_index()
    for row in runs.itertuples():
        f = pdir / f"{row.run_id}__test.parquet"
        if not f.exists():
            notes.append(f"{row.model} seed {row.seed}: thiếu file {f.name}")
            continue
        p = pd.read_parquet(f)
        p = p[p["horizon"].isin(HORIZONS)]
        q = p.set_index(KEY)["y_true"].sort_index()
        if len(q) != len(r) or not q.index.equals(r.index):
            notes.append(f"{row.model} seed {row.seed}: tập (trạm, gốc t, tầm) khác persistence → loại")
            continue
        if not np.allclose(q.to_numpy(), r.to_numpy(), equal_nan=True, atol=1e-6):
            notes.append(f"{row.model} seed {row.seed}: y_true khác persistence → loại")
            continue
        parts.append(p.assign(model=row.model, seed=row.seed, run_id=row.run_id))
    parts.append(ref.assign(seed=0, run_id="persistence"))
    return pd.concat(parts, ignore_index=True), notes


# ------------------------------------------------------------------ độ đo
def exceed_scores(yt, yp, thr=HIGH_THRESHOLD) -> dict:
    ok = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[ok], yp[ok]
    hi, ph = yt > thr, yp > thr
    tp = int((hi & ph).sum())
    rec = tp / hi.sum() if hi.any() else np.nan
    pre = tp / ph.sum() if ph.any() else np.nan
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else np.nan
    return {"n_high": int(hi.sum()), "MAE_high": float(np.abs(yp - yt)[hi].mean()) if hi.any() else np.nan,
            "bias_high": float((yp - yt)[hi].mean()) if hi.any() else np.nan,
            "recall_exceed": rec, "precision_exceed": pre, "F1_exceed": f1, "n_pred_high": int(ph.sum())}


def per_run(preds: pd.DataFrame, by: list[str], fn) -> pd.DataFrame:
    rows = []
    for keys, g in preds.groupby(["model", "seed"] + by, sort=True):
        rows.append({**dict(zip(["model", "seed"] + by, keys)), **fn(g["y_true"].to_numpy(), g["y_pred"].to_numpy())})
    return pd.DataFrame(rows)


def over_seeds(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    g = df.groupby(["model"] + by)
    out = g[metrics].mean()
    sd = g[metrics].std().fillna(0).add_suffix("_std")
    n = g.size().rename("n_seeds")
    first_n = g["n"].first() if "n" in df else None
    out = out.join(sd).join(n)
    if first_n is not None:
        out = out.join(first_n)
    return out.reset_index()


def add_skill(t: pd.DataFrame, by: list[str], metric="MAE") -> pd.DataFrame:
    base = t[t["model"] == "persistence"].set_index(by)[metric]
    t[f"{metric}_persistence"] = t.set_index(by).index.map(base)
    t[f"skill_vs_persistence_pct"] = ((1 - t[metric] / t[f"{metric}_persistence"]) * 100).round(1)
    return t


def model_order(models) -> list[str]:
    known = [m for m in MODEL_COLOR if m in set(models)]
    return known + sorted(set(models) - set(known) - {"persistence"}) + (["persistence"] if "persistence" in set(models) else [])


def color(m):
    return PERSIST_COLOR if m == "persistence" else MODEL_COLOR.get(m, "#444444")


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


# ------------------------------------------------------------------ hình
def fig_area(area: pd.DataFrame, path: Path):
    models = model_order(area["model"].unique())
    areas = list(AREA_VI)
    areas = [a for a in areas if a in set(area["area_type"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.55 * len(areas) + 1.8), sharey=True)
    off = np.linspace(-0.25, 0.25, len(models)) if len(models) > 1 else [0]
    for ax, h in zip(axes, HORIZONS):
        d = area[area["horizon"] == h]
        for k, m in enumerate(models):
            dm = d[d["model"] == m].set_index("area_type").reindex(areas)
            y = np.arange(len(areas)) + off[k]
            ax.errorbar(dm["MAE"], y, xerr=dm.get("MAE_std"), fmt="o" if m != "persistence" else "D",
                        ms=7, color=color(m), ecolor=color(m), elinewidth=1.2, capsize=0,
                        mec="white", mew=1, label=m, zorder=3)
        ax.set_title(f"t+{h} giờ", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("MAE trên test (µg/m³)", color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_yticks(range(len(areas)), [AREA_VI[a] for a in areas])
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("G3-07. Sai số theo loại khu vực và tầm dự báo (TB qua seed, thanh ngang = ± độ lệch chuẩn)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_high(high: pd.DataFrame, path: Path):
    models = model_order(high["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in models:
        d = high[high["model"] == m].sort_values("horizon")
        ls = "--" if m == "persistence" else "-"
        axes[0].plot(d["horizon"], d["bias_high"], ls, marker="o", ms=8, lw=2, color=color(m), mec="white", label=m)
        axes[1].plot(d["horizon"], d["recall_exceed"] * 100, ls, marker="o", ms=8, lw=2, color=color(m), mec="white",
                     label=m)
    axes[0].axhline(0, color=MUTED, lw=1)
    axes[0].set_title("Độ lệch ŷ − y trên giờ PM2.5 > 35,4 (âm = dự báo thấp)", loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("µg/m³", color=MUTED)
    axes[1].set_title("% giờ vượt 35,4 được dự báo vượt ngưỡng (recall)", loc="left", fontsize=10, color=INK)
    axes[1].set_ylabel("%", color=MUTED)
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xticks(HORIZONS, [f"t+{h}" for h in HORIZONS])
        style(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("G3-08. Giờ ô nhiễm cao trên test (TB qua seed)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_lockdown(df: pd.DataFrame, cfg, lock_rng, path: Path):
    real = df[(df["is_imputed"] == 0) & df["pm25"].notna()]
    daily = real.set_index("time")["pm25"].resample("D").mean()
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.axvspan(*lock_rng, color="#ececec", lw=0, zorder=0)
    ax.text(lock_rng[0] + (lock_rng[1] - lock_rng[0]) / 2, 0.97, "Giãn cách\n(chỉ có trong train)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color=MUTED)
    ax.plot(daily.index, daily.values, lw=1.5, color="#257de0")
    sp = cfg["splits"]["hcm"]
    for name in ("val", "test"):
        t0 = pd.Timestamp(sp[name][0])
        ax.axvline(t0, color=MUTED, lw=1, ls=":")
        ax.text(t0, 0.97, f" {name} →", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=MUTED)
    ax.axhline(HIGH_THRESHOLD, color="#d14b4b", lw=1, ls="--")
    ax.text(daily.index[0], HIGH_THRESHOLD, " 35,4 µg/m³", va="bottom", fontsize=8, color="#d14b4b")
    ax.set_ylabel("PM2.5 TB ngày, 6 trạm (µg/m³)", color=MUTED, fontsize=9)
    style(ax)
    ax.set_title("G3-08. PM2.5 TP.HCM theo ngày và vị trí giai đoạn giãn cách so với các tập dữ liệu",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ giãn cách (mô tả)
def lockdown_table(df: pd.DataFrame, cfg) -> tuple[pd.DataFrame, tuple, dict]:
    t_lock = df.loc[df["is_lockdown"] == 1, "time"]
    lock_rng = (t_lock.min(), t_lock.max())
    train_end = pd.Timestamp(cfg["splits"]["hcm"]["train"][1])
    real = df[(df["is_imputed"] == 0) & df["pm25"].notna()].copy()
    real["phase"] = np.select(
        [real["time"] < lock_rng[0], real["time"] <= lock_rng[1], real["time"] <= train_end],
        ["1_truoc_gian_cach", "2_gian_cach", "3_sau_gian_cach_den_het_train"], "4_val_test")
    t = real.groupby(["station_id", "phase"])["pm25"].agg(["count", "mean", "median"]).round(2).reset_index()
    allst = real.groupby("phase")["pm25"].agg(["count", "mean", "median"]).round(2).reset_index().assign(station_id="ALL")
    t = pd.concat([t, allst], ignore_index=True)
    tr = real[real["time"] <= train_end]
    info = {"lock_start": lock_rng[0], "lock_end": lock_rng[1],
            "share_train_hours": float((tr["time"].between(*lock_rng)).mean()),
            "share_eval_hours": float(real.loc[real["time"] > train_end, "time"].between(*lock_rng).mean())}
    folds = cfg.get("rolling_origin", {}).get("hcm", [])
    info["eval_covers_lockdown"] = any(
        pd.Timestamp(f[k][0]) <= lock_rng[1] and pd.Timestamp(f[k][1]) >= lock_rng[0]
        for f in folds for k in ("val", "test") if k in f) or \
        pd.Timestamp(cfg["splits"]["hcm"]["test"][0]) <= lock_rng[1]
    return t, lock_rng, info


# ------------------------------------------------------------------ báo cáo
def md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    lines = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and pd.notna(v):
                cells.append(fmt[c](v) if callable(fmt[c]) else format(v, fmt[c]))
            else:
                cells.append("" if pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(lines)


def pm(df, m, s, nd=2):
    return df.apply(lambda r: f"{r[m]:.{nd}f} ± {r[s]:.{nd}f}" if r["model"] != "persistence" else f"{r[m]:.{nd}f}",
                    axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="mặc định: mọi mô hình có dự đoán v1.0")
    a = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    res = load_results(cfg)
    runs, notes = main_runs(res, a.models)
    ref = persistence_preds(cfg)
    preds, n2 = load_preds(runs, ref, cfg)
    notes += n2
    preds = add_area_type(preds, cfg)
    used = preds.groupby("model")["seed"].nunique()
    print("Mô hình dùng:", used.to_dict())

    reg = lambda yt, yp: regression_scores(yt, yp)  # noqa: E731
    hz = add_skill(over_seeds(per_run(preds, ["horizon"], reg), ["horizon"], ["MAE", "RMSE", "R2", "MAE_high"]),
                   ["horizon"])
    area = add_skill(over_seeds(per_run(preds, ["area_type", "horizon"], reg), ["area_type", "horizon"],
                                ["MAE", "RMSE", "R2"]), ["area_type", "horizon"])
    st = add_skill(over_seeds(per_run(preds, ["station_id", "horizon"], reg), ["station_id", "horizon"],
                              ["MAE", "RMSE", "R2"]), ["station_id", "horizon"])
    hi_runs = per_run(preds, ["horizon"], exceed_scores)
    high = over_seeds(hi_runs.assign(n=hi_runs["n_high"]), ["horizon"],
                      ["MAE_high", "bias_high", "recall_exceed", "precision_exceed", "F1_exceed"])
    df = pd.read_parquet(ROOT / "data" / "processed" / "hcm_schema.parquet")
    lock, lock_rng, info = lockdown_table(df, cfg)

    order = {m: i for i, m in enumerate(model_order(preds["model"].unique()))}
    for t in (hz, area, st, high):
        t.sort_values(by=[c for c in ("horizon",) if c in t] + ["model"], key=lambda s: s.map(order) if s.name == "model" else s,
                      inplace=True)
    hz.round(4).to_csv(OUT / "g3_07_by_horizon.csv", index=False)
    area.round(4).to_csv(OUT / "g3_07_by_area.csv", index=False)
    st.round(4).to_csv(OUT / "g3_07_by_station.csv", index=False)
    high.round(4).to_csv(OUT / "g3_08_high_pollution.csv", index=False)
    lock.to_csv(OUT / "g3_08_lockdown_descriptive.csv", index=False)
    fig_area(area, OUT / "figures" / "g3_07_mae_by_area.png")
    fig_high(high, OUT / "figures" / "g3_08_high_pollution.png")
    fig_lockdown(df, cfg, lock_rng, OUT / "figures" / "g3_08_lockdown_timeline.png")

    # ---------- câu mô tả tự sinh (chỉ nêu số, không diễn giải)
    facts = []
    for h in HORIZONS:
        d = area[(area["horizon"] == h) & (area["model"] != "persistence")]
        for m, g in d.groupby("model"):
            w, b = g.loc[g["MAE"].idxmax()], g.loc[g["MAE"].idxmin()]
            facts.append(f"- {m}, t+{h}: khó nhất là **{AREA_VI.get(w.area_type, w.area_type)}** (MAE {w.MAE:.2f}), "
                         f"dễ nhất là **{AREA_VI.get(b.area_type, b.area_type)}** (MAE {b.MAE:.2f}).")
    hf = []
    for m, g in high[high["model"] != "persistence"].groupby("model"):
        g = g.set_index("horizon")
        hf.append(f"- {m}: độ lệch trên giờ > 35,4 là {', '.join(f't+{h} {g.loc[h, 'bias_high']:+.1f}' for h in HORIZONS)} µg/m³; "
                  f"recall vượt ngưỡng {', '.join(f't+{h} {100 * g.loc[h, 'recall_exceed']:.0f}%' for h in HORIZONS)}.")

    hzv = hz.assign(MAE_txt=pm(hz, "MAE", "MAE_std"), RMSE_txt=pm(hz, "RMSE", "RMSE_std"),
                    MAEh_txt=pm(hz, "MAE_high", "MAE_high_std"))
    hiv = high.assign(bias_txt=pm(high, "bias_high", "bias_high_std", 1), MAEh_txt=pm(high, "MAE_high", "MAE_high_std"))
    lk = lock[lock["station_id"] == "ALL"]
    md = [
        "# G3-07, G3-08. Phân tích lỗi (TV2 – Minh Trí)", "",
        f"Sinh bởi `python -m src.analysis.error_analysis`. Dữ liệu `{DATA_VERSION}`, tập **test** (03–06/2022), "
        "cấu hình chính của mỗi mô hình (S0, ablation c, 100% train), độ đo tính trên từng seed rồi lấy TB ± độ lệch chuẩn. "
        f"Mọi mô hình dùng chung tập (trạm, gốc t, tầm) và y_true với persistence; chỉ giờ đo thật. Ngưỡng ô nhiễm cao: 35,4 µg/m³.", "",
        "**Mô hình có trong phân tích:** " + ", ".join(f"{m} ({n} seed)" for m, n in used.items() if m != "persistence")
        + ", persistence.", "",
    ]
    if notes:
        md += ["**Đã loại / lưu ý:**", ""] + [f"- {n}" for n in notes] + [""]
    md += ["## G3-07a. Theo tầm dự báo", "",
           md_table(hzv, ["model", "horizon", "MAE_txt", "RMSE_txt", "R2", "MAEh_txt", "skill_vs_persistence_pct", "n"],
                    {"R2": ".3f"}).replace("MAE_txt", "MAE").replace("RMSE_txt", "RMSE").replace("MAEh_txt", "MAE_high")
           .replace("skill_vs_persistence_pct", "% tốt hơn persistence (MAE)"), "",
           "## G3-07b. Theo loại khu vực", "",
           "![](figures/g3_07_mae_by_area.png)", "", *facts, "",
           "Bảng đầy đủ: `g3_07_by_area.csv`, theo từng trạm: `g3_07_by_station.csv`.", "",
           "✍️ Nhận xét: khu vực nào khó dự báo nhất và vì sao (giao thông biến động theo giờ cao điểm, công nghiệp có đỉnh "
           "đột ngột…); khoảng cách giữa các mô hình có đổi theo khu vực không. Lưu ý hcm_04/05/06 dùng chung một ô lưới "
           "Open-Meteo nên khác biệt giữa chúng không đến từ khí tượng.", "",
           "## G3-08a. Giờ ô nhiễm cao (PM2.5 > 35,4 µg/m³)", "",
           "![](figures/g3_08_high_pollution.png)", "",
           md_table(hiv, ["model", "horizon", "n", "MAEh_txt", "bias_txt", "recall_exceed", "precision_exceed", "F1_exceed"],
                    {"recall_exceed": ".2f", "precision_exceed": ".2f", "F1_exceed": ".2f"})
           .replace("MAEh_txt", "MAE_high").replace("bias_txt", "độ lệch ŷ − y").replace("| n |", "| số giờ > 35,4 |"), "",
           *hf, "",
           "✍️ Nhận xét: các mô hình có dự báo thấp có hệ thống ở giờ ô nhiễm cao không (độ lệch âm), nhất là ở t+24; mô hình "
           "nào cảnh báo vượt ngưỡng tốt nhất; số giờ > 35,4 trên test ít nên chênh lệch nhỏ có thể không có ý nghĩa.", "",
           "## G3-08b. Giai đoạn giãn cách", "",
           f"Giãn cách (`is_lockdown = 1`): **{info['lock_start']:%d/%m/%Y} → {info['lock_end']:%d/%m/%Y}**, nằm trọn trong "
           f"**train** ({100 * info['share_train_hours']:.1f}% số giờ đo thật của train). "
           + ("**Không có tập val/test/fold nào chứa giai đoạn này**, nên không thể đo sai số dự báo trong giãn cách; "
              "phần này chỉ mô tả dữ liệu." if not info["eval_covers_lockdown"] else "Có tập đánh giá chứa giãn cách."), "",
           "![](figures/g3_08_lockdown_timeline.png)", "",
           md_table(lk, ["phase", "count", "mean", "median"]), "",
           "Theo trạm: `g3_08_lockdown_descriptive.csv`.", "",
           f"✍️ Nhận xét: PM2.5 giảm bao nhiêu trong giãn cách; ảnh hưởng có thể có là mô hình học được một giai đoạn bất "
           f"thường ({100 * info['share_train_hours']:.0f}% số giờ train) – nêu ở mục Hạn chế (G3-18). Nếu cần định lượng: thí nghiệm bỏ giai đoạn giãn cách "
           "khỏi train (chạy trên Kaggle), không làm trong bản này.", ""]
    (OUT / "g3_07_08_error_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("Đã ghi", (OUT / "g3_07_08_error_analysis.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
