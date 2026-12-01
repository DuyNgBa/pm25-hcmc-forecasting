from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.pipeline import prepare
from src.features.tabular import KEY, build_all
from src.models.direct import DEFAULT_HORIZONS, DirectForecaster
from src.models.gbm import gbm_config, load_hparams, model_spec
from src.models.transfer import beijing_sets, pretrain_beijing
from src.utils import ROOT, load_config, seed_everything

OUT = ROOT / "reports" / "tv1"
FIG = OUT / "figures"
H_COLORS = {1: "#257de0", 6: "#f47230", 24: "#00b894"}
SRC_COLORS = {"TP.HCM → TP.HCM": "#257de0", "Bắc Kinh → TP.HCM": "#f47230", "Bắc Kinh → Bắc Kinh": "#f2a600"}
GROUPS = [
    ("PM2.5 hiện tại & lag", lambda c: c.startswith("pm25_lag")),
    ("PM2.5 thống kê trượt", lambda c: c.startswith("pm25_roll")),
    ("PM2.5 chênh lệch", lambda c: c.startswith("pm25_diff")),
    ("Thời gian của gốc t", lambda c: c in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_lockdown")),
    ("Thời gian của giờ dự báo t+h", lambda c: c.startswith("target_")),
    ("Nhiệt độ / độ ẩm / điểm sương", lambda c: c.startswith(("temp_s", "rh_s", "dew_s"))),
    ("Gió", lambda c: c.startswith("wind_")),
    ("Áp suất", lambda c: c.startswith("pressure_s")),
    ("Mưa", lambda c: c.startswith("precip")),
]
RUSH = [(7, 9), (17, 19)]


def group_of(c: str) -> str:
    for name, f in GROUPS:
        if f(c):
            return name
    return "Khác"


def _style(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)


def fit_lgbm(sets: dict, seed: int) -> DirectForecaster:
    hp, _ = load_hparams("lightgbm", "c")
    make_model, linear, fp = model_spec("lightgbm", hp, seed)
    seed_everything(seed)
    return DirectForecaster(make_model, DEFAULT_HORIZONS, linear=linear, fit_params=fp).fit(sets["train"], sets["val"])


def shap_for(fc: DirectForecaster, ts, h: int, max_rows: int, seed: int):
    X, y = ts.for_horizon(h)
    ok = np.flatnonzero(~np.isnan(y))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ok, size=min(max_rows, len(ok)), replace=False))
    Xh = fc._prepare_X(X.iloc[pick], h, fit=False)
    contrib = fc.models[h].predict(Xh, pred_contrib=True)
    sv = pd.DataFrame(contrib[:, :-1], columns=Xh.columns, index=pick)
    return sv, Xh.set_index(pd.Index(pick)), ts.meta.iloc[pick]


def importance(sv: pd.DataFrame) -> pd.Series:
    return sv.abs().mean().sort_values(ascending=False)


def group_share(sv: pd.DataFrame) -> pd.Series:
    g = sv.abs().mean().groupby(group_of).sum()
    return (g / g.sum()).reindex([n for n, _ in GROUPS]).fillna(0.0)


def fig_bar(imps: dict, top_k: int) -> None:
    fig, axes = plt.subplots(1, len(imps), figsize=(5.2 * len(imps), 0.32 * top_k + 1.4))
    for ax, (h, imp) in zip(np.atleast_1d(axes), imps.items()):
        s = imp.head(top_k)[::-1]
        ax.barh(range(len(s)), s.values, color=H_COLORS[h], height=0.7)
        ax.set_yticks(range(len(s)), s.index, fontsize=8)
        ax.set_title(f"t+{h}h", fontsize=10)
        ax.set_xlabel("TB |SHAP| (thang z của PM2.5)", fontsize=8)
        _style(ax)
    fig.suptitle(f"G2-22 — {top_k} đặc trưng quan trọng nhất, LightGBM (ablation c), test TP.HCM", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "shap_bar.png", dpi=150)
    plt.close(fig)


def fig_beeswarm(h: int, sv: pd.DataFrame, X: pd.DataFrame, k: int = 12, seed: int = 0) -> None:
    cols = importance(sv).head(k).index[::-1]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * k + 1.3))
    for i, c in enumerate(cols):
        v = X[c].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(v, [5, 95]) if np.isfinite(v).any() else (0, 1)
        col = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        x = sv[c].to_numpy()
        order = np.argsort(x)
        bins = np.round((x - x.min()) / (np.ptp(x) + 1e-12) * 60)
        jit = np.zeros_like(x)
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            jit[idx] = rng.uniform(-1, 1, len(idx)) * min(0.38, 0.02 * np.sqrt(len(idx)))
        sc = ax.scatter(x[order], i + jit[order], c=col[order], cmap="coolwarm", s=5, alpha=0.75, lw=0,
                        vmin=0, vmax=1)
    ax.axvline(0, color="#8a8a8a", lw=0.8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.set_xlabel("Giá trị SHAP (thang z của PM2.5; > 0 là đẩy dự báo lên)", fontsize=8)
    cb = fig.colorbar(sc, ax=ax, pad=0.01, aspect=30)
    cb.set_ticks([0, 1], labels=["thấp", "cao"])
    cb.set_label("Giá trị đặc trưng", fontsize=8)
    ax.set_title(f"G2-22 — Beeswarm SHAP, t+{h}h", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"shap_beeswarm_h{h}.png", dpi=150)
    plt.close(fig)


def _binned(x, y, bins):
    idx = np.digitize(x, bins)
    xs, ys = [], []
    for b in np.unique(idx):
        m = idx == b
        if m.sum() >= 20:
            xs.append(np.median(x[m]))
            ys.append(np.mean(y[m]))
    return np.array(xs), np.array(ys)


def dependence_data(P, sv: pd.DataFrame, meta: pd.DataFrame, h: int) -> dict:
    raw = P.df.set_index(KEY)
    idx = pd.MultiIndex.from_frame(meta.rename(columns={"time_origin": "time"})[KEY])
    r = raw.reindex(idx)
    wind = [c for c in sv.columns if c.startswith("wind_")]
    rain = [c for c in sv.columns if c.startswith("precip")]
    hour = ["target_hour_sin", "target_hour_cos"]
    return {
        "wind": (r["wind_speed"].to_numpy(dtype=float), sv[wind].sum(axis=1).to_numpy()),
        "rain": (r["precip_24h"].to_numpy(dtype=float), sv[rain].sum(axis=1).to_numpy()),
        "hour": (((meta["time_origin"] + pd.Timedelta(hours=h)).dt.hour).to_numpy(), sv[hour].sum(axis=1).to_numpy()),
    }


def fig_dependence(deps: dict) -> pd.DataFrame:
    hs = list(deps)
    fig, axes = plt.subplots(3, len(hs), figsize=(4.4 * len(hs), 9.6), sharey="row")
    rows = []
    for j, h in enumerate(hs):
        d = deps[h]
        ax = axes[0, j]
        x, y = d["wind"]
        m = np.isfinite(x)
        ax.scatter(x[m], y[m], s=4, alpha=0.25, color=H_COLORS[h], lw=0)
        bx, by = _binned(x[m], y[m], np.quantile(x[m], np.linspace(0, 1, 13)[1:-1]))
        ax.plot(bx, by, color="#1a1a1a", lw=2)
        ax.set_xlabel("Tốc độ gió tại t (đơn vị Open-Meteo)", fontsize=8)
        for xv, yv in zip(bx, by):
            rows.append(("gió", h, xv, yv))
        ax = axes[1, j]
        x, y = d["rain"]
        m = np.isfinite(x)
        ax.scatter(np.log1p(x[m]), y[m], s=4, alpha=0.25, color=H_COLORS[h], lw=0)
        edges = np.log1p(np.array([0.05, 0.5, 1, 2, 5, 10, 20, 40]))
        bx, by = _binned(np.log1p(x[m]), y[m], edges)
        ax.plot(bx, by, color="#1a1a1a", lw=2)
        ticks = [0, 1, 5, 20, 50]
        ax.set_xticks(np.log1p(ticks), [str(t) for t in ticks])
        ax.set_xlabel("Tổng mưa 24h trước t (mm, thang log)", fontsize=8)
        for xv, yv in zip(np.expm1(bx), by):
            rows.append(("mưa 24h", h, xv, yv))
        ax = axes[2, j]
        x, y = d["hour"]
        for a, b in RUSH:
            ax.axvspan(a - 0.5, b + 0.5, color="#f2a600", alpha=0.15, lw=0)
        mean = pd.Series(y).groupby(x).mean()
        q1, q3 = pd.Series(y).groupby(x).quantile(0.25), pd.Series(y).groupby(x).quantile(0.75)
        ax.fill_between(mean.index, q1, q3, color=H_COLORS[h], alpha=0.2, lw=0)
        ax.plot(mean.index, mean.values, color=H_COLORS[h], lw=2, marker="o", ms=3)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Giờ được dự báo (t+h)", fontsize=8)
        for xv, yv in mean.items():
            rows.append(("giờ", h, xv, yv))
        axes[0, j].set_title(f"t+{h}h", fontsize=10)
        for i in range(3):
            axes[i, j].axhline(0, color="#8a8a8a", lw=0.8)
            _style(axes[i, j], grid="y")
    axes[0, 0].set_ylabel("Tổng SHAP nhóm gió", fontsize=8)
    axes[1, 0].set_ylabel("Tổng SHAP nhóm mưa", fontsize=8)
    axes[2, 0].set_ylabel("SHAP giờ dự báo (sin+cos)", fontsize=8)
    fig.suptitle("G2-23 — Phụ thuộc SHAP: gió, mưa, giờ trong ngày (vùng vàng: giờ cao điểm 7–9h, 17–19h)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "shap_dependence.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows, columns=["bien", "horizon", "x", "shap_tb"])


def fig_compare(shares: pd.DataFrame) -> None:
    hs = sorted(shares["horizon"].unique())
    srcs = list(SRC_COLORS)
    groups = [n for n, _ in GROUPS]
    fig, axes = plt.subplots(1, len(hs), figsize=(5.0 * len(hs), 4.6), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        g = shares[shares["horizon"] == h]
        w = 0.8 / len(srcs)
        for i, s in enumerate(srcs):
            v = g[g["source"] == s].set_index("group").reindex(groups)["share"].fillna(0) * 100
            ax.barh(np.arange(len(groups)) + (i - (len(srcs) - 1) / 2) * w, v.values, height=w * 0.92,
                    color=SRC_COLORS[s], label=s)
        ax.set_yticks(range(len(groups)), groups, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("% tổng |SHAP|", fontsize=8)
        ax.set_title(f"t+{h}h", fontsize=10)
        _style(ax)
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8, title="mô hình → dữ liệu giải thích",
                                   title_fontsize=8)
    fig.suptitle("G2-24 — Tỉ trọng đóng góp theo nhóm đặc trưng: mô hình train trên TP.HCM so với Bắc Kinh",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "shap_bj_vs_hcm.png", dpi=150)
    plt.close(fig)


def md_table(df: pd.DataFrame, **kw) -> str:
    return df.to_markdown(**kw)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config()
    sc = gbm_config()["shap"]
    seed, top_k, max_rows = sc["seed"], sc["top_k"], a.max_rows or sc["max_rows"]
    FIG.mkdir(parents=True, exist_ok=True)

    P = prepare("hcm", cfg=cfg)
    hcm = build_all(P, sc["ablation"])
    fc_h = fit_lgbm(hcm, seed)
    print("Đã train LightGBM TP.HCM")
    bj = beijing_sets(cfg, sc["ablation"])
    hp, _ = load_hparams("lightgbm", "c")
    fc_b = pretrain_beijing("lightgbm", hp, seed, bj)
    print("Đã train LightGBM Bắc Kinh")

    imps, shares, deps, top_rows, spear = {}, [], {}, [], []
    for h in DEFAULT_HORIZONS:
        sv, X, meta = shap_for(fc_h, hcm["test"], h, max_rows, seed)
        imps[h] = importance(sv)
        fig_beeswarm(h, sv, X, seed=seed)
        deps[h] = dependence_data(P, sv, meta, h)
        for i, (c, v) in enumerate(imps[h].head(10).items(), 1):
            top_rows.append({"horizon": h, "hạng": i, "đặc trưng": c, "nhóm": group_of(c), "TB |SHAP|": v})
        sv_bh, _, _ = shap_for(fc_b, hcm["test"], h, max_rows, seed)
        sv_bb, _, _ = shap_for(fc_b, bj["val"], h, max_rows, seed)
        for name, s in [("TP.HCM → TP.HCM", sv), ("Bắc Kinh → TP.HCM", sv_bh), ("Bắc Kinh → Bắc Kinh", sv_bb)]:
            for g, v in group_share(s).items():
                shares.append({"horizon": h, "source": name, "group": g, "share": v})
        ih, ib = importance(sv), importance(sv_bh).reindex(importance(sv).index)
        rho = pd.Series(ih.values).rank().corr(pd.Series(ib.values).rank())
        top_h, top_b = set(ih.head(10).index), set(importance(sv_bh).head(10).index)
        spear.append({"horizon": h, "Spearman hạng (HCM vs BJ, trên test TP.HCM)": rho,
                      "số đặc trưng chung trong top 10": len(top_h & top_b)})
        print(f"t+{h}: xong SHAP ({len(sv)} dòng)")

    fig_bar(imps, top_k)
    dep_tab = fig_dependence(deps)
    shares = pd.DataFrame(shares)
    fig_compare(shares)

    imp_df = pd.concat([s.rename(f"t+{h}") for h, s in imps.items()], axis=1)
    imp_df.to_csv(OUT / "shap_importance.csv", float_format="%.5f")
    shares.to_csv(OUT / "shap_group_share.csv", index=False, float_format="%.4f")
    dep_tab.to_csv(OUT / "shap_dependence.csv", index=False, float_format="%.4f")

    gs = shares.pivot_table(index="group", columns=["horizon", "source"], values="share", sort=False) * 100
    gs.columns = [f"t+{h} · {s}" for h, s in gs.columns]
    lines = ["# SHAP — LightGBM (TV1)\n",
             f"Sinh bởi `python -m src.models.shap_tv1`. Mô hình: LightGBM, ablation c, bộ siêu tham số tốt nhất, "
             f"seed {seed}. SHAP = TreeSHAP của LightGBM (`pred_contrib`), tính trên tối đa {max_rows} giờ "
             "có nhãn đo thật của tập test TP.HCM. Đơn vị SHAP: thang z của PM2.5 (log1p rồi z-score theo trạm).\n",
             "## G2-22 — Top 10 đặc trưng theo tầm\n", md_table(pd.DataFrame(top_rows).round(4), index=False),
             "\n## G2-22 — Tỉ trọng theo nhóm đặc trưng (%)\n",
             md_table(gs[[c for c in gs.columns if "TP.HCM → TP.HCM" in c]].round(1)),
             "\n## G2-23 — Phụ thuộc (TB SHAP theo khoảng giá trị)\n",
             md_table(dep_tab.round(3), index=False),
             "\n## G2-24 — Bắc Kinh so với TP.HCM (%)\n", md_table(gs.round(1)),
             "\n", md_table(pd.DataFrame(spear).round(3), index=False), "\n"]
    (OUT / "shap_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("Đã ghi reports/tv1/shap_summary.md, shap_*.csv và reports/tv1/figures/shap_*.png")


if __name__ == "__main__":
    main()
