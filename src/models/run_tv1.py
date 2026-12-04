from __future__ import annotations

import argparse
import time

import pandas as pd

from src.models import gbm, report_tv1, transfer
from src.utils import ROOT

STAGES = ("rq1", "rq2", "rq3", "oracle", "shap", "preds", "report")
PRED_COLS = ["city", "station_id", "time_origin", "horizon", "y_true", "y_pred", "model", "config"]
METHOD_FILES = ("ridge", "rf", "lightgbm", "xgboost")
PRED_PREFIXES = ("ridge_", "rf_", "lightgbm_", "xgboost_", "Ridge_", "RandomForest_", "LightGBM", "XGBoost")


def fresh() -> None:
    removed = []
    for m in METHOD_FILES:
        removed += [ROOT / "results" / f"{m}.csv"]
    removed += list((ROOT / "results").glob("hpo_lightgbm_*.csv")) + list((ROOT / "results").glob("hpo_xgboost_*.csv"))
    removed += list((ROOT / "configs").glob("gbm_best_*.yaml"))
    removed += [p for p in (ROOT / "results" / "preds").glob("*.parquet") if p.name.startswith(PRED_PREFIXES)]
    n = 0
    for p in removed:
        if p.exists():
            p.unlink()
            n += 1
    print(f"--fresh: đã xoá {n} file kết quả cũ của TV1")


def rq1(seeds, do_hpo: bool) -> None:
    if do_hpo:
        for m in gbm.TUNABLE:
            gbm.hpo(m, "c")
    elif not all(gbm.best_path(m, "c").exists() for m in gbm.TUNABLE):
        raise SystemExit("Chưa có configs/gbm_best_*_c.yaml -> bỏ --skip-hpo")
    gbm.train("ridge", "c", folds=True)
    for m in ("rf", "lightgbm", "xgboost"):
        gbm.train(m, "c", folds=True, seeds=seeds)
    for m in gbm.TUNABLE:
        gbm.train(m, "c", folds=True, use_best=False)


def rq2(seeds) -> None:
    rc = gbm.gbm_config()["rq2"]
    for m in rc["models"]:
        for a in rc["ablations"]:
            if a == "c":
                continue
            gbm.train(m, a, folds=True, seeds=None if m == "ridge" else seeds)


def oracle(seeds) -> None:
    for m in gbm.gbm_config()["oracle"]["models"]:
        gbm.train(m, "c_oracle", folds=True, seeds=None if m == "ridge" else seeds)


def preds_manifest() -> pd.DataFrame:
    parts = [pd.read_csv(ROOT / "results" / f"{m}.csv") for m in METHOD_FILES
             if (ROOT / "results" / f"{m}.csv").exists()]
    df = pd.concat(parts, ignore_index=True)
    runs = (df[(df["station"] == "ALL") & (df["eval_set"] == "test")]
            .drop_duplicates("run_id")[["run_id", "model", "strategy", "ablation", "train_frac", "seed"]])
    ref_path = next((ROOT / "results" / "preds").glob("persistence_*__test.parquet"), None)
    ref = None
    if ref_path is not None:
        r = pd.read_parquet(ref_path)
        ref = set(zip(r["station_id"], r["time_origin"], r["horizon"]))
    rows = []
    for rec in runs.itertuples(index=False):
        rel = f"results/preds/{rec.run_id}__test.parquet"
        p = ROOT / rel
        info = {"file": rel, "exists": p.exists(), "rows": 0, "format_ok": False, "same_origins_as_baseline": None}
        if p.exists():
            d = pd.read_parquet(p)
            info["rows"] = len(d)
            info["format_ok"] = (list(d.columns) == PRED_COLS and set(d["horizon"]) == {1, 6, 24}
                                 and (d["config"] == rec.run_id).all() and (d["model"] == rec.model).all())
            if ref is not None:
                info["same_origins_as_baseline"] = set(zip(d["station_id"], d["time_origin"], d["horizon"])) == ref
        rows.append({**rec._asdict(), **info})
    man = pd.DataFrame(rows).sort_values(["model", "strategy", "ablation", "train_frac", "seed"])
    out = ROOT / "results" / "preds"
    man.to_csv(out / "tv1_manifest.csv", index=False)
    (out / "tv1_test_files.txt").write_text("\n".join(man.loc[man["exists"], "file"]) + "\n", encoding="utf-8")
    bad = man[~man["exists"] | ~man["format_ok"] | (man["same_origins_as_baseline"] == False)]
    size = sum((ROOT / f).stat().st_size for f in man.loc[man["exists"], "file"]) / 1e6
    print(f"{len(man)} cấu hình, {int(man['exists'].sum())} file dự đoán test ({size:.1f} MB), lỗi: {len(bad)}")
    if len(bad):
        print(bad[["file", "exists", "format_ok", "same_origins_as_baseline"]].to_string(index=False))
    print("Danh sách file -> results/preds/tv1_test_files.txt, bảng -> results/preds/tv1_manifest.csv")
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip-hpo", action="store_true")
    a = ap.parse_args()
    seeds = a.seeds or gbm.gbm_config()["seeds"]
    t0 = time.time()
    if a.fresh:
        fresh()
    for st in a.stages:
        t = time.time()
        print(f"\n{'=' * 20} {st.upper()} {'=' * 20}")
        if st == "rq1":
            rq1(seeds, not a.skip_hpo)
        elif st == "rq2":
            rq2(seeds)
        elif st == "rq3":
            transfer.run_rq3(seeds=seeds)
        elif st == "oracle":
            oracle(seeds)
        elif st == "shap":
            from src.models import shap_tv1

            shap_tv1.main([])
        elif st == "preds":
            preds_manifest()
        else:
            report_tv1.main()
        print(f"--- {st} xong sau {(time.time() - t) / 60:.1f} phút")
    print(f"\nTổng thời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
