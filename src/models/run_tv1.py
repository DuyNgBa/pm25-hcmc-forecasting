from __future__ import annotations

import argparse
import time

from src.models import gbm, report_tv1, transfer
from src.utils import ROOT

STAGES = ("rq1", "rq2", "rq3", "report")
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
        else:
            report_tv1.main()
        print(f"--- {st} xong sau {(time.time() - t) / 60:.1f} phút")
    print(f"\nTổng thời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
