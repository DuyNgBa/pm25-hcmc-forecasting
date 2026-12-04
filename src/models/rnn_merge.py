"""Gộp kết quả LSTM / GRU chạy trên NHIỀU phiên / tài khoản Kaggle vào repo local (không train, chạy trên CPU được).

    python -m src.models.rnn_merge rnn_results_lstm.zip rnn_results_gru.zip
    python -m src.models.rnn_merge D:/tai_ve/lstm D:/tai_ve/gru          # hoặc thư mục đã giải nén
    python -m src.models.rnn_merge a.zip b.zip --dry-run                 # chỉ in sẽ làm gì

Mỗi nguồn (zip hoặc thư mục) là output của notebooks/tridao/rnn_colab_kaggle.ipynb, gồm results/rnn.csv,
results/runs/rnn_runs.csv (nguồn cũ: results/rnn_runs.csv), results/preds/, results/hpo/, configs/rnn.yaml, logs/.
Việc làm:
  1. Cất results/rnn.csv và nhật ký lần chạy đang có ở local vào results/archive/before_merge_<thời điểm>/.
  2. Ghép bảng của mọi nguồn (trùng run_id + eval_set thì giữ bản của nguồn sau), chép dự đoán, lịch sử HPO, log.
  3. Ghi best.<cell> vào configs/rnn.yaml từ nguồn đã tối ưu cell đó (phải có data_fp). Chỉ lấy best.<cell> từ nguồn
     có lần chạy của CHÍNH cell đó (configs/rnn.yaml của tài khoản B vẫn chứa best.lstm cũ của repo -> bỏ qua).
     Hai nguồn cùng chạy một cell mà best khác nhau thì dừng.
  4. Kiểm tra mọi lần chạy cùng một data_fp (khớp data/DATA_LOCK.json nếu có).
  5. Ghi nhật ký vào results/runs/rnn_runs.csv và đổi tên Seq2Seq theo cell (src/models/rnn_labels.py), kể cả với
     nguồn cũ ghi "Seq2Seq".
Sau đó chạy:  python -m src.models.rnn_check  và  python -m src.models.rnn_report
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from src.models.provenance import load_lock
from src.models.rnn_labels import migrate, runs_log_of
from src.utils import ROOT

RES = ROOT / "results"
KEEP = ("results/", "configs/rnn.yaml", "logs/")


def open_source(src: str, tmp: Path) -> Path:
    """Trả về thư mục gốc (có results/) của một nguồn zip/thư mục."""
    p = Path(src)
    if p.is_file() and p.suffix == ".zip":
        out = tmp / p.stem
        with zipfile.ZipFile(p) as z:
            z.extractall(out, members=[n for n in z.namelist() if n.startswith(KEEP)])
        p = out
    if not p.is_dir():
        raise SystemExit(f"Không đọc được nguồn {src}")
    hits = [q.parents[2] for q in p.rglob("results/runs/rnn_runs.csv")]       # nguồn mới
    hits += [q.parents[1] for q in p.rglob("results/rnn_runs.csv")]           # nguồn cũ
    if not hits:
        raise SystemExit(f"{src}: không có results/runs/rnn_runs.csv (hay results/rnn_runs.csv)")
    return hits[0]


def best_of(root: Path) -> dict:
    f = root / "configs" / "rnn.yaml"
    if not f.exists():
        return {}
    best = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("best") or {}
    return {c: b for c, b in best.items() if b and b.get("data_fp")}      # bỏ best cũ không có data_fp


def write_best(best: dict, path: Path | None = None) -> None:
    path = path or ROOT / "configs" / "rnn.yaml"
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    block = yaml.safe_dump({"best": best}, allow_unicode=True, sort_keys=False).rstrip()
    start = text.index("\nbest:") + 1
    end = text.index("\nseeds:")
    new = text[:start] + block + "\n" + text[end:]
    path.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))


def best_for_cells(root: Path, cells) -> dict:
    """best.<cell> của nguồn, CHỈ với các cell mà nguồn này có lần chạy."""
    return {c: b for c, b in best_of(root).items() if c in set(cells)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="rnn_results*.zip hoặc thư mục đã giải nén")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        roots = [open_source(s, Path(td)) for s in a.sources]
        tabs, runs, best = [], [], {}
        for s, r in zip(a.sources, roots):
            rr = pd.read_csv(runs_log_of(r / "results"))
            rt = pd.read_csv(r / "results" / "rnn.csv") if (r / "results" / "rnn.csv").exists() else pd.DataFrame()
            cells = sorted(rr["cell"].unique()) if "cell" in rr else []
            print(f"[{s}] {len(rr)} lần chạy (cell {cells}), data_fp {sorted(rr.get('data_fp', pd.Series()).astype(str).unique())}")
            runs.append(rr)
            tabs.append(rt)
            skipped = sorted(set(best_of(r)) - set(cells))
            if skipped:
                print(f"   bỏ qua best.{skipped} trong nguồn này (không có lần chạy của cell đó)")
            for c, b in best_for_cells(r, cells).items():
                if c in best and {k: v for k, v in best[c].items() if k != "device"} != \
                        {k: v for k, v in b.items() if k != "device"}:
                    raise SystemExit(f"Hai nguồn có best.{c} khác nhau: {best[c]} / {b}. Chỉ giữ một nguồn đã tối ưu {c}.")
                best[c] = b
                print(f"   best.{c}: val_MAE={b.get('val_MAE')} n_trials={b.get('n_trials')} data_fp={b.get('data_fp')}")

        runs = pd.concat(runs, ignore_index=True).drop_duplicates(["run_id", "eval_set"], keep="last")
        tab = pd.concat(tabs, ignore_index=True)
        if len(tab):
            tab = tab.drop_duplicates(["run_id", "eval_set", "horizon", "station"], keep="last")
        fps = sorted(runs["data_fp"].astype(str).unique())
        if len(fps) != 1:
            raise SystemExit(f"Các nguồn chạy trên NHIỀU bộ dữ liệu khác nhau: {fps}. Không gộp.")
        lock = load_lock()
        if lock and lock.get("data_fp") != fps[0]:
            raise SystemExit(f"data_fp của kết quả ({fps[0]}) khác bản khoá data/DATA_LOCK.json ({lock.get('data_fp')}).")
        bad = [c for c, b in best.items() if b.get("data_fp") != fps[0]]
        if bad:
            raise SystemExit(f"best.{bad} được tối ưu trên dữ liệu khác data_fp {fps[0]}.")
        missing = sorted(set(runs["cell"]) - set(best))
        if missing:
            print(f"[CẢNH BÁO] thiếu best cho cell {missing} (rnn_check vẫn chạy nhưng bảng siêu tham số sẽ trống)")
        print(f"Gộp: {len(runs)} lần chạy, {len(tab)} dòng rnn.csv, data_fp={fps[0]}, best cho {sorted(best)}")
        if a.dry_run:
            return

        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        arch = RES / "archive" / f"before_merge_{stamp}"
        for f in (RES / "rnn.csv", RES / "rnn_runs.csv", RES / "runs" / "rnn_runs.csv"):
            if f.exists():
                arch.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), arch / f.name)
        if arch.exists():
            print(f"Đã cất bảng cũ vào {arch.relative_to(ROOT)}")
        for r, s in zip(roots, a.sources):
            for sub in ("preds", "hpo"):
                if (r / "results" / sub).exists():
                    shutil.copytree(r / "results" / sub, RES / sub, dirs_exist_ok=True)
            if (r / "logs").exists():
                shutil.copytree(r / "logs", ROOT / "logs" / Path(s).stem, dirs_exist_ok=True)
        (RES / "runs").mkdir(parents=True, exist_ok=True)
        runs.to_csv(RES / "runs" / "rnn_runs.csv", index=False, float_format="%.4f")
        tab.to_csv(RES / "rnn.csv", index=False, float_format="%.4f")   # cùng format với src/eval/results.py
        if best:
            write_best(best)
        migrate(RES)                                     # nguồn cũ ghi "Seq2Seq" -> Seq2Seq-LSTM / Seq2Seq-GRU
        print("Xong. Tiếp theo:  python -m src.models.rnn_check  rồi  python -m src.models.rnn_report")


if __name__ == "__main__":
    main()
