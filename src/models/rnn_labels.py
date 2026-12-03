"""Tên mô hình và vị trí nhật ký lần chạy của TV2 (sửa theo góp ý review PR #11, 03/12/2026).

- Seq2Seq có HAI biến thể (cell LSTM, cell GRU) -> cột `model` = "Seq2Seq-LSTM" / "Seq2Seq-GRU" trong results/rnn.csv,
  nhật ký lần chạy và file dự đoán. Trước đây cả hai ghi "Seq2Seq", nên script tổng hợp chung (src/aggregate_results.py,
  src/analysis/error_analysis.py) gộp chúng thành 6 seed của một mô hình.
  run_id GIỮ NGUYÊN (vẫn tính từ tên cũ "Seq2Seq", tiền tố "Seq2Seq_"), để kết quả, checkpoint và dự đoán đã có không
  đổi tên và rnn_check vẫn đối chiếu được.
- Nhật ký lần chạy: results/runs/rnn_runs.csv. Không để cạnh results/<phương-pháp>.csv, vì các script chung đọc mọi
  results/*.csv như bảng kết quả.

    python -m src.models.rnn_labels        # chuyển bảng hiện có sang quy ước mới; chạy lại nhiều lần vẫn an toàn
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.utils import ROOT

RES = ROOT / "results"
RUNS_LOG = RES / "runs" / "rnn_runs.csv"


def model_label(arch: str, cell: str) -> str:
    """Tên mô hình ghi vào kết quả: LSTM, GRU, Seq2Seq-LSTM, Seq2Seq-GRU."""
    return cell.upper() if arch == "direct" else f"Seq2Seq-{cell.upper()}"


def id_model(arch: str, cell: str) -> str:
    """Tên dùng để TÍNH run_id (giữ như cũ để run_id của kết quả đã chạy không đổi)."""
    return cell.upper() if arch == "direct" else "Seq2Seq"


def runs_log_of(res_dir: Path) -> Path:
    """Nhật ký lần chạy trong một thư mục results/ (nguồn mới: runs/rnn_runs.csv; nguồn cũ: rnn_runs.csv)."""
    new, old = res_dir / "runs" / "rnn_runs.csv", res_dir / "rnn_runs.csv"
    return new if new.exists() or not old.exists() else old


def _write_csv(df: pd.DataFrame, p: Path) -> None:
    df.to_csv(p, index=False, float_format="%.4f")


def migrate(res_dir: Path = RES, verbose: bool = True) -> dict:
    """Chuyển results/ sang quy ước mới: nhật ký vào runs/, tên Seq2Seq theo cell (bảng + file dự đoán)."""
    say = print if verbose else (lambda *a, **k: None)
    new, old = res_dir / "runs" / "rnn_runs.csv", res_dir / "rnn_runs.csv"
    out = {"moved": False, "runs": 0, "rows": 0, "preds": 0}
    if old.exists():
        if new.exists():
            raise SystemExit(f"Có cả {old} và {new}. Giữ một file (bản mới nhất) rồi chạy lại.")
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), new)
        out["moved"] = True
        say(f"Đã chuyển {old.name} -> {new.relative_to(res_dir.parent)}")
    if not new.exists():
        return out
    runs = pd.read_csv(new)
    if not {"arch", "cell", "model"} <= set(runs.columns):
        return out
    want = [model_label(a, c) for a, c in zip(runs["arch"], runs["cell"])]
    fix = runs["model"] != pd.Series(want, index=runs.index)
    if fix.any():
        runs.loc[fix, "model"] = [w for w, f in zip(want, fix) if f]
        _write_csv(runs, new)
        out["runs"] = int(fix.sum())
    label = {r: model_label(a, c) for r, a, c in zip(runs["run_id"], runs["arch"], runs["cell"]) if a != "direct"}
    tab = res_dir / "rnn.csv"
    if label and tab.exists():
        t = pd.read_csv(tab)
        m = t["run_id"].map(label)
        bad = m.notna() & (t["model"] != m)
        if bad.any():
            t.loc[bad, "model"] = m[bad]
            _write_csv(t, tab)
            out["rows"] = int(bad.sum())
    for rid, lab in label.items():
        for p in sorted((res_dir / "preds").glob(f"{rid}__*.parquet")):
            d = pd.read_parquet(p)
            if "model" in d and (d["model"] != lab).any():
                d.assign(model=lab).to_parquet(p, index=False)
                out["preds"] += 1
    if out["runs"] or out["rows"] or out["preds"]:
        say(f"Đổi tên Seq2Seq theo cell: {out['runs']} lần chạy, {out['rows']} dòng rnn.csv, {out['preds']} file dự đoán")
    return out


def main():
    r = migrate()
    if not any(r.values()):
        print("Không có gì cần đổi (đã theo quy ước mới).")


if __name__ == "__main__":
    main()
