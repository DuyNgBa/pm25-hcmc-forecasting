"""Thử sơ bộ trước khi chạy lại GĐ2 (phương án tối ưu chốt 03/12/2026, bước 3): chọn hàm loss × embedding trạm trên VAL.

4 tổ hợp: loss ∈ {mse_log (cũ), huber_ug} × station_emb ∈ {0, 4}, mỗi tổ hợp 3 seed, S0, ablation (c), siêu tham số
best.<cell> hiện tại. Chỉ dùng tập VAL (train trên train, early stopping trên val, chấm MAE trên val); KHÔNG chạm test.
Kết quả ghi riêng vào results/pilot/rnn_pilot.csv, không ghi vào results/rnn.csv / rnn_runs.csv.
Chỉ chạy trên GPU (Kaggle). Không có GPU thì dừng.

    # Kaggle, 2 GPU (mỗi GPU một nửa danh sách):
    CUDA_VISIBLE_DEVICES=0 python -m src.models.rnn_pilot --cells lstm --shard 0/2 --device cuda
    CUDA_VISIBLE_DEVICES=1 python -m src.models.rnn_pilot --cells lstm --shard 1/2 --device cuda
    # gộp + chọn (máy nào cũng chạy được, không train):
    python -m src.models.rnn_pilot --summary            # in bảng, ghi reports/rnn/pilot_summary.md
    python -m src.models.rnn_pilot --summary --apply    # ghi lựa chọn vào configs/rnn.yaml -> hpo.fixed.<cell>

Quy tắc chọn (cho từng cell): điểm = TB 3 seed của (val MAE t+6 + val MAE t+24) / 2. Lấy tổ hợp ĐƠN GIẢN NHẤT có
điểm không kém tổ hợp tốt nhất quá TOL = 0,10 µg/m³ (thứ tự đơn giản: mse_log/0 < huber_ug/0 < mse_log/4 < huber_ug/4).
Nghĩa là cách mới chỉ được chọn khi tốt hơn cách cũ rõ ràng (> 0,10, cỡ độ lệch chuẩn giữa các seed).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.scaling import inverse_pm25
from src.models.rnn_experiments import Runner, Spec, file_lock, hp_for, load_rnn_config
from src.models.train_rnn import fit, predict_z
from src.utils import ROOT

COMBOS = [("mse_log", 0), ("huber_ug", 0), ("mse_log", 4), ("huber_ug", 4)]   # đơn giản -> phức tạp
TOL = 0.10
HORIZONS = (1, 6, 24)
OUT = ROOT / "results" / "pilot"
CSV = OUT / "rnn_pilot.csv"
REPORT = ROOT / "reports" / "rnn" / "pilot_summary.md"


def pilot_specs(rcfg: dict, cells) -> list[Spec]:
    out = []
    for cell in cells:
        base = hp_for(rcfg, cell)
        for loss, emb in COMBOS:
            for s in rcfg["seeds"]:
                out.append(Spec(cell=cell, hp={**base, "loss": loss, "station_emb": emb}, seed=s))
    return out


def run_one(r: Runner, spec: Spec) -> dict:
    P, ws_tr = r.windows(spec, "hcm", "train")
    _, ws_va = r.windows(spec, "hcm", "val")
    fw_tr, fw_va = r.fw([ws_tr], params=[P.params]), r.fw([ws_va], params=[P.params])
    model = r.new_model(spec, fw_tr.n_features)
    info = fit(model, fw_tr, fw_va, r.train_config(spec), r.device, None, seed=spec.seed)
    y_pred = inverse_pm25(predict_z(model, fw_va, r.device), ws_va.meta()["station_id"].to_numpy(), P.params, "hcm")
    y_true = ws_va.y_true_ug()
    row = {"cell": spec.cell, "loss": spec.hp["loss"], "station_emb": int(spec.hp["station_emb"]), "seed": spec.seed}
    for h in HORIZONS:
        ok = ~np.isnan(y_true[:, h - 1])
        row[f"val_MAE_h{h}"] = float(np.abs(y_pred[ok, h - 1] - y_true[ok, h - 1]).mean())
    ok = ~np.isnan(y_true)
    row["val_MAE_avg24"] = float(np.abs(y_pred - y_true)[ok].mean())
    row.update({"best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"], "train_sec": info["train_sec"],
                "hp": json.dumps(spec.hp, sort_keys=True), "data_version": r.cfg["data_version"],
                "data_fp": r.prov["data_fp"], "train_fp": r.train_fp, "code_rev": r.code_rev, "device": r.device.type,
                "gpu": torch.cuda.get_device_name(0) if r.device.type == "cuda" else "",
                "finished_at": dt.datetime.now().isoformat(timespec="seconds")})
    return row


def _key(row) -> tuple:
    return (row["cell"], row["loss"], int(row["station_emb"]), int(row["seed"]), row["data_fp"])


def summarize(df: pd.DataFrame, n_seeds: int) -> pd.DataFrame:
    g = df.groupby(["cell", "loss", "station_emb"])
    t = g[[f"val_MAE_h{h}" for h in HORIZONS] + ["val_MAE_avg24"]].agg(["mean", "std"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t["n_seeds"] = g.size()
    t["best_epoch_mean"] = g["best_epoch"].mean()
    t["score"] = (t["val_MAE_h6_mean"] + t["val_MAE_h24_mean"]) / 2
    t["complete"] = t["n_seeds"] >= n_seeds
    return t.reset_index()


def choose(summary: pd.DataFrame, tol: float = TOL) -> dict:
    """{cell: {"loss", "station_emb", "score", "baseline_score", "reason"}} theo quy tắc ở đầu file."""
    out = {}
    order = {c: i for i, c in enumerate(COMBOS)}
    for cell, s in summary.groupby("cell"):
        s = s.assign(rank=[order[(l, int(e))] for l, e in zip(s["loss"], s["station_emb"])]).sort_values("rank")
        if not s["complete"].all() or len(s) < len(COMBOS):
            out[cell] = {"error": "chưa đủ 4 tổ hợp × đủ seed"}
            continue
        best = s["score"].min()
        pick = s[s["score"] <= best + tol].iloc[0]
        base = s[s["rank"] == 0].iloc[0]
        out[cell] = {"loss": str(pick["loss"]), "station_emb": int(pick["station_emb"]),
                     "score": round(float(pick["score"]), 4), "baseline_score": round(float(base["score"]), 4),
                     "best_score": round(float(best), 4),
                     "reason": ("giữ cách cũ: không tổ hợp nào tốt hơn quá %.2f" % tol) if pick["rank"] == 0
                     else "tốt hơn cách cũ %.3f µg/m³" % (base["score"] - pick["score"])}
    return out


def apply_choice(choice: dict, path=ROOT / "configs" / "rnn.yaml") -> None:
    """Ghi hpo.fixed.<cell> (khối `  fixed:` là khối CUỐI của file) và giữ nguyên chú thích phần còn lại."""
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    cfg = yaml.safe_load(text)
    fixed = dict((cfg.get("hpo") or {}).get("fixed") or {})
    for cell, c in choice.items():
        if "error" not in c:
            fixed[cell] = {"loss": c["loss"], "station_emb": c["station_emb"]}
    i = text.index("\n  fixed:")
    rest = text[i + 1:].split("\n")                                # rest[0] = "  fixed:   # chú thích"
    # phần sau dòng "fixed:" phải chỉ gồm nội dung của fixed (thụt lề >= 4) hoặc dòng rỗng
    if any(ln.strip() and not ln.startswith("    ") for ln in rest[1:]):
        raise RuntimeError("configs/rnn.yaml: khối hpo.fixed phải là khối cuối file")
    block = "\n".join("    " + ln for ln in yaml.safe_dump(fixed, sort_keys=False).rstrip().splitlines())
    new = text[:i] + "\n" + rest[0] + "\n" + block + "\n"
    assert yaml.safe_load(new)["hpo"]["fixed"] == fixed
    path.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))


def write_report(summary: pd.DataFrame, choice: dict) -> str:
    lines = ["# Thử sơ bộ trước khi chạy lại GĐ2: loss × embedding trạm (VAL, không dùng test)", "",
             f"Tạo lúc {dt.datetime.now():%d/%m/%Y %H:%M} bằng `python -m src.models.rnn_pilot --summary`. "
             f"S0, ablation (c), siêu tham số best.<cell> hiện tại, 3 seed. Điểm = (val MAE t+6 + t+24) / 2. "
             f"Chọn tổ hợp đơn giản nhất trong khoảng {TOL:.2f} µg/m³ so với tổ hợp tốt nhất.", "",
             "| cell | loss | emb | val MAE t+1 | t+6 | t+24 | TB 1..24 | điểm | seed | best epoch |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.sort_values(["cell", "score"]).iterrows():
        f = lambda c: f"{r[c + '_mean']:.3f} ± {0 if np.isnan(r[c + '_std']) else r[c + '_std']:.3f}"
        lines.append(f"| {r['cell']} | {r['loss']} | {int(r['station_emb'])} | {f('val_MAE_h1')} | {f('val_MAE_h6')} | "
                     f"{f('val_MAE_h24')} | {f('val_MAE_avg24')} | {r['score']:.3f} | {int(r['n_seeds'])} | "
                     f"{r['best_epoch_mean']:.0f} |")
    lines += ["", "## Lựa chọn", ""]
    for cell, c in choice.items():
        lines.append(f"- **{cell}**: " + (c["error"] if "error" in c else
                     f"loss = `{c['loss']}`, station_emb = {c['station_emb']} (điểm {c['score']}, cách cũ "
                     f"{c['baseline_score']}; {c['reason']})"))
    md = "\n".join(lines) + "\n"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(md, encoding="utf-8")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["lstm", "gru"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shard", default="0/1", metavar="K/N")
    ap.add_argument("--summary", action="store_true", help="không train: gộp results/pilot/rnn_pilot.csv và chọn")
    ap.add_argument("--apply", action="store_true", help="(cùng --summary) ghi lựa chọn vào configs/rnn.yaml")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    rcfg = load_rnn_config()
    if a.summary:
        if not CSV.exists():
            raise SystemExit(f"Chưa có {CSV}")
        df = pd.read_csv(CSV)
        df = df[df["cell"].isin(a.cells)]
        fps = df["data_fp"].unique()
        if len(fps) != 1:
            raise SystemExit(f"rnn_pilot.csv có nhiều data_fp {list(fps)}: chỉ giữ dòng của dữ liệu hiện tại")
        s = summarize(df, len(rcfg["seeds"]))
        ch = choose(s)
        print(write_report(s, ch))
        if a.apply:
            apply_choice(ch)
            print("Đã ghi hpo.fixed vào configs/rnn.yaml:", {c: v for c, v in ch.items() if "error" not in v})
        return
    k, n = (int(x) for x in a.shard.split("/"))
    specs = [sp for i, sp in enumerate(pilot_specs(rcfg, a.cells)) if i % n == k]
    if a.list:
        for sp in specs:
            print(sp.cell, sp.hp["loss"], sp.hp["station_emb"], sp.seed)
        print(f"phần {k}/{n}: {len(specs)} lần chạy")
        return
    r = Runner(a.device, verbose=False)
    if r.device.type != "cuda":
        raise SystemExit("rnn_pilot chỉ chạy trên GPU (Kaggle). Không train trên CPU.")
    print(f"Pilot: {r.device} {torch.cuda.get_device_name(0)}; data_fp={r.prov['data_fp']}; phần {k}/{n}; "
          f"{len(specs)} lần chạy")
    OUT.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        probe = {"cell": sp.cell, "loss": sp.hp["loss"], "station_emb": sp.hp["station_emb"], "seed": sp.seed,
                 "data_fp": r.prov["data_fp"]}
        with file_lock(CSV):
            old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
        if len(old) and _key(probe) in {_key(x) for _, x in old.iterrows()}:
            print("[bỏ qua] đã có", probe)
            continue
        row = run_one(r, sp)
        with file_lock(CSV):
            old = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(CSV, index=False, float_format="%.4f")
        print(f"[{sp.cell} {sp.hp['loss']:8s} emb={sp.hp['station_emb']} seed={sp.seed}] val MAE h1/h6/h24 = "
              f"{row['val_MAE_h1']:.3f} / {row['val_MAE_h6']:.3f} / {row['val_MAE_h24']:.3f}  "
              f"(best epoch {row['best_epoch']}, {row['train_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
