"""G2-27 — Dataset / DataLoader PyTorch cho LSTM/GRU, xây trên module cửa sổ CHUNG của nhóm (src/data/windows.py).

    from src.data.pipeline import prepare
    from src.data.windows import feature_columns
    from src.models.rnn_data import FastWindows, batches

    P = prepare("hcm")
    ws = P.windows("train", feature_columns("c"), L=48)       # WindowSet chung (chỉ lưu chỉ số)
    fw = FastWindows([ws])                                    # gom các chuỗi thành mảng liền -> lấy batch 1 phép
    for x, y, m, f in batches(fw, batch_size=256, shuffle=True, rng=np.random.default_rng(42)):
        ...   # x (B, L, F), y (B, H) PM2.5 dạng z, m (B, H) mục tiêu là giá trị ĐO THẬT (hoặc có giá trị), f tương lai/None

Vì sao không dùng thẳng WindowSet[i] + torch DataLoader: Bắc Kinh có ~300k cửa sổ; lấy từng mẫu bằng Python
rất chậm. FastWindows nối mọi chuỗi (city, station) thành MỘT mảng (T_tổng, F) và nhớ vị trí gốc t của
từng cửa sổ, nên một batch = một phép fancy-indexing numpy. Kết quả GIỐNG HỆT WindowSet[i] (có test).
Không tạo cửa sổ vắt qua 2 trạm vì chỉ số gốc t lấy nguyên từ WindowSet (đã lọc trong từng trạm).

Thông tin phụ theo từng cửa sổ (tối ưu GĐ2, 03/12/2026), lấy bằng batches(..., aux=True) -> (x, y, m, f, aux):
    aux["s"]            : chỉ số trạm trong `vocab` (embedding trạm)                      — cần vocab
    aux["mu"], aux["sg"]: tham số chuẩn hoá log1p của trạm (loss trên thang µg/m³)        — cần params
Không truyền vocab/params thì aux rỗng và mọi thứ chạy như cũ.
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import torch

from src.data.windows import WindowSet


class FastWindows:
    """Gộp một hoặc nhiều WindowSet (cùng L, H, cùng danh sách đặc trưng) để lấy batch nhanh.

    extra_const: danh sách hằng số, mỗi WindowSet một giá trị, được thêm như MỘT kênh đặc trưng cuối
                 (dùng cho S3: kênh is_hcm = 1 với TP.HCM, 0 với Bắc Kinh).
    """

    def __init__(self, wsets: Sequence[WindowSet], extra_const: Sequence[float] | None = None,
                 target: str = "all", vocab: dict | None = None, params: Sequence[dict] | None = None):
        """target: "all"  = mục tiêu là mọi giờ có PM2.5, gồm cả giờ NỘI SUY (cách cũ);
                   "real" = chỉ giờ ĐO THẬT (is_imputed == 0). Chính sách TV2 từ 03/12/2026 (configs/rnn.yaml ->
                   target_mask): loss train, early stopping và HPO dùng cùng loại nhãn với lúc đánh giá.
        Chỉ đổi MỤC TIÊU (y, mask). Đầu vào x giữ nguyên (giờ nội suy ở quá khứ <= t vẫn là đặc trưng).
        vocab : {(city, station_id): chỉ số} cho embedding trạm (xem station_vocab).
        params: mỗi WindowSet một dict tham số chuẩn hoá (Prepared.params) để đổi z -> µg/m³ trong loss."""
        if target not in ("all", "real"):
            raise ValueError(f"target phải là 'all' hoặc 'real', nhận {target!r}")
        self.target = target
        if not wsets:
            raise ValueError("cần ít nhất 1 WindowSet")
        L, H = wsets[0].L, wsets[0].H
        n_feat = len(wsets[0].feature_cols)
        for w in wsets:
            if (w.L, w.H, len(w.feature_cols)) != (L, H, n_feat):
                raise ValueError("Các WindowSet phải cùng L, H và số đặc trưng")
        self.L, self.H = L, H
        self.feature_cols = list(wsets[0].feature_cols) + (["is_hcm"] if extra_const is not None else [])
        has_fut = wsets[0].future_cols is not None
        if params is not None and len(params) != len(wsets):
            raise ValueError("params phải có đúng một dict cho mỗi WindowSet")
        Xs, Ys, Fs, gs, self.set_id = [], [], [], [], []
        S_idx, MU, SG = [], [], []
        off = 0
        for k, w in enumerate(wsets):
            starts, s_of, mu_of, sg_of = [], [], [], []
            for s in w.series:
                key = (s["city"], s["station_id"])
                if vocab is not None:
                    if key not in vocab:
                        raise KeyError(f"trạm {key} không có trong vocab")
                    s_of.append(vocab[key])
                if params is not None:
                    p = params[k]["pm25"][s["city"]][s["station_id"]]
                    mu_of.append(p["mu"])
                    sg_of.append(p["sigma"])
                X = s["X"]
                if extra_const is not None:
                    X = np.concatenate([X, np.full((len(X), 1), extra_const[k], np.float32)], axis=1)
                Xs.append(X.astype(np.float32))
                yz = s["y_z"].astype(np.float32)
                if target == "real":                 # giờ nội suy -> NaN -> mask = False (không vào loss)
                    yz = np.where(s["y_real"], yz, np.float32(np.nan)).astype(np.float32)
                Ys.append(yz)
                if has_fut:
                    Fs.append(s["F"].astype(np.float32))
                starts.append(off)
                off += len(X)
            starts = np.asarray(starts, np.int64)
            if len(w):
                gs.append(starts[w.origins[:, 0]] + w.origins[:, 1])
                self.set_id.append(np.full(len(w), k, np.int16))
                si = w.origins[:, 0]
                if vocab is not None:
                    S_idx.append(np.asarray(s_of, np.int64)[si])
                if params is not None:
                    MU.append(np.asarray(mu_of, np.float32)[si])
                    SG.append(np.asarray(sg_of, np.float32)[si])
        self.X = np.concatenate(Xs)
        self.Yz = np.concatenate(Ys)
        self.Fut = np.concatenate(Fs) if has_fut else None
        self.g = np.concatenate(gs) if gs else np.zeros(0, np.int64)
        self.set_id = np.concatenate(self.set_id) if self.set_id else np.zeros(0, np.int16)
        self.s_idx = (np.concatenate(S_idx) if S_idx else np.zeros(0, np.int64)) if vocab is not None else None
        self.mu = (np.concatenate(MU) if MU else np.zeros(0, np.float32)) if params is not None else None
        self.sg = (np.concatenate(SG) if SG else np.zeros(0, np.float32)) if params is not None else None
        self._xi = np.arange(-L + 1, 1)
        self._yi = np.arange(1, H + 1)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def fut_dim(self) -> int:
        return 0 if self.Fut is None else self.Fut.shape[1]

    def __len__(self) -> int:
        return len(self.g)

    def get(self, idx: np.ndarray):
        """Batch theo chỉ số cửa sổ: x (B,L,F), y (B,H) [NaN -> 0], m (B,H) bool, f (B,H,Ff) hoặc None."""
        g = self.g[idx]
        x = self.X[g[:, None] + self._xi]
        yi = g[:, None] + self._yi
        y = self.Yz[yi]
        m = ~np.isnan(y)
        y = np.nan_to_num(y, nan=0.0)
        f = self.Fut[yi] if self.Fut is not None else None
        return x, y, m, f

    def get_aux(self, idx: np.ndarray) -> dict:
        aux = {}
        if self.s_idx is not None:
            aux["s"] = self.s_idx[idx]
        if self.mu is not None:
            aux["mu"], aux["sg"] = self.mu[idx], self.sg[idx]
        return aux


def station_vocab(cfg: dict) -> dict:
    """{(city, station_id): chỉ số} cố định cho mọi lần chạy: 6 trạm TP.HCM rồi 12 trạm Bắc Kinh (configs/data.yaml).
    Pretrain Bắc Kinh và fine-tune TP.HCM dùng chung bảng nên kích thước embedding không đổi."""
    st = cfg["stations"]
    hcm = sorted(st["hcm"]) if isinstance(st["hcm"], dict) and "ids" not in st["hcm"] else sorted(st["hcm"]["ids"])
    bj = st["beijing"]["ids"] if isinstance(st["beijing"], dict) and "ids" in st["beijing"] else sorted(st["beijing"])
    keys = [("hcm", s) for s in hcm] + [("beijing", s) for s in bj]
    return {k: i for i, k in enumerate(keys)}


def balanced_weights(fw: FastWindows, shares: Sequence[float]) -> np.ndarray:
    """Trọng số lấy mẫu để mỗi WindowSet k chiếm tỉ lệ shares[k] trong một epoch (S3: cân bằng 2 thành phố)."""
    w = np.zeros(len(fw))
    for k, sh in enumerate(shares):
        sel = fw.set_id == k
        if sel.any():
            w[sel] = sh / sel.sum()
    return w / w.sum()


def batches(fw: FastWindows, batch_size: int, shuffle: bool = False, rng: np.random.Generator | None = None,
            weights: np.ndarray | None = None, num_samples: int | None = None,
            device: str | torch.device = "cpu", aux: bool = False) -> Iterator[tuple]:
    """Sinh batch tensor. weights + num_samples: lấy mẫu CÓ hoàn lại theo trọng số (cân bằng S3).
    aux=True: thêm phần tử thứ 5 là dict tensor (s, mu, sg) theo FastWindows.get_aux."""
    n = len(fw)
    if weights is not None:
        rng = rng or np.random.default_rng()
        order = rng.choice(n, size=num_samples or n, replace=True, p=weights)
    elif shuffle:
        rng = rng or np.random.default_rng()
        order = rng.permutation(n)
    else:
        order = np.arange(n)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        x, y, m, f = fw.get(idx)
        out = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(m).to(device),
               None if f is None else torch.from_numpy(f).to(device))
        if aux:
            out = out + ({k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in fw.get_aux(idx).items()},)
        yield out
