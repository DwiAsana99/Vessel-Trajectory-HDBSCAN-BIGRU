"""Pemuatan data, split per-MMSI bebas-kebocoran, dan windowing.

Perbaikan dibanding kode skripsi:
  - Min-Max di-fit HANYA pada data latih (naskah Pers. 11; kode lama memakai
    statistik seluruh cluster termasuk val/test -> kebocoran).
  - Data latih membuang sub_traj ber-MMSI sama dgn target (R1-3).
  - Window dibuat PER sub_traj (tidak menyeberang antar lintasan).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd


REQUIRED_COLS = ["mmsi", "message_timestamp", "latitude", "longitude",
                 "cog", "sog", "sub_traj", "interp"]


def load_data(cfg: dict) -> pd.DataFrame:
    dcfg = cfg["data"]
    cache = dcfg.get("cache_parquet")
    if cache and os.path.exists(cache):
        df = pd.read_parquet(cache)
    else:
        df = pd.read_excel(dcfg["path"])
        if cache:
            df.to_parquet(cache)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom hilang di data: {missing}")
    df["message_timestamp"] = pd.to_datetime(df["message_timestamp"])
    df = df.sort_values(["sub_traj", "message_timestamp"]).reset_index(drop=True)
    # filter panjang minimum (sudah di hulu, dijaga ulang)
    n = df.groupby("sub_traj")["sub_traj"].transform("size")
    df = df[n >= dcfg.get("min_points_per_subtraj", 1)].reset_index(drop=True)
    return df


class MinMax:
    """Min-Max 2D (lat, lon) yang di-fit pada data latih saja."""
    def __init__(self):
        self.mn = None
        self.mx = None

    def fit(self, arr):
        self.mn = arr.min(axis=0)
        self.mx = arr.max(axis=0)
        self.rng = np.where((self.mx - self.mn) == 0, 1.0, self.mx - self.mn)
        return self

    def transform(self, arr):
        return (arr - self.mn) / self.rng

    def inverse(self, arr):
        return arr * self.rng + self.mn


def make_windows(latlon: np.ndarray, past: int, horizon: int, step: int = 1):
    """Window geser dalam SATU sub_traj.

    X[i] = posisi (past) terakhir; y[i] = posisi pada +horizon langkah.
    tgt_idx[i] = indeks absolut (dalam latlon) dari titik target.
    Prediksi satu titik pada horizon tsb, sesuai formulasi one-step naskah
    yang diperluas ke horizon tunggal.
    """
    X, y, idx = [], [], []
    N = len(latlon)
    last = N - horizon
    for i in range(past, last + 1):
        X.append(latlon[i - past:i])
        y.append(latlon[i - 1 + horizon])
        idx.append(i - 1 + horizon)
    if not X:
        return (np.empty((0, past, 2), np.float32),
                np.empty((0, 2), np.float32), np.empty((0,), int))
    return np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(idx, int)


def make_windows_delta(latlon_deg, past, horizon, scale, step=1):
    """Window mode-delta: input = offset tiap titik thd titik terakhir window
    (derajat x scale); target = offset titik +horizon thd titik terakhir window.
    Mengembalikan X, y, idx_target, last_pt_deg (titik terakhir input, derajat).
    """
    X, y, idx, last = [], [], [], []
    N = len(latlon_deg)
    for i in range(past, N - horizon + 1):
        w = latlon_deg[i - past:i]
        lp = w[-1]
        X.append((w - lp) * scale)
        y.append((latlon_deg[i - 1 + horizon] - lp) * scale)
        idx.append(i - 1 + horizon)
        last.append(lp)
    if not X:
        e = np.empty((0, past, 2), np.float32)
        return e, np.empty((0, 2), np.float32), np.empty((0,), int), np.empty((0, 2), float)
    return (np.asarray(X, np.float32), np.asarray(y, np.float32),
            np.asarray(idx, int), np.asarray(last, float))


def build_target_dataset(df, target_id, train_ids, cfg, horizon):
    """Rakit dataset latih/val/uji untuk satu target pada satu horizon.

    Mode ditentukan cfg['model']['predict_mode'] ('delta' disarankan / 'absolute').
    Selalu mengembalikan juga `y_test_deg` (koordinat asli derajat) dan fungsi
    pembalik `to_deg(pred)` agar evaluasi seragam di derajat.
    - train_ids sudah mengecualikan target & (opsional) MMSI-nya (R1-3).
    - Target dibagi kronologis: val_frac awal -> val, sisanya -> uji.
    - test_interp: flag ori/hermite per window uji (R1-2).
    """
    past = cfg["windowing"]["past_history"]
    step = cfg["windowing"]["step"]
    val_frac = cfg["split"]["val_frac"]
    mode = cfg["model"].get("predict_mode", "delta")
    scale = float(cfg["model"].get("delta_scale", 1000.0))

    train_df = df[df["sub_traj"].isin(train_ids)]
    tg = df[df["sub_traj"] == target_id].sort_values("message_timestamp").reset_index(drop=True)
    cut = int(np.ceil(val_frac * len(tg)))
    interp = tg["interp"].to_numpy()
    ll_deg = tg[["latitude", "longitude"]].to_numpy(float)

    if mode == "delta":
        Xtr, ytr = [], []
        for sid, g in train_df.groupby("sub_traj", sort=False):
            ll = g[["latitude", "longitude"]].to_numpy(float)
            Xi, yi, _, _ = make_windows_delta(ll, past, horizon, scale, step)
            if len(Xi):
                Xtr.append(Xi); ytr.append(yi)
        Xtr = np.concatenate(Xtr) if Xtr else np.empty((0, past, 2), np.float32)
        ytr = np.concatenate(ytr) if ytr else np.empty((0, 2), np.float32)

        Xv, yv, iv, lastv = make_windows_delta(ll_deg, past, horizon, scale, step)
        vm, tm = iv < cut, iv >= cut
        Xval, yval = Xv[vm], yv[vm]
        Xte, yte, ite, lte = Xv[tm], yv[tm], iv[tm], lastv[tm]
        y_test_deg = (yte / scale) + lte
        last_pt = lte
        scaler = None

        def to_deg(pred, _last=last_pt):
            return (pred / scale) + _last
    else:  # absolute (Min-Max fit di train saja)
        scaler = MinMax().fit(train_df[["latitude", "longitude"]].to_numpy(float))
        Xtr, ytr = [], []
        for sid, g in train_df.groupby("sub_traj", sort=False):
            ll = scaler.transform(g[["latitude", "longitude"]].to_numpy(float))
            Xi, yi, _ = make_windows(ll, past, horizon, step)
            if len(Xi):
                Xtr.append(Xi); ytr.append(yi)
        Xtr = np.concatenate(Xtr) if Xtr else np.empty((0, past, 2), np.float32)
        ytr = np.concatenate(ytr) if ytr else np.empty((0, 2), np.float32)
        ll_all = scaler.transform(ll_deg)
        Xv, yv, iv = make_windows(ll_all, past, horizon, step)
        vm, tm = iv < cut, iv >= cut
        Xval, yval = Xv[vm], yv[vm]
        Xte, yte, ite = Xv[tm], yv[tm], iv[tm]
        y_test_deg = scaler.inverse(yte)
        last_pt = None

        def to_deg(pred):
            return scaler.inverse(pred)

    test_interp = interp[ite] if len(ite) else np.array([], dtype=object)
    # input asli (derajat) titik-titik window uji, utk baseline:
    xtest_deg = ll_deg[np.clip(
        np.stack([ite - horizon - (past - 1 - k) for k in range(past)], axis=1), 0, len(ll_deg) - 1)] \
        if len(ite) else np.empty((0, past, 2), float)

    return dict(x_train=Xtr, y_train=ytr, x_val=Xval, y_val=yval,
                x_test=Xte, y_test=yte, y_test_deg=y_test_deg, to_deg=to_deg,
                xtest_deg=xtest_deg, scaler=scaler, mode=mode,
                test_tgt_idx=ite, test_interp=test_interp, full=tg, cut=cut)


def training_ids_for_cluster(cluster_label, cluster_table, cluster_col,
                             target_id, target_mmsi, cfg):
    """Daftar sub_traj latih untuk sebuah cluster, dgn pengecualian R1-3."""
    t = cluster_table
    ids = t[t[cluster_col] == cluster_label]["sub_traj"].tolist()
    ids = [s for s in ids if s != target_id]
    if cfg["split"].get("exclude_same_mmsi", True):
        same = set(t[t["mmsi"] == target_mmsi]["sub_traj"])
        ids = [s for s in ids if s not in same]
    return ids
