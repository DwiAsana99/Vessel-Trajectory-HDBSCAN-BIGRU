"""Skor belok (turning scores) dari COG.

Mereproduksi Algoritma 1 naskah (koreksi wrap 0/360, kompresi blok-5, bobot
berjenjang, akumulasi skor kiri/kanan), dengan opsi tambahan yang diminta
Reviewer 3 (R3-2): normalisasi terhadap panjang lintasan dan fitur
kecepatan/kelengkungan.

Catatan reproduksibilitas (R2-2): deskriptor = (left_score, right_score),
dihitung atas rata-rata COG per blok 5 pengamatan berturut-turut tanpa overlap.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def correct_cog(cog) -> np.ndarray:
    """Hilangkan diskontinuitas 0/360: jika COG<180 dan ada nilai >300 dalam 5
    pengamatan sebelumnya, tambahkan 360 (sesuai naskah)."""
    c = np.asarray(cog, dtype=float).copy()
    for i in range(len(c)):
        if c[i] < 180 and np.any(c[max(0, i - 5):i] > 300):
            c[i] += 360.0
    return c


def compress_blocks(cog, block_size: int = 5) -> np.ndarray:
    """Rata-ratakan tiap blok `block_size` nilai COG tanpa overlap."""
    c = np.asarray(cog, dtype=float)
    return np.array([c[i:i + block_size].mean()
                     for i in range(0, len(c), block_size)])


def turning_scores(cog, block_size=5, w_strong=1.0, w_weak=0.25,
                   normalize_by_length=False):
    """Hitung (left_score, right_score) dari satu urutan COG.

    normalize_by_length=True (R3-2): bagi skor dengan jumlah selisih blok,
    sehingga skor tidak tumbuh sekadar karena lintasan lebih panjang.
    """
    c = compress_blocks(correct_cog(cog), block_size)
    L = R = 0.0
    n = max(len(c) - 1, 1)
    for i in range(len(c) - 1):
        d = c[i] - c[i + 1]
        a = abs(d)
        if a > 15:
            w = w_strong
        elif a > 5:
            w = w_weak
        else:
            w = 0.0
        if d < 0:
            L += w * a
        elif d > 0:
            R += w * a
    if normalize_by_length:
        L /= n
        R /= n
    return L, R


def speed_curvature_features(sub: pd.DataFrame):
    """Fitur tambahan opsional (R3-2): variasi SOG dan kelengkungan rata-rata.

    Kelengkungan didekati dari perubahan sudut arah antar langkah dibagi jarak.
    """
    sog = sub["sog"].to_numpy(dtype=float)
    sog_var = float(np.nanvar(sog)) if len(sog) else 0.0
    cog = correct_cog(sub["cog"].to_numpy())
    dtheta = np.abs(np.diff(cog))
    dtheta = np.minimum(dtheta, 360 - dtheta)  # selisih sudut terkecil
    curv = float(np.nanmean(dtheta)) if len(dtheta) else 0.0
    return sog_var, curv


def build_feature_table(df: pd.DataFrame, cfg: dict,
                        subset_ids=None) -> pd.DataFrame:
    """Bangun tabel fitur per sub_traj.

    subset_ids: jika diberikan, hanya proses sub_traj tsb (dipakai untuk
    menghitung skor target dari HISTORI saja - lihat clustering.assign_* ).
    """
    fcfg = cfg["features"]
    rows = []
    groups = df.groupby("sub_traj", sort=False)
    for sid, g in groups:
        if subset_ids is not None and sid not in subset_ids:
            continue
        g = g.sort_values("message_timestamp")
        L, R = turning_scores(
            g["cog"].to_numpy(),
            block_size=fcfg["block_size"],
            w_strong=fcfg["w_strong"], w_weak=fcfg["w_weak"],
            normalize_by_length=fcfg["normalize_by_length"],
        )
        row = dict(sub_traj=sid, left_score=L, right_score=R,
                   n=len(g), mmsi=int(g["mmsi"].iloc[0]))
        if fcfg.get("add_speed_curvature", False):
            sv, cv = speed_curvature_features(g)
            row["sog_var"] = sv
            row["curvature"] = cv
        rows.append(row)
    return pd.DataFrame(rows)


def feature_columns(cfg: dict):
    cols = ["left_score", "right_score"]
    if cfg["features"].get("add_speed_curvature", False):
        cols += ["sog_var", "curvature"]
    return cols
