"""Metrik galat - geodesik (meter) + degree-RMSE + persentil + statistik.

Menjawab:
  R1-8 / R2-5 - galat posisi geodesik dalam meter; sertakan persentil tinggi;
                nyatakan cara menggabungkan lat & lon (di sini: jarak haversine
                titik, lalu rata/persentil; degree-RMSE disimpan utk kontinuitas
                dgn tabel lama = akar rata-rata kuadrat residual lat & lon
                yang ditumpuk).
  R1-9        - bootstrap blok utk selang kepercayaan; Wilcoxon signed-rank.
"""
from __future__ import annotations
import numpy as np


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def position_errors(pred_latlon, true_latlon):
    """Galat per titik dalam meter (haversine) + ringkasan."""
    d = haversine_m(true_latlon[:, 0], true_latlon[:, 1],
                    pred_latlon[:, 0], pred_latlon[:, 1])
    dlat = pred_latlon[:, 0] - true_latlon[:, 0]
    dlon = pred_latlon[:, 1] - true_latlon[:, 1]
    deg_rmse = float(np.sqrt(np.mean(np.concatenate([dlat, dlon]) ** 2)))
    return {
        "n": int(len(d)),
        "mae_m": float(np.mean(d)),
        "rmse_m": float(np.sqrt(np.mean(d ** 2))),
        "median_m": float(np.median(d)),
        "p90_m": float(np.percentile(d, 90)),
        "p95_m": float(np.percentile(d, 95)),
        "deg_rmse": deg_rmse,
        "errors_m": d,
    }


def block_bootstrap_ci(errors_m, n_boot=1000, block=10, seed=0, alpha=0.05):
    """Selang kepercayaan rata-rata galat via block bootstrap (R1-9).

    Blok menjaga ketergantungan antar galat yang berdekatan (window overlap).
    """
    rng = np.random.default_rng(seed)
    e = np.asarray(errors_m)
    n = len(e)
    if n == 0:
        return (float("nan"), float("nan"))
    nblocks = int(np.ceil(n / block))
    means = []
    starts_max = max(n - block, 0)
    for _ in range(n_boot):
        idx = []
        for _ in range(nblocks):
            s = rng.integers(0, starts_max + 1)
            idx.extend(range(s, min(s + block, n)))
        means.append(np.mean(e[idx[:n]]))
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def wilcoxon_pairs(err_a, err_b):
    """Wilcoxon signed-rank berpasangan antar dua metode (R1-9).

    Bandingkan galat per-titik pada window uji yang sama. Mengembalikan
    (statistik, p-value); butuh scipy.
    """
    from scipy.stats import wilcoxon
    a, b = np.asarray(err_a), np.asarray(err_b)
    m = min(len(a), len(b))
    if m < 5:
        return (float("nan"), float("nan"))
    try:
        s, p = wilcoxon(a[:m], b[:m])
        return float(s), float(p)
    except Exception:
        return (float("nan"), float("nan"))
