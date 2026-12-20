"""Clustering sub_traj pada ruang skor belok + penetapan bebas-kebocoran.

Menjawab:
  R2-2  - laporkan jumlah cluster, ukuran per cluster, fraksi noise.
  R1-10 - penanganan noise pada indeks validitas; pilihan setting.
  R1-1 / R3-1 - penetapan cluster target TANPA memakai segmen uji:
           clusterer di-fit pada lintasan latih (teramati penuh); target
           ditetapkan dari skor belok histori-nya saja (mode 'causal').
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

try:
    import hdbscan as _hdbscan
    _HAS_HDBSCAN = True
except Exception:          # fallback ke implementasi sklearn jika ada
    _HAS_HDBSCAN = False
    try:
        from sklearn.cluster import HDBSCAN as _SKHDBSCAN
        _HAS_SK_HDBSCAN = True
    except Exception:
        _HAS_SK_HDBSCAN = False


def _scale(X, standardize):
    if standardize:
        sc = StandardScaler().fit(X)
        return sc.transform(X), sc
    return X, None


def cluster_distribution(labels) -> dict:
    """Ringkasan distribusi cluster (R2-2)."""
    lab = pd.Series(labels)
    noise = int((lab == -1).sum())
    sizes = lab[lab != -1].value_counts().sort_values(ascending=False)
    return {
        "n_clusters": int(sizes.size),
        "n_noise": noise,
        "noise_frac": float(noise / len(lab)) if len(lab) else 0.0,
        "sizes": sizes.to_dict(),
        "largest": int(sizes.iloc[0]) if sizes.size else 0,
        "largest_frac": float(sizes.iloc[0] / len(lab)) if sizes.size else 0.0,
    }


def fit_hdbscan(X, min_cluster_size=5, min_samples=2, metric="euclidean"):
    if _HAS_HDBSCAN:
        m = _hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                             min_samples=min_samples, metric=metric,
                             prediction_data=True)
        labels = m.fit_predict(np.ascontiguousarray(X, dtype=np.float64))
        return m, labels
    if _HAS_SK_HDBSCAN:
        m = _SKHDBSCAN(min_cluster_size=min_cluster_size,
                       min_samples=min_samples, metric=metric)
        labels = m.fit_predict(X)
        return m, labels
    raise ImportError("Install paket 'hdbscan' (pip install hdbscan) "
                      "atau scikit-learn>=1.3.")


def fit_dbscan(X, eps=0.43, min_samples=15, metric="euclidean"):
    m = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    labels = m.fit_predict(X)
    return m, labels


def run_clustering(feat: pd.DataFrame, cfg: dict):
    """Fit HDBSCAN & DBSCAN pada seluruh tabel fitur (deskriptif, utk Tabel 5/6).

    Mengembalikan dict berisi label, scaler, model, dan distribusi tiap metode.
    """
    ccfg = cfg["clustering"]
    from .features import feature_columns
    cols = feature_columns(cfg)
    X = feat[cols].to_numpy(dtype=float)
    Xs, scaler = _scale(X, ccfg["standardize"])

    hm, hlab = fit_hdbscan(Xs, ccfg["hdbscan"]["min_cluster_size"],
                           ccfg["hdbscan"]["min_samples"], ccfg["metric"])
    dm, dlab = fit_dbscan(Xs, ccfg["dbscan"]["eps"],
                          ccfg["dbscan"]["min_samples"], ccfg["metric"])
    out = feat.copy()
    out["hdbscan"] = hlab
    out["dbscan"] = dlab
    return {
        "table": out, "scaler": scaler, "cols": cols,
        "hdbscan_model": hm, "dbscan_model": dm,
        "hdbscan_dist": cluster_distribution(hlab),
        "dbscan_dist": cluster_distribution(dlab),
    }


# --------------------------------------------------------------------------
# Penetapan cluster BEBAS KEBOCORAN untuk target (R1-1 / R3-1)
# --------------------------------------------------------------------------
def assign_target_cluster(target_id, df, feat_train, train_labels, cfg,
                          scaler, cols, mode="causal"):
    """Tetapkan cluster sebuah target.

    mode='oracle' : skor dari seluruh sekuens target (cara lama, utk perbandingan).
    mode='causal' : skor dihitung HANYA dari histori (val_frac awal) target,
                    lalu ditetapkan ke cluster terdekat berdasarkan centroid
                    cluster latih. Ini mensimulasikan keputusan saat inferensi
                    real-time ketika hanya observasi lampau tersedia.
    """
    from .features import build_feature_table
    sub = df[df["sub_traj"] == target_id].sort_values("message_timestamp")
    if mode == "causal":
        cut = int(np.ceil(cfg["split"]["val_frac"] * len(sub)))
        sub = sub.iloc[:cut]
    ft = build_feature_table(sub.assign(sub_traj=target_id), cfg,
                             subset_ids={target_id})
    x = ft[cols].to_numpy(dtype=float)
    if scaler is not None:
        x = scaler.transform(x)

    # Centroid tiap cluster latih (abaikan noise -1)
    Xtr = feat_train[cols].to_numpy(dtype=float)
    if scaler is not None:
        Xtr = scaler.transform(Xtr)
    labs = np.asarray(train_labels)
    uniq = [c for c in np.unique(labs) if c != -1]
    if not uniq:
        return -1
    cents = {c: Xtr[labs == c].mean(axis=0) for c in uniq}
    d = {c: np.linalg.norm(x[0] - cents[c]) for c in uniq}
    return min(d, key=d.get)
