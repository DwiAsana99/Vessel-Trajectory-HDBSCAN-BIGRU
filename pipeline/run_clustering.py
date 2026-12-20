#!/usr/bin/env python3
"""Tahap 1: fitur skor belok + clustering + distribusi (Tabel 5/6, R2-2/R1-10).

Keluaran (folder output):
  features.csv            - skor belok per sub_traj
  cluster_table.csv       - label HDBSCAN & DBSCAN per sub_traj
  cluster_distribution.json - jumlah cluster, ukuran, fraksi noise tiap metode

Jalankan:  python run_clustering.py --config config.yaml
"""
import argparse, json, os
import yaml
import pandas as pd
from aisrev import features as F
from aisrev import clustering as C
from aisrev import data as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    os.makedirs(cfg["output"]["dir"], exist_ok=True)

    df = D.load_data(cfg)
    print(f"Data: {len(df)} baris, {df.sub_traj.nunique()} sub_traj, "
          f"{df.mmsi.nunique()} MMSI")

    feat = F.build_feature_table(df, cfg)
    feat.to_csv(os.path.join(cfg["output"]["dir"], "features.csv"), index=False)

    res = C.run_clustering(feat, cfg)
    res["table"].to_csv(os.path.join(cfg["output"]["dir"],
                                     "cluster_table.csv"), index=False)
    dist = {"hdbscan": res["hdbscan_dist"], "dbscan": res["dbscan_dist"]}
    # ringkas sizes agar JSON ringkas
    for k in dist:
        dist[k]["sizes"] = {str(c): int(n) for c, n in list(dist[k]["sizes"].items())}
    json.dump(dist, open(os.path.join(cfg["output"]["dir"],
              "cluster_distribution.json"), "w"), indent=2)

    print("\n== HDBSCAN ==")
    print(f"  cluster={res['hdbscan_dist']['n_clusters']}, "
          f"noise={res['hdbscan_dist']['noise_frac']*100:.1f}%")
    print("== DBSCAN ==")
    print(f"  cluster={res['dbscan_dist']['n_clusters']}, "
          f"terbesar={res['dbscan_dist']['largest']} "
          f"({res['dbscan_dist']['largest_frac']*100:.1f}%), "
          f"noise={res['dbscan_dist']['noise_frac']*100:.1f}%")
    print("\nSelesai. Lihat folder:", cfg["output"]["dir"])


if __name__ == "__main__":
    main()
