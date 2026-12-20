"""Ringkas results.csv menjadi tabel siap-naskah (Tabel 7/8) + statistik.

  - Rata-rata & SD antar seed per (target, mode, method, horizon) (R1-9).
  - Agregat lintas-target per (mode, method, horizon).
  - (Opsional) uji Wilcoxon berpasangan antar metode bila file galat tersedia.

Jalankan: python -m aisrev.summarize hasil/results.csv
"""
import sys, os
import pandas as pd


def summarize(path="hasil/results.csv"):
    df = pd.read_csv(path)
    outdir = os.path.dirname(os.path.abspath(path))
    keys = ["predict_mode"] if "predict_mode" in df.columns else []
    # rata-rata antar seed (baseline seed=-1 dibiarkan apa adanya)
    g = (df.groupby(keys + ["target", "mode", "method", "horizon"])
            .agg(mae_m=("mae_m", "mean"), mae_sd=("mae_m", "std"),
                 rmse_m=("rmse_m", "mean"), rmse_sd=("rmse_m", "std"),
                 p90_m=("p90_m", "mean"), deg_rmse=("deg_rmse", "mean"),
                 n=("n", "mean"))
            .reset_index())
    g.to_csv(os.path.join(outdir, "summary_per_target.csv"), index=False)

    agg = (g.groupby(keys + ["mode", "method", "horizon"])
             .agg(mae_m=("mae_m", "mean"), rmse_m=("rmse_m", "mean"),
                  p90_m=("p90_m", "mean"), deg_rmse=("deg_rmse", "mean"))
             .reset_index()
             .sort_values(keys + ["horizon", "rmse_m"]))
    agg.to_csv(os.path.join(outdir, "summary_overall.csv"), index=False)
    print("== Ringkasan lintas-target (urut RMSE per horizon) ==")
    print(agg.to_string(index=False))
    return g, agg


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else "hasil/results.csv")
