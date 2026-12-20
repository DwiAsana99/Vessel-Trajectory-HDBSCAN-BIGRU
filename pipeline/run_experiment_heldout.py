#!/usr/bin/env python3
"""Tahap 2: eksperimen prediksi faktorial + baseline + multi-horizon.

Menjalankan KEDUA formulasi keluaran (delta & absolute) agar bisa dibandingkan
dan dipilih di akhir. Untuk tiap formulasi x target x mode-cluster x horizon:
  - baseline (persistence, constant_velocity, kalman_cv) dievaluasi sekali;
  - tiap encoder (gru/bigru/lstm/bilstm) x tiap seed dilatih & dievaluasi.
Semua galat dilaporkan dalam METER (geodesik) + degree-RMSE + persentil,
dengan opsi evaluasi hanya pada fix AIS asli (interp=='ori', R1-2).

Keluaran: hasil/results.csv (kolom predict_mode membedakan kedua formulasi).

Mode cluster:
  hdbscan - latih pada cluster HDBSCAN target (penetapan 'causal', R1-1/R3-1)
  dbscan  - latih pada cluster DBSCAN target
  none    - latih pada semua sub_traj (kecuali target & MMSI-nya)
  random  - subset acak dari 'none' dgn jumlah = cluster HDBSCAN (R1-6)

Contoh:
  python run_experiment.py --config config.yaml
  python run_experiment.py --smoke        # cepat utk uji jalan
"""
import argparse, os, time, csv
import numpy as np
import yaml

from aisrev import features as F
from aisrev import clustering as C
from aisrev import data as D
from aisrev import models as M
from aisrev import baselines as B
from aisrev import metrics as MET


def evaluate(pred_deg, true_deg, interp=None, ori_only=False):
    if ori_only and interp is not None and len(interp) == len(true_deg):
        mask = (interp == "ori")
        if mask.sum() >= 3:
            pred_deg, true_deg = pred_deg[mask], true_deg[mask]
    return MET.position_errors(pred_deg, true_deg)


def write_row(writer, base, metric):
    row = dict(base)
    for k in ["n", "mae_m", "rmse_m", "median_m", "p90_m", "p95_m", "deg_rmse"]:
        row[k] = round(metric[k], 4) if isinstance(metric[k], float) else metric[k]
    writer.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    if args.smoke:
        cfg["experiment"]["seeds"] = [1]
        cfg["experiment"]["targets"] = cfg["experiment"]["targets"][:1]
        cfg["experiment"]["predict_modes"] = ["delta", "absolute"]
        cfg["windowing"]["horizons"] = [1]
        cfg["model"]["epochs"] = 3
        cfg["model"]["patience"] = 2
        cfg["model"]["units"] = 32
        cfg["model"]["encoders"] = ["bigru"]
        cfg["model"]["cluster_modes"] = ["hdbscan"]
        cfg["experiment"]["random_subset_control"] = False

    out = cfg["output"]["dir"]
    os.makedirs(out, exist_ok=True)

    df = D.load_data(cfg)
    import pandas as _pd
    held = set()
    hp = cfg["data"].get("heldout_path")
    if hp:
        ex = _pd.read_parquet(hp)
        held = set(ex["sub_traj"].unique())
        df = _pd.concat([df, ex], ignore_index=True)
    feat = F.build_feature_table(df, cfg)
    clu = C.run_clustering(feat, cfg)
    ctab = clu["table"]
    scaler_feat, cols = clu["scaler"], clu["cols"]

    targets = cfg["experiment"]["targets"] or sorted(df["sub_traj"].unique())
    horizons = cfg["windowing"]["horizons"]
    encoders = cfg["model"]["encoders"]
    base_modes = list(cfg["model"]["cluster_modes"])
    seeds = cfg["experiment"]["seeds"]
    pmodes = cfg["experiment"].get("predict_modes",
                                   [cfg["model"].get("predict_mode", "delta")])
    ori_only = cfg["experiment"].get("eval_on_original_only", True)
    rng = np.random.default_rng(0)

    fields = ["predict_mode", "target", "mode", "method", "seed", "horizon",
              "train_windows", "n", "mae_m", "rmse_m", "median_m",
              "p90_m", "p95_m", "deg_rmse", "train_windows_full"]
    fout = open(os.path.join(out, "results.csv"), "w", newline="")
    writer = csv.DictWriter(fout, fieldnames=fields)
    writer.writeheader()

    # Penetapan cluster target (tak bergantung formulasi) -> hitung sekali.
    # BEBAS KEBOCORAN (R1-1/R3-1): untuk TIAP target, clusterer (HDBSCAN dan
    # DBSCAN) dan scaler di-fit ulang HANYA pada sub-trajectory selain target;
    # target ditetapkan ke cluster terdekat dari skor belok histori-nya saja.
    from sklearn.preprocessing import StandardScaler  # noqa
    ccfg = cfg["clustering"]
    target_info = {}
    assign_rows = []
    for target in targets:
        if target not in set(df["sub_traj"]):
            continue
        tmmsi = int(df[df.sub_traj == target]["mmsi"].iloc[0])
        ft = feat[(feat.sub_traj != target) & (~feat.sub_traj.isin(held))].reset_index(drop=True)
        Xs, sc_t = C._scale(ft[cols].to_numpy(dtype=float), ccfg["standardize"])
        _, hl = C.fit_hdbscan(Xs, ccfg["hdbscan"]["min_cluster_size"],
                              ccfg["hdbscan"]["min_samples"], ccfg["metric"])
        _, dl = C.fit_dbscan(Xs, ccfg["dbscan"]["eps"],
                             ccfg["dbscan"]["min_samples"], ccfg["metric"])
        tab = ft.copy()
        tab["hdbscan"] = hl
        tab["dbscan"] = dl
        a_h = C.assign_target_cluster(target, df, ft, hl, cfg, sc_t, cols,
                                      mode=ccfg["target_assignment"])
        a_d = C.assign_target_cluster(target, df, ft, dl, cfg, sc_t, cols,
                                      mode=ccfg["target_assignment"])
        ids = {
            "hdbscan": D.training_ids_for_cluster(a_h, tab, "hdbscan", target, tmmsi, cfg),
            "dbscan":  D.training_ids_for_cluster(a_d, tab, "dbscan", target, tmmsi, cfg),
        }
        all_ids = [s_ for s_ in df["sub_traj"].unique() if s_ != target and s_ not in held]
        if cfg["split"].get("exclude_same_mmsi", True):
            same = set(tab[tab.mmsi == tmmsi]["sub_traj"])
            all_ids = [s_ for s_ in all_ids if s_ not in same]
        ids["none"] = all_ids
        if cfg["experiment"].get("random_subset_control", False):
            k = max(len(ids["hdbscan"]), 1)
            ids["random"] = list(rng.choice(all_ids, size=min(k, len(all_ids)),
                                            replace=False))
        target_info[target] = ids
        tfull = feat[feat.sub_traj == target].iloc[0]
        tg = df[df.sub_traj == target]
        assign_rows.append(dict(
            target=target, n_points=len(tg),
            left_full=round(float(tfull["left_score"]), 2),
            right_full=round(float(tfull["right_score"]), 2),
            hdbscan_cluster=int(a_h), hdbscan_n_subtraj=len(ids["hdbscan"]),
            hdbscan_train_points=int(df["sub_traj"].isin(ids["hdbscan"]).sum()),
            dbscan_cluster=int(a_d), dbscan_n_subtraj=len(ids["dbscan"]),
            dbscan_train_points=int(df["sub_traj"].isin(ids["dbscan"]).sum()),
            none_n_subtraj=len(ids["none"]),
            hdbscan_n_clusters=int(len(set(hl)) - (1 if -1 in set(hl) else 0)),
            hdbscan_noise_frac=round(float((np.asarray(hl) == -1).mean()), 3),
            dbscan_n_clusters=int(len(set(dl)) - (1 if -1 in set(dl) else 0)),
            dbscan_noise_frac=round(float((np.asarray(dl) == -1).mean()), 3)))
    import pandas as pd
    pd.DataFrame(assign_rows).to_csv(os.path.join(out, "target_assignment.csv"), index=False)

    t0 = time.time()
    for pmode in pmodes:
        cfg["model"]["predict_mode"] = pmode
        modes = list(base_modes)
        if cfg["experiment"].get("random_subset_control", False) and "random" not in modes:
            modes = modes + ["random"]
        for target, ids_by_mode in target_info.items():
            hz = horizons if pmode == "delta" else cfg["experiment"].get("absolute_horizons", horizons)
            for horizon in hz:
                for mode in modes:
                    ids = ids_by_mode.get(mode, [])
                    if not ids:
                        continue
                    ds = D.build_target_dataset(df, target, ids, cfg, horizon)
                    if len(ds["x_test"]) < 3 or len(ds["x_train"]) < 10:
                        continue
                    true_deg = ds["y_test_deg"]
                    n_full = len(ds["x_train"])
                    cap = cfg["model"].get("max_train_windows")
                    if cap and n_full > cap:
                        sel = np.sort(np.random.default_rng(0).choice(n_full, int(cap), replace=False))
                        ds["x_train"], ds["y_train"] = ds["x_train"][sel], ds["y_train"][sel]
                    bse = dict(predict_mode=pmode, target=target, mode=mode,
                               horizon=horizon, train_windows=len(ds["x_train"]),
                               train_windows_full=n_full)

                    for bname in cfg["baselines"]["enabled"]:
                        pred = B.BASELINES[bname](ds["xtest_deg"], horizon)
                        met = evaluate(pred, true_deg, ds["test_interp"], ori_only)
                        write_row(writer, {**bse, "method": bname, "seed": -1}, met)

                    for enc in encoders:
                        for seed in seeds:
                            model = M.build_model(
                                enc, (ds["x_train"].shape[1], 2),
                                units=cfg["model"]["units"],
                                dropout=cfg["model"]["dropout"],
                                learning_rate=cfg["model"]["learning_rate"],
                                huber_delta=cfg["model"]["huber_delta"])
                            M.train_model(model, ds["x_train"], ds["y_train"],
                                          ds["x_val"], ds["y_val"], cfg, seed=seed)
                            pn = model.predict(ds["x_test"], verbose=0)
                            met = evaluate(ds["to_deg"](pn), true_deg,
                                           ds["test_interp"], ori_only)
                            if seed == seeds[0] and horizon == horizons[0]:
                                pdir = os.path.join(out, "preds")
                                os.makedirs(pdir, exist_ok=True)
                                np.savez_compressed(
                                    os.path.join(pdir, f"{pmode}_{target}_{mode}_{enc}_h{horizon}.npz"),
                                    pred=ds["to_deg"](pn), true=true_deg,
                                    interp=np.asarray(ds["test_interp"]).astype(str),
                                    cv=B.BASELINES["constant_velocity"](ds["xtest_deg"], horizon),
                                    full=ds["full"][["latitude", "longitude"]].to_numpy(float),
                                    cut=ds["cut"])
                            write_row(writer, {**bse, "method": enc, "seed": seed}, met)
                            fout.flush()
                    print(f"[{time.time()-t0:6.0f}s] pm={pmode} {target} "
                          f"h={horizon} mode={mode} train_win={len(ds['x_train'])}")
    fout.close()
    print("\nSelesai ->", os.path.join(out, "results.csv"))


if __name__ == "__main__":
    main()
