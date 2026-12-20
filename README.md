# Vessel Trajectory Prediction in the Lombok Strait: HDBSCAN + BiGRU

Code and data accompanying the manuscript *Automatic Identification System-Based Vessel Trajectory Prediction in the Lombok Strait Using Hierarchical Density-Based Clustering and Bidirectional Gated Recurrent Units* (Intelligent Automation & Soft Computing).

Author: Dwi Putra Asana

## What this repository contains

| Folder / file | Content |
|---|---|
| `pipeline/aisrev/` | Python package: data loading, turning-score features, clustering (HDBSCAN, DBSCAN, random subset), baselines (persistence, constant velocity, Kalman CV), RNN models (BiGRU, LSTM, GRU), evaluation and statistics |
| `pipeline/run_clustering.py`, `run_experiment.py`, `run_experiment_heldout.py` | Entry points for the clustering step, the main experiment, and the evaluation on unseen vessels |
| `pipeline/config*.yaml` | Experiment configurations (main targets, additional targets, unseen-vessel targets) |
| `pipeline/data_predict_full_interpolated_AIS_A_v2.xlsx` | Reference data set: 867 sub-trajectories of Class A AIS reports, interpolated to 1 min |
| `pipeline/hasil_*` | Result tables of every run (`results.csv`, `summary_*.csv`, `target_assignment.csv`, per-target predictions) |
| `pipeline/*.csv`, `heldout_targets.json` | Merged per-target results, descriptors, and the list of unseen-vessel targets |
| `heldout/` | Scripts used to retrieve and clean the unseen-vessel data (`fetch.py`, `preprocess.py`) and the resulting logs and features |
| `preprocessing/pre-processing_new_1.ipynb` | Notebook of the raw-data cleaning and trajectory extraction |
| `paper_figures/` | Scripts that draw the figures of the manuscript |

## Method in brief

* Descriptor: cumulative left/right turning scores from the course over ground.
* Clustering: HDBSCAN (min_cluster_size = 5, min_samples = 2), DBSCAN (eps = 0.43, min_samples = 15) and a random subset of the same size as references.
* Model: one recurrent layer of 500 units, five past positions to the next displacement, Min-Max scaling fitted on the training data only, Adam (lr 1e-4), Huber loss, dropout 0.01.
* Leakage-free protocol: for every target the clustering is refitted without it, the target is assigned to a cluster from the first 80% of its samples only, and sub-trajectories of the same vessel are excluded from training.
* Errors are geodesic distances in meters (MAE, RMSE, P90, P95); paired comparisons use the Wilcoxon signed-rank test and a bootstrap over targets.

## Requirements

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r pipeline/requirements.txt
```

A GPU is recommended for the DBSCAN and random-subset pools. TensorFlow 2.10 with CUDA 11.2 / cuDNN 8.1 works on native Windows.

## Running

```bash
cd pipeline
python run_clustering.py
python run_experiment.py --config config.yaml   # add --smoke for a quick test
python run_experiment_heldout.py --config config_heldout.yaml
```

See the `config*.yaml` files for the target lists, seeds and horizons.

## Data and credentials

The unseen-vessel data were retrieved from a private database of our AIS receivers. Connection settings are read from a local `.env` file that is **not** part of this repository; only the retrieval and cleaning scripts and their outputs (features and logs) are provided. The raw AIS dumps are not redistributed.

## License

GPL-3.0, see `LICENSE`.
