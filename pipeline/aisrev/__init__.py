"""Pipeline revisi prediksi lintasan kapal AIS (HDBSCAN/DBSCAN x RNN).

Modul:
  features   - skor belok kiri/kanan dari COG (Algoritma 1 naskah) + opsi R3-2
  clustering - HDBSCAN/DBSCAN, distribusi, penetapan cluster bebas-kebocoran
  data       - load, split per-MMSI, windowing, Min-Max fit-di-train
  models     - GRU/BiGRU/LSTM/BiLSTM (1 lapis, konfigurasi final naskah)
  baselines  - persistence, constant-velocity, Kalman CV
  metrics    - galat geodesik (meter), degree-RMSE, persentil, per-horizon
"""
__all__ = ["features", "clustering", "data", "models", "baselines", "metrics"]
