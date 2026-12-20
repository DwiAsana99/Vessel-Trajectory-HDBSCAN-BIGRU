"""Baseline non-pembelajaran (R1-7 / R2-4).

Dievaluasi pada window uji yang SAMA dengan model (horizon sama), sehingga
perbandingan adil. Baseline bekerja pada koordinat asli (derajat); galat
dihitung dalam meter oleh metrics.position_errors.

  persistence        : posisi +horizon = posisi terakhir yang teramati.
  constant_velocity  : ekstrapolasi dari dua posisi terakhir, dikali horizon.
  kalman_cv          : filter Kalman model kecepatan-konstan (2D), prediksi
                       horizon langkah ke depan.
"""
from __future__ import annotations
import numpy as np


def predict_persistence(x_latlon, horizon):
    """x_latlon: (N, past, 2) koordinat ASLI (derajat). Pred = titik terakhir."""
    return x_latlon[:, -1, :].copy()


def predict_constant_velocity(x_latlon, horizon):
    """Kecepatan konstan dari dua titik terakhir, diekstrapolasi `horizon` langkah."""
    last = x_latlon[:, -1, :]
    prev = x_latlon[:, -2, :]
    vel = last - prev
    return last + vel * horizon


def _kalman_cv_step(z_seq, horizon, dt=1.0, q=1e-5, r=1e-4):
    """Satu runtun observasi (past,2) -> prediksi horizon langkah via Kalman CV."""
    # state = [lat, lon, vlat, vlon]
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = np.eye(4) * q
    Rm = np.eye(2) * r
    x = np.array([z_seq[0, 0], z_seq[0, 1], 0.0, 0.0])
    P = np.eye(4)
    for z in z_seq[1:]:
        x = F @ x
        P = F @ P @ F.T + Q
        y = z - H @ x
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(4) - K @ H) @ P
    for _ in range(horizon):
        x = F @ x
    return x[:2]


def predict_kalman_cv(x_latlon, horizon):
    out = np.empty((len(x_latlon), 2))
    for i in range(len(x_latlon)):
        out[i] = _kalman_cv_step(x_latlon[i], horizon)
    return out


BASELINES = {
    "persistence": predict_persistence,
    "constant_velocity": predict_constant_velocity,
    "kalman_cv": predict_kalman_cv,
}
