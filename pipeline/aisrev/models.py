"""Model recurrent - konfigurasi final naskah (1 lapis, 500 unit, 5->1).

R1-5: bandingkan sel (GRU vs LSTM) dan arah (searah vs dua-arah) secara
terpisah -> empat encoder dgn jumlah unit & anggaran tuning setara:
  gru    : GRU searah
  bigru  : GRU dua-arah
  lstm   : LSTM searah
  bilstm : LSTM dua-arah

Catatan jumlah parameter: lapisan dua-arah memiliki ~2x parameter lapisan
searah pada jumlah unit sama. Agar perbandingan adil (R1-5), gunakan
`match_params=True` untuk memakai units/sqrt(2) pada sel searah sehingga
jumlah parameter setara; default mengikuti naskah (units sama).
"""
from __future__ import annotations
import math


def build_model(encoder: str, input_shape, units=500, dropout=0.01,
                learning_rate=1e-4, huber_delta=1.0, match_params=False):
    import tensorflow as tf
    L = tf.keras.layers

    u = units
    if match_params and encoder in ("gru", "lstm"):
        u = int(round(units / math.sqrt(2)))  # setarakan dgn dua-arah

    cell = {"gru": L.GRU, "bigru": L.GRU,
            "lstm": L.LSTM, "bilstm": L.LSTM}[encoder]
    bidir = encoder in ("bigru", "bilstm")

    rec = cell(u, return_sequences=False)
    if bidir:
        rec = L.Bidirectional(rec)

    model = tf.keras.Sequential([
        L.Input(shape=input_shape),
        rec,
        L.Dropout(dropout),
        L.Dense(2),                 # (lat, lon) ternormalisasi
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.Huber(delta=huber_delta),
        metrics=["mae"],
    )
    return model


def train_model(model, x_train, y_train, x_val, y_val, cfg, seed=1):
    import numpy as np
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    mcfg = cfg["model"]
    cb = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=mcfg["patience"],
        restore_best_weights=True)]
    # Jika data validasi terlalu kecil utk membentuk window, latih tanpa val.
    val = (x_val, y_val) if len(x_val) > 0 else None
    if val is None:
        cb = []
    model.fit(x_train, y_train,
              validation_data=val,
              epochs=mcfg["epochs"], batch_size=mcfg["batch_size"],
              callbacks=cb, verbose=0)
    return model
