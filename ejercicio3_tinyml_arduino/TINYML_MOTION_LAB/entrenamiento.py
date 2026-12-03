"""Entrenamiento del clasificador compacto de movimiento en TensorFlow/Keras.

Separación estricta por sesiones (sin fuga de datos):
- Sesión 1 (90 ventanas: 30 por clase) -> Entrenamiento
- Sesión 2 (90 ventanas: 30 por clase) -> Validación
- Sesión 3 (90 ventanas: 30 por clase) -> Reservada para evaluación final
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset" / "senales_acelerometro.csv"
RESULTADOS_DIR = BASE_DIR / "resultados"
KERAS_PATH = RESULTADOS_DIR / "modelo_keras.keras"
HISTORIAL_PATH = RESULTADOS_DIR / "historial_entrenamiento.json"

CLASES = [
    "REPOSO HORIZONTAL",
    "INCLINACIÓN SOSTENIDA",
    "OSCILACIÓN",
]
CLASE_A_ID = {c: i for i, c in enumerate(CLASES)}
MUESTRAS_POR_VENTANA = 100


def cargar_sesion(df: pd.DataFrame, sesion: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extrae ventanas (N, 100, 1, 3) y etiquetas enteras de una sesión específica."""
    sub = df[df["sesion"] == sesion]
    xs, ys, ids = [], [], []
    for wid, grp in sub.groupby("id_ventana", sort=True):
        grp = grp.sort_values("tiempo")
        arr = grp[["eje_x", "eje_y", "eje_z"]].to_numpy(dtype=np.float32).reshape(MUESTRAS_POR_VENTANA, 1, 3)
        xs.append(arr)
        ys.append(CLASE_A_ID[str(grp["etiqueta"].iloc[0])])
        ids.append(int(wid))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32), ids


def construir_modelo() -> tf.keras.Model:
    """Arquitectura CNN 1D compacta (Conv2D k x 1) compatible con TensorFlow Lite Micro."""
    inputs = tf.keras.Input(shape=(MUESTRAS_POR_VENTANA, 1, 3), name="ventana_imu")
    x = tf.keras.layers.Conv2D(8, (5, 1), padding="same", activation="relu", name="conv_1")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 1), name="pool_1")(x)
    x = tf.keras.layers.Conv2D(12, (5, 1), padding="same", activation="relu", name="conv_2")(x)
    x = tf.keras.layers.MaxPooling2D((5, 1), name="pool_2")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(16, activation="relu", name="densa_16")(x)
    x = tf.keras.layers.Dropout(0.15, name="dropout")(x)
    outputs = tf.keras.layers.Dense(len(CLASES), activation="softmax", name="salida_clases")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tinyml_motion_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def entrenar() -> dict:
    """Entrena el modelo con Sesión 1, valida con Sesión 2 y guarda el artefacto Keras."""
    tf.keras.utils.set_random_seed(2026)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    x_train, y_train, _ = cargar_sesion(df, 1)
    x_val, y_val, _ = cargar_sesion(df, 2)

    model = construir_modelo()
    cb_early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=12,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=60,
        batch_size=15,
        callbacks=[cb_early],
        verbose=0,
    )

    model.save(KERAS_PATH)
    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    train_loss, train_acc = model.evaluate(x_train, y_train, verbose=0)

    resumen = {
        "parametros_totales": int(model.count_params()),
        "ventanas_entrenamiento_sesion1": int(len(x_train)),
        "ventanas_validacion_sesion2": int(len(x_val)),
        "epocas_ejecutadas": len(history.history["loss"]),
        "exactitud_train_pct": round(float(train_acc) * 100.0, 2),
        "exactitud_val_pct": round(float(val_acc) * 100.0, 2),
        "perdida_train": round(float(train_loss), 4),
        "perdida_val": round(float(val_loss), 4),
    }
    HISTORIAL_PATH.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Modelo entrenado ({resumen['parametros_totales']} params) -> {KERAS_PATH}")
    print(f"     Exactitud Entrenamiento (Sesión 1): {resumen['exactitud_train_pct']}% | Validación (Sesión 2): {resumen['exactitud_val_pct']}%")
    return resumen


if __name__ == "__main__":
    entrenar()
