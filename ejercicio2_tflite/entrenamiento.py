"""
Módulo de entrenamiento de la CNN compacta en TensorFlow/Keras para VISION TFLITE LAB.

Requisitos cumplidos:
- Arquitectura CNN compacta (~81k parámetros) para equipos con recursos limitados.
- 3 clases de salida (LIBRE, OCUPADO, MANTENIMIENTO).
- Función de pérdida: sparse_categorical_crossentropy.
- Optimizador: Adam.
- Entrenamiento exclusivo con sesiones 1 y 2 (120 imágenes).
- Validación exclusiva con sesión 3 (60 imágenes).
- Evaluación final aislada con sesión 4 (60 imágenes, jamás vista en entrenamiento).
- Guarda model.keras, historial de entrenamiento y gráficas de precisión y pérdida.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocesamiento import (
    EVIDENCIAS_DIR,
    IMG_ALTO,
    IMG_ANCHO,
    IMG_CANALES,
    IMG_SIZE,
    MODELOS_DIR,
    NUM_CLASES,
    RESULTADOS_DIR,
    asegurar_directorios,
    cargar_conjuntos_experimentales,
)


def construir_cnn_compacta(
    tamano_entrada: tuple[int, int, int] = (IMG_ALTO, IMG_ANCHO, IMG_CANALES),
    num_clases: int = NUM_CLASES,
) -> tf.keras.Model:
    """
    Construye una CNN compacta de 3 bloques convolucionales con GlobalAveragePooling2D.

    Diseñada para mantener alta capacidad de discriminación cromática y espacial
    con un número reducido de parámetros (~81,187), permitiendo demostrar el impacto
    real de la cuantización INT8 frente a Float32 respecto al límite de 256 KiB.
    """
    entradas = tf.keras.Input(shape=tamano_entrada, name="imagen_rgb")

    x = tf.keras.layers.Conv2D(
        32, (3, 3), padding="same", activation="relu", name="conv1"
    )(entradas)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = tf.keras.layers.Conv2D(
        64, (3, 3), padding="same", activation="relu", name="conv2"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool2")(x)

    x = tf.keras.layers.Conv2D(
        96, (3, 3), padding="same", activation="relu", name="conv3"
    )(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool3")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.25, name="dropout1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_oculta")(x)
    x = tf.keras.layers.Dropout(0.15, name="dropout2")(x)
    salidas = tf.keras.layers.Dense(
        num_clases, activation="softmax", name="probabilidades"
    )(x)

    modelo = tf.keras.Model(inputs=entradas, outputs=salidas, name="VisionTFLiteCNN")
    return modelo


def _crear_dataset_aumentado(
    X_train: np.ndarray, y_train: np.ndarray, batch_size: int, seed: int
) -> tf.data.Dataset:
    """Aplica aumentación ligera únicamente sobre el conjunto de entrenamiento."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_train))
    X_shuf = X_train[idx]
    y_shuf = y_train[idx]

    ds = tf.data.Dataset.from_tensor_slices((X_shuf, y_shuf))

    def aumentar(img: tf.Tensor, etiqueta: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        img = tf.image.random_flip_left_right(img, seed=seed)
        img = tf.image.random_flip_up_down(img, seed=seed + 1)
        img = tf.image.random_brightness(img, max_delta=0.08, seed=seed + 2)
        img = tf.image.random_contrast(img, lower=0.88, upper=1.12, seed=seed + 3)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, etiqueta

    ds = ds.shuffle(buffer_size=len(X_train), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(aumentar, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def graficar_historial_entrenamiento(
    historial_df: pd.DataFrame,
    acc_test: float | None = None,
    loss_test: float | None = None,
) -> tuple[Path, Path]:
    """Genera y guarda las gráficas de precisión y pérdida en evidencias/ y resultados/."""
    ruta_evidencia = EVIDENCIAS_DIR / "entrenamiento.png"
    ruta_resultado = RESULTADOS_DIR / "curvas_entrenamiento.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="#07080f")
    epocas = historial_df["epoca"]

    for ax in (ax1, ax2):
        ax.set_facecolor("#111426")
        ax.grid(True, color="#2a2e4d", linestyle="--", linewidth=0.7, alpha=0.7)
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2e4d")

    # Precisión
    ax1.plot(
        epocas,
        historial_df["accuracy"] * 100.0,
        label="Entrenamiento (Sesiones 1-2)",
        color="#8b5cf6",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
    )
    ax1.plot(
        epocas,
        historial_df["val_accuracy"] * 100.0,
        label="Validación (Sesión 3)",
        color="#38bdf8",
        linewidth=2.3,
        marker="s",
        markersize=3.5,
    )
    if acc_test is not None:
        ax1.axhline(
            acc_test * 100.0,
            color="#22c55e",
            linestyle=":",
            linewidth=1.8,
            label=f"Prueba Sesión 4 ({acc_test * 100.0:.2f}%)",
        )
    ax1.set_title("Precisión por época", color="#f1f5f9", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Época", color="#cbd5e1")
    ax1.set_ylabel("Precisión (%)", color="#cbd5e1")
    ax1.set_ylim(0, 105)
    ax1.legend(facecolor="#0d1020", edgecolor="#2a2e4d", labelcolor="#f1f5f9")

    # Pérdida
    ax2.plot(
        epocas,
        historial_df["loss"],
        label="Entrenamiento (Sesiones 1-2)",
        color="#8b5cf6",
        linewidth=2.3,
        marker="o",
        markersize=3.5,
    )
    ax2.plot(
        epocas,
        historial_df["val_loss"],
        label="Validación (Sesión 3)",
        color="#38bdf8",
        linewidth=2.3,
        marker="s",
        markersize=3.5,
    )
    if loss_test is not None:
        ax2.axhline(
            loss_test,
            color="#22c55e",
            linestyle=":",
            linewidth=1.8,
            label=f"Prueba Sesión 4 ({loss_test:.4f})",
        )
    ax2.set_title(
        "Pérdida (sparse_categorical_crossentropy)",
        color="#f1f5f9",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xlabel("Época", color="#cbd5e1")
    ax2.set_ylabel("Pérdida", color="#cbd5e1")
    ax2.legend(facecolor="#0d1020", edgecolor="#2a2e4d", labelcolor="#f1f5f9")

    fig.suptitle(
        "VISION TFLITE LAB — Entrenamiento CNN Compacta",
        color="#f1f5f9",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(ruta_evidencia, dpi=150, facecolor=fig.get_facecolor())
    fig.savefig(ruta_resultado, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return ruta_evidencia, ruta_resultado


def entrenar_modelo(
    epochs: int = 35,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Entrena la CNN compacta y guarda el modelo, historial y gráficas.

    Las imágenes de la sesión 4 se mantienen completamente excluidas del entrenamiento
    y solo se usan al final para verificar la generalización del modelo Keras.
    """
    asegurar_directorios()
    tf.keras.utils.set_random_seed(seed)

    datos = cargar_conjuntos_experimentales(tamano=IMG_SIZE)
    X_train, y_train = datos["X_train"], datos["y_train"]
    X_val, y_val = datos["X_val"], datos["y_val"]
    X_test, y_test = datos["X_test"], datos["y_test"]

    modelo = construir_cnn_compacta()
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ds_train = _crear_dataset_aumentado(X_train, y_train, batch_size=batch_size, seed=seed)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            min_delta=1e-3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
        ),
    ]

    hist = modelo.fit(
        ds_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluación final en Sesión 4 (nunca vista en fit ni callbacks)
    loss_test, acc_test = modelo.evaluate(X_test, y_test, verbose=0)

    ruta_keras = MODELOS_DIR / "model.keras"
    modelo.save(ruta_keras)

    historial_dict = {
        k: [float(v) for v in vals] for k, vals in hist.history.items()
    }
    epocas_reales = list(range(1, len(historial_dict["loss"]) + 1))
    df_hist = pd.DataFrame(
        {
            "epoca": epocas_reales,
            "loss": historial_dict["loss"],
            "accuracy": historial_dict["accuracy"],
            "val_loss": historial_dict["val_loss"],
            "val_accuracy": historial_dict["val_accuracy"],
        }
    )

    ruta_hist_csv = RESULTADOS_DIR / "historial_entrenamiento.csv"
    df_hist.to_csv(ruta_hist_csv, index=False)

    ruta_graf_evid, ruta_graf_res = graficar_historial_entrenamiento(
        df_hist, acc_test=float(acc_test), loss_test=float(loss_test)
    )

    resumen = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "arquitectura": modelo.name,
        "parametros_totales": int(modelo.count_params()),
        "epocas_solicitadas": epochs,
        "epocas_ejecutadas": len(epocas_reales),
        "batch_size": batch_size,
        "learning_rate_inicial": learning_rate,
        "tamano_keras_kib": round(ruta_keras.stat().st_size / 1024.0, 2),
        "precision_final_train": round(float(df_hist["accuracy"].iloc[-1]) * 100.0, 2),
        "precision_mejor_val": round(float(df_hist["val_accuracy"].max()) * 100.0, 2),
        "loss_mejor_val": round(float(df_hist["val_loss"].min()), 4),
        "precision_prueba_sesion_04": round(float(acc_test) * 100.0, 2),
        "loss_prueba_sesion_04": round(float(loss_test), 4),
        "ruta_modelo": str(ruta_keras),
        "ruta_historial_csv": str(ruta_hist_csv),
        "ruta_grafica_evidencia": str(ruta_graf_evid),
        "ruta_grafica_resultado": str(ruta_graf_res),
        "historial": historial_dict,
    }

    ruta_hist_json = RESULTADOS_DIR / "historial_entrenamiento.json"
    ruta_hist_json.write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resumen


if __name__ == "__main__":
    info = entrenar_modelo()
    print("\n=== ENTRENAMIENTO COMPLETADO ===")
    print(f"Parámetros totales: {info['parametros_totales']:,}")
    print(f"Épocas ejecutadas: {info['epocas_ejecutadas']}")
    print(f"Tamaño model.keras: {info['tamano_keras_kib']} KiB")
    print(f"Mejor precisión validación (Sesión 3): {info['precision_mejor_val']}%")
    print(f"Precisión prueba final (Sesión 4): {info['precision_prueba_sesion_04']}%")
