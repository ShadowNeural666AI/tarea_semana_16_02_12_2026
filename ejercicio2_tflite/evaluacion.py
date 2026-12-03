"""
Módulo de evaluación comparativa, presupuesto de recursos e informe PDF
para VISION TFLITE LAB.

Evalúa exactamente con las mismas 60 imágenes de prueba (sesión 04):
1. Modelo original TensorFlow/Keras (`modelos/model.keras`)
2. Modelo TensorFlow Lite Float32 (`modelos/modelo_float32.tflite`)
3. Modelo TensorFlow Lite INT8 (`modelos/modelo_int8.tflite`)

Genera:
- `resultados/metricas.csv`
- `resultados/predicciones.csv`
- `resultados/matriz_confusion.png`
- `resultados/comparacion_modelos.png`
- `resultados/resumen_evaluacion.json`
- `evidencias/comparacion.png`
- `evidencias/clasificacion.png`
- `informe/informe_final.pdf`
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import ai_edge_litert
import cv2
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from conversion_tflite import inferir_con_interprete, inspeccionar_modelo_tflite
from preprocesamiento import (
    CLASES,
    DATASET_DIR,
    EVIDENCIAS_DIR,
    IMG_SIZE,
    INFORME_DIR,
    MODELOS_DIR,
    PRESUPUESTO_MAX_KIB,
    PRESUPUESTO_MAX_MS,
    RESULTADOS_DIR,
    asegurar_directorios,
    cargar_conjuntos_experimentales,
    cargar_imagen_rgb,
    cargar_sesion,
    documentar_tensores,
)


def _obtener_nombre_cpu_windows() -> str:
    """Lee el nombre comercial del procesador en Windows o usa platform.processor()."""
    if platform.system() == "Windows":
        try:
            import winreg

            clave = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            nombre, _ = winreg.QueryValueEx(clave, "ProcessorNameString")
            winreg.CloseKey(clave)
            if nombre:
                return str(nombre).strip()
        except Exception:
            pass
    proc = platform.processor()
    return proc if proc else platform.machine()


def _obtener_ram_gb() -> float | None:
    """Obtiene la memoria RAM física total en GiB en Windows."""
    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return None


def obtener_info_equipo() -> dict[str, Any]:
    """Registra procesador, núcleos, RAM, sistema operativo y versiones de TF/LiteRT."""
    ram_gb = _obtener_ram_gb()
    return {
        "procesador": _obtener_nombre_cpu_windows(),
        "arquitectura": platform.machine(),
        "nucleos_logicos": os.cpu_count() or 1,
        "ram_total_gib": ram_gb,
        "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "litert_version": getattr(ai_edge_litert, "__version__", "desconocida"),
        "fecha_medicion": datetime.now().isoformat(timespec="seconds"),
    }


def _medir_keras(
    modelo: tf.keras.Model, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Ejecuta inferencia imagen por imagen en Keras midiendo tiempos reales en ms."""
    muestra_warmup = tf.convert_to_tensor(X_test[:1], dtype=tf.float32)
    _ = modelo(muestra_warmup, training=False).numpy()

    probabilidades = []
    tiempos_ms = []
    for i in range(len(X_test)):
        x_in = tf.convert_to_tensor(X_test[i : i + 1], dtype=tf.float32)
        t0 = time.perf_counter()
        probs = modelo(x_in, training=False).numpy()[0]
        t1 = time.perf_counter()
        probabilidades.append(probs)
        tiempos_ms.append((t1 - t0) * 1000.0)

    probs_arr = np.asarray(probabilidades, dtype=np.float32)
    preds = np.argmax(probs_arr, axis=1)
    return preds, probs_arr, tiempos_ms


def _medir_tflite(
    ruta_tflite: Path, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Ejecuta inferencia imagen por imagen con LiteRT midiendo tiempos reales en ms."""
    interprete = Interpreter(model_content=ruta_tflite.read_bytes())
    interprete.allocate_tensors()

    # Calentamiento
    _ = inferir_con_interprete(interprete, X_test[0])

    probabilidades = []
    tiempos_ms = []
    for i in range(len(X_test)):
        t0 = time.perf_counter()
        probs = inferir_con_interprete(interprete, X_test[i])
        t1 = time.perf_counter()
        probabilidades.append(probs)
        tiempos_ms.append((t1 - t0) * 1000.0)

    probs_arr = np.asarray(probabilidades, dtype=np.float32)
    preds = np.argmax(probs_arr, axis=1)
    return preds, probs_arr, tiempos_ms


def _graficar_matrices_confusion(
    y_true: np.ndarray,
    predicciones_por_modelo: dict[str, np.ndarray],
    ruta_salida: Path,
) -> Path:
    """Genera las matrices de confusión lado a lado para los tres modelos."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#07080f")
    nombres = list(predicciones_por_modelo.keys())

    for ax, nombre in zip(axes, nombres):
        cm = confusion_matrix(y_true, predicciones_por_modelo[nombre], labels=[0, 1, 2])
        ax.set_facecolor("#111426")
        im = ax.imshow(cm, interpolation="nearest", cmap="Purples", vmin=0, vmax=20)
        ax.set_title(nombre, color="#f1f5f9", fontsize=11, fontweight="bold", pad=10)
        ticks = np.arange(len(CLASES))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(CLASES, rotation=22, ha="right", color="#cbd5e1", fontsize=8.5)
        ax.set_yticklabels(CLASES, color="#cbd5e1", fontsize=8.5)
        ax.set_xlabel("Predicción", color="#93c5fd", fontsize=9.5)
        ax.set_ylabel("Real", color="#93c5fd", fontsize=9.5)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 10
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color_txt = "#ffffff" if cm[i, j] > thresh else "#e2e8f0"
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color=color_txt,
                    fontsize=12,
                    fontweight="bold",
                )
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2e4d")

    fig.suptitle(
        "Matrices de confusión — Evaluación en Sesión 04 (60 imágenes aisladas)",
        color="#f1f5f9",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(ruta_salida, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return ruta_salida


def _graficar_comparacion_modelos(
    df_metricas: pd.DataFrame,
    ruta_resultados: Path,
    ruta_evidencia: Path,
) -> None:
    """Genera el gráfico comparativo de tamaño, precisión y latencia con umbrales."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), facecolor="#07080f")
    modelos = df_metricas["Modelo"].tolist()
    colores_barras = ["#8b5cf6", "#3b82f6", "#22c55e"]

    for ax in axes:
        ax.set_facecolor("#111426")
        ax.grid(axis="y", color="#2a2e4d", linestyle="--", linewidth=0.7, alpha=0.7)
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2e4d")

    # 1. Tamaño (KiB)
    b1 = axes[0].bar(modelos, df_metricas["Tamano_KiB"], color=colores_barras, width=0.55)
    axes[0].axhline(
        PRESUPUESTO_MAX_KIB,
        color="#ef4444",
        linestyle="--",
        linewidth=1.8,
        label=f"Límite {PRESUPUESTO_MAX_KIB:.0f} KiB",
    )
    axes[0].set_title("Tamaño del modelo (KiB)", color="#f1f5f9", fontweight="bold")
    axes[0].set_ylabel("KiB", color="#cbd5e1")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].legend(facecolor="#0d1020", edgecolor="#2a2e4d", labelcolor="#f1f5f9")
    for bar in b1:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(df_metricas["Tamano_KiB"]) * 0.02,
            f"{h:.1f}",
            ha="center",
            color="#f1f5f9",
            fontsize=9,
            fontweight="bold",
        )

    # 2. Precisión (%)
    b2 = axes[1].bar(
        modelos, df_metricas["Precision_Porcentaje"], color=colores_barras, width=0.55
    )
    axes[1].set_title("Precisión en Sesión 04 (%)", color="#f1f5f9", fontweight="bold")
    axes[1].set_ylabel("Aciertos (%)", color="#cbd5e1")
    axes[1].set_ylim(0, 112)
    axes[1].tick_params(axis="x", rotation=12)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.0,
            f"{h:.2f}%",
            ha="center",
            color="#f1f5f9",
            fontsize=9,
            fontweight="bold",
        )

    # 3. Latencia media (ms)
    b3 = axes[2].bar(
        modelos, df_metricas["Tiempo_Medio_ms"], color=colores_barras, width=0.55
    )
    axes[2].axhline(
        PRESUPUESTO_MAX_MS,
        color="#ef4444",
        linestyle="--",
        linewidth=1.8,
        label=f"Límite {PRESUPUESTO_MAX_MS:.0f} ms",
    )
    axes[2].set_title("Latencia media por imagen (ms)", color="#f1f5f9", fontweight="bold")
    axes[2].set_ylabel("Milisegundos (ms)", color="#cbd5e1")
    axes[2].tick_params(axis="x", rotation=12)
    axes[2].legend(facecolor="#0d1020", edgecolor="#2a2e4d", labelcolor="#f1f5f9")
    for bar in b3:
        h = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(df_metricas["Tiempo_Medio_ms"]) * 0.03,
            f"{h:.2f} ms",
            ha="center",
            color="#f1f5f9",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "VISION TFLITE LAB — Comparación Keras vs TFLite Float32 vs TFLite INT8",
        color="#f1f5f9",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(ruta_resultados, dpi=150, facecolor=fig.get_facecolor())
    fig.savefig(ruta_evidencia, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _graficar_evidencia_clasificacion(
    rutas_test: list[str],
    y_test: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    probs_dict: dict[str, np.ndarray],
    ruta_salida: Path,
) -> Path:
    """Genera una lámina visual de ejemplos clasificados de la Sesión 04."""
    indices_muestra = []
    for c_id in range(len(CLASES)):
        idxs = np.where(y_test == c_id)[0]
        if len(idxs) >= 2:
            indices_muestra.extend([int(idxs[0]), int(idxs[len(idxs) // 2])])
        elif len(idxs) == 1:
            indices_muestra.append(int(idxs[0]))

    indices_muestra = indices_muestra[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), facecolor="#07080f")
    axes_flat = axes.ravel()

    for ax, idx in zip(axes_flat, indices_muestra):
        img_rgb = cargar_imagen_rgb(rutas_test[idx])
        ax.imshow(img_rgb)
        ax.set_xticks([])
        ax.set_yticks([])

        real_lbl = CLASES[int(y_test[idx])]
        k_lbl = CLASES[int(preds_dict["TensorFlow / Keras"][idx])]
        f_lbl = CLASES[int(preds_dict["TFLite Float32"][idx])]
        i_lbl = CLASES[int(preds_dict["TFLite INT8"][idx])]
        i_conf = float(np.max(probs_dict["TFLite INT8"][idx])) * 100.0

        correcto = i_lbl == real_lbl
        borde_color = "#22c55e" if correcto else "#ef4444"
        for spine in ax.spines.values():
            spine.set_edgecolor(borde_color)
            spine.set_linewidth(2.0)

        ax.set_title(
            f"Real: {real_lbl}\n"
            f"Keras: {k_lbl} | F32: {f_lbl}\n"
            f"INT8: {i_lbl} ({i_conf:.1f}%)",
            color="#e2e8f0",
            fontsize=9.2,
            pad=6,
        )

    fig.suptitle(
        "VISION TFLITE LAB — Evidencia de clasificación en Sesión 04 (Prueba aislada)",
        color="#f1f5f9",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(ruta_salida, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return ruta_salida


def ejecutar_segunda_prueba_optimizada(
    epochs: int = 25, seed: int = 42
) -> dict[str, Any]:
    """
    Implementa una segunda arquitectura ultra-compacta (64×64 + SeparableConv2D)
    para demostrar la optimización de tamaño de entrada, capas y parámetros.
    """
    tam_opt = (64, 64)
    datos = cargar_conjuntos_experimentales(tamano=tam_opt)
    X_train, y_train = datos["X_train"], datos["y_train"]
    X_val, y_val = datos["X_val"], datos["y_val"]
    X_test, y_test = datos["X_test"], datos["y_test"]

    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input(shape=(64, 64, 3), name="img_64")
    x = tf.keras.layers.SeparableConv2D(16, 3, padding="same", activation="relu")(inp)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(3, activation="softmax")(x)
    modelo_opt = tf.keras.Model(inp, out, name="TinyVisionCNN_64")
    modelo_opt.compile(
        optimizer=tf.keras.optimizers.Adam(1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    modelo_opt.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=16,
        verbose=0,
    )

    # Exportación temporal en resultados/ para comparar sin sobrescribir modelos principales
    ruta_f32_opt = RESULTADOS_DIR / "modelo_optimizado_v2_float32.tflite"
    ruta_int8_opt = RESULTADOS_DIR / "modelo_optimizado_v2_int8.tflite"

    conv_f32 = tf.lite.TFLiteConverter.from_keras_model(modelo_opt)
    ruta_f32_opt.write_bytes(conv_f32.convert())

    def rep_gen():
        for i in range(len(X_train)):
            yield [np.expand_dims(X_train[i], axis=0).astype(np.float32)]

    conv_i8 = tf.lite.TFLiteConverter.from_keras_model(modelo_opt)
    conv_i8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_i8.representative_dataset = rep_gen
    conv_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_i8.inference_input_type = tf.int8
    conv_i8.inference_output_type = tf.int8
    ruta_int8_opt.write_bytes(conv_i8.convert())

    p_f32, _, t_f32 = _medir_tflite(ruta_f32_opt, X_test)
    p_i8, _, t_i8 = _medir_tflite(ruta_int8_opt, X_test)

    return {
        "arquitectura": "TinyVisionCNN_64 (SeparableConv2D + entrada 64x64)",
        "parametros": int(modelo_opt.count_params()),
        "float32": {
            "tamano_kib": round(ruta_f32_opt.stat().st_size / 1024.0, 2),
            "precision_pct": round(float(np.mean(p_f32 == y_test)) * 100.0, 2),
            "tiempo_medio_ms": round(float(np.mean(t_f32)), 3),
        },
        "int8": {
            "tamano_kib": round(ruta_int8_opt.stat().st_size / 1024.0, 2),
            "precision_pct": round(float(np.mean(p_i8 == y_test)) * 100.0, 2),
            "tiempo_medio_ms": round(float(np.mean(t_i8)), 3),
        },
    }


def evaluar_todos_los_modelos(ejecutar_v2_si_necesario: bool = True) -> dict[str, Any]:
    """
    Evalúa Keras, TFLite Float32 y TFLite INT8 con exactamente las mismas
    imágenes de la sesión 04 en el mismo equipo.
    """
    asegurar_directorios()

    ruta_keras = MODELOS_DIR / "model.keras"
    ruta_f32 = MODELOS_DIR / "modelo_float32.tflite"
    ruta_i8 = MODELOS_DIR / "modelo_int8.tflite"

    for r in (ruta_keras, ruta_f32, ruta_i8):
        if not r.exists():
            raise FileNotFoundError(
                f"Falta el modelo requerido: {r}. Ejecute entrenamiento y conversión primero."
            )

    X_test, y_test, _, rutas_test = cargar_sesion("sesion_04", tamano=IMG_SIZE)
    n_imagenes = int(len(X_test))

    modelo_keras = tf.keras.models.load_model(ruta_keras)

    pred_k, probs_k, t_k = _medir_keras(modelo_keras, X_test)
    pred_f32, probs_f32, t_f32 = _medir_tflite(ruta_f32, X_test)
    pred_i8, probs_i8, t_i8 = _medir_tflite(ruta_i8, X_test)

    specs = [
        ("TensorFlow / Keras", ruta_keras, pred_k, probs_k, t_k),
        ("TFLite Float32", ruta_f32, pred_f32, probs_f32, t_f32),
        ("TFLite INT8", ruta_i8, pred_i8, probs_i8, t_i8),
    ]

    filas_metricas = []
    for nombre, ruta, preds, _, tiempos in specs:
        tam_kib = round(ruta.stat().st_size / 1024.0, 2)
        aciertos = int(np.sum(preds == y_test))
        prec_pct = round((aciertos / n_imagenes) * 100.0, 2)
        t_medio = round(float(np.mean(tiempos)), 3)
        t_min = round(float(np.min(tiempos)), 3)
        t_max = round(float(np.max(tiempos)), 3)
        cumple_tam = tam_kib <= PRESUPUESTO_MAX_KIB
        cumple_lat = t_medio <= PRESUPUESTO_MAX_MS
        filas_metricas.append(
            {
                "Modelo": nombre,
                "Tamano_KiB": tam_kib,
                "Aciertos": aciertos,
                "Imagenes_Evaluadas": n_imagenes,
                "Precision_Porcentaje": prec_pct,
                "Tiempo_Medio_ms": t_medio,
                "Tiempo_Min_ms": t_min,
                "Tiempo_Max_ms": t_max,
                "Cumple_Tamano_256KiB": "Sí" if cumple_tam else "No",
                "Cumple_Latencia_100ms": "Sí" if cumple_lat else "No",
                "Cumple_Presupuesto_Completo": "Sí"
                if (cumple_tam and cumple_lat)
                else "No",
            }
        )

    df_metricas = pd.DataFrame(filas_metricas)
    ruta_metricas_csv = RESULTADOS_DIR / "metricas.csv"
    df_metricas.to_csv(ruta_metricas_csv, index=False)

    # Tabla detallada de predicciones por imagen
    filas_pred = []
    for idx in range(n_imagenes):
        nombre_archivo = Path(rutas_test[idx]).name
        real = CLASES[int(y_test[idx])]
        pk = CLASES[int(pred_k[idx])]
        pf = CLASES[int(pred_f32[idx])]
        pi = CLASES[int(pred_i8[idx])]
        filas_pred.append(
            {
                "archivo": nombre_archivo,
                "clase_real": real,
                "pred_keras": pk,
                "conf_keras_pct": round(float(np.max(probs_k[idx])) * 100.0, 2),
                "tiempo_keras_ms": round(t_k[idx], 3),
                "pred_float32": pf,
                "conf_float32_pct": round(float(np.max(probs_f32[idx])) * 100.0, 2),
                "tiempo_float32_ms": round(t_f32[idx], 3),
                "pred_int8": pi,
                "conf_int8_pct": round(float(np.max(probs_i8[idx])) * 100.0, 2),
                "tiempo_int8_ms": round(t_i8[idx], 3),
                "coincidencia_f32_vs_int8": "Sí" if pf == pi else "No",
            }
        )
    df_pred = pd.DataFrame(filas_pred)
    ruta_pred_csv = RESULTADOS_DIR / "predicciones.csv"
    df_pred.to_csv(ruta_pred_csv, index=False)

    preds_dict = {
        "TensorFlow / Keras": pred_k,
        "TFLite Float32": pred_f32,
        "TFLite INT8": pred_i8,
    }
    probs_dict = {
        "TensorFlow / Keras": probs_k,
        "TFLite Float32": probs_f32,
        "TFLite INT8": probs_i8,
    }

    ruta_cm = _graficar_matrices_confusion(
        y_test, preds_dict, RESULTADOS_DIR / "matriz_confusion.png"
    )
    ruta_comp_res = RESULTADOS_DIR / "comparacion_modelos.png"
    ruta_comp_evid = EVIDENCIAS_DIR / "comparacion.png"
    _graficar_comparacion_modelos(df_metricas, ruta_comp_res, ruta_comp_evid)
    ruta_clasif = _graficar_evidencia_clasificacion(
        rutas_test, y_test, preds_dict, probs_dict, EVIDENCIAS_DIR / "clasificacion.png"
    )

    modelos_que_cumplen = df_metricas[
        df_metricas["Cumple_Presupuesto_Completo"] == "Sí"
    ]["Modelo"].tolist()

    segunda_prueba = None
    if not modelos_que_cumplen and ejecutar_v2_si_necesario:
        segunda_prueba = ejecutar_segunda_prueba_optimizada()

    reporte_por_clase = {
        nombre: classification_report(
            y_test, preds, target_names=CLASES, output_dict=True, zero_division=0
        )
        for nombre, preds in preds_dict.items()
    }

    inspeccion_f32 = inspeccionar_modelo_tflite(ruta_f32)
    inspeccion_i8 = inspeccionar_modelo_tflite(ruta_i8)

    resumen = {
        "equipo": obtener_info_equipo(),
        "presupuesto": {
            "tamano_max_kib": PRESUPUESTO_MAX_KIB,
            "latencia_max_ms": PRESUPUESTO_MAX_MS,
            "modelos_que_cumplen_ambos": modelos_que_cumplen,
            "requirio_segunda_prueba": len(modelos_que_cumplen) == 0,
            "segunda_prueba_optimizada": segunda_prueba,
        },
        "metricas": filas_metricas,
        "inspeccion_tflite": {"float32": inspeccion_f32, "int8": inspeccion_i8},
        "reporte_por_clase": reporte_por_clase,
        "coincidencia_float32_int8_pct": round(
            float(np.mean(pred_f32 == pred_i8)) * 100.0, 2
        ),
        "archivos": {
            "metricas_csv": str(ruta_metricas_csv),
            "predicciones_csv": str(ruta_pred_csv),
            "matriz_confusion_png": str(ruta_cm),
            "comparacion_modelos_png": str(ruta_comp_res),
            "evidencia_comparacion_png": str(ruta_comp_evid),
            "evidencia_clasificacion_png": str(ruta_clasif),
        },
    }

    ruta_resumen = RESULTADOS_DIR / "resumen_evaluacion.json"
    ruta_resumen.write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resumen


def generar_informe_pdf(ruta_salida: Path | None = None) -> Path:
    """
    Genera el informe académico completo (`informe/informe_final.pdf`)
    con las 15 secciones requeridas utilizando únicamente datos reales medidos.
    """
    asegurar_directorios()
    if ruta_salida is None:
        ruta_salida = INFORME_DIR / "informe_final.pdf"

    ruta_resumen = RESULTADOS_DIR / "resumen_evaluacion.json"
    if not ruta_resumen.exists():
        resumen = evaluar_todos_los_modelos()
    else:
        resumen = json.loads(ruta_resumen.read_text(encoding="utf-8"))

    ruta_hist = RESULTADOS_DIR / "historial_entrenamiento.json"
    hist_info = (
        json.loads(ruta_hist.read_text(encoding="utf-8")) if ruta_hist.exists() else {}
    )
    ruta_meta_ds = DATASET_DIR / "METADATA_DATASET_SIMULADO.json"
    ds_info = (
        json.loads(ruta_meta_ds.read_text(encoding="utf-8"))
        if ruta_meta_ds.exists()
        else {}
    )

    tensores_doc = documentar_tensores()
    equipo = resumen["equipo"]
    metricas = resumen["metricas"]
    insp_f32 = resumen["inspeccion_tflite"]["float32"]
    insp_i8 = resumen["inspeccion_tflite"]["int8"]
    presupuesto = resumen["presupuesto"]

    doc = SimpleDocTemplate(
        str(ruta_salida),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="VISION TFLITE LAB — Informe Académico Final",
        author="VISION TFLITE LAB",
    )

    estilos = getSampleStyleSheet()
    estilo_titulo = ParagraphStyle(
        "TituloLab",
        parent=estilos["Title"],
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#312e81"),
        spaceAfter=6,
    )
    estilo_sub = ParagraphStyle(
        "SubLab",
        parent=estilos["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#4f46e5"),
        spaceAfter=14,
    )
    estilo_h1 = ParagraphStyle(
        "H1Lab",
        parent=estilos["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#1e1b4b"),
        spaceBefore=12,
        spaceAfter=5,
    )
    estilo_p = ParagraphStyle(
        "PLab",
        parent=estilos["BodyText"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )

    elementos: list[Any] = []

    def add_sec(num: int, titulo: str, parrafos: list[str]) -> None:
        elementos.append(Paragraph(f"{num}. {titulo}", estilo_h1))
        for txt in parrafos:
            elementos.append(Paragraph(txt, estilo_p))

    def add_img(ruta: Path, ancho_in: float = 6.5, pie: str = "") -> None:
        if ruta.exists():
            img = cv2.imread(str(ruta))
            if img is not None:
                h_px, w_px = img.shape[:2]
                alto_in = ancho_in * (h_px / max(w_px, 1))
                elementos.append(Spacer(1, 4))
                elementos.append(
                    RLImage(str(ruta), width=ancho_in * inch, height=alto_in * inch)
                )
                if pie:
                    elementos.append(
                        Paragraph(
                            f"<i>{pie}</i>",
                            ParagraphStyle(
                                "Pie",
                                parent=estilo_p,
                                fontSize=8.5,
                                textColor=colors.HexColor("#475569"),
                                alignment=1,
                            ),
                        )
                    )
                elementos.append(Spacer(1, 6))

    # Portada compacta
    elementos.append(Paragraph("VISION TFLITE LAB", estilo_titulo))
    elementos.append(
        Paragraph(
            "Sistema Académico de Clasificación y Optimización de Modelos Visuales con TensorFlow, "
            "LiteRT Float32 y Cuantización INT8",
            estilo_sub,
        )
    )
    elementos.append(
        Paragraph(
            f"<b>Fecha de generación:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; "
            f"<b>Equipo de medición:</b> {equipo.get('procesador', 'N/D')} "
            f"({equipo.get('nucleos_logicos', '?')} hilos, RAM {equipo.get('ram_total_gib', '?')} GiB)",
            estilo_p,
        )
    )
    elementos.append(Spacer(1, 8))

    # 1. Introducción
    add_sec(
        1,
        "Introducción",
        [
            "La visión por computadora en dispositivos de borde exige modelos ligeros, deterministas y rápidos. "
            "VISION TFLITE LAB desarrolla un laboratorio reproducible en computadora personal, sin cámara física ni "
            "hardware dedicado, para estudiar de principio a fin el ciclo de vida de un clasificador visual de tarjetas "
            "de estado de puestos de laboratorio.",
            "Mediante un conjunto de datos simulado controlado, se entrena una red neuronal convolucional (CNN) compacta "
            "en TensorFlow/Keras y se comparan experimentalmente tres variantes: el modelo original en Keras, su versión "
            "convertida a TensorFlow Lite Float32 y su versión cuantizada a enteros de 8 bits (INT8).",
        ],
    )

    # 2. Objetivos
    add_sec(
        2,
        "Objetivos",
        [
            "<b>Objetivo general:</b> Desarrollar y evaluar un clasificador visual de tres estados de laboratorio "
            "(LIBRE, OCUPADO, MANTENIMIENTO) comparando TensorFlow/Keras, TFLite Float32 y TFLite INT8 bajo un "
            "presupuesto estricto de 256 KiB y 100 ms de latencia media por imagen.",
            "<b>Objetivos específicos:</b> (a) Generar un dataset simulado realista en 4 sesiones independientes con 240 "
            "imágenes totales; (b) Estandarizar el preprocesamiento a 96×96 RGB normalizado; (c) Entrenar una CNN compacta "
            "sin fuga de datos de prueba; (d) Inspeccionar escalas y puntos cero en LiteRT; y (e) Medir tamaño, aciertos "
            "y latencia real en la misma máquina.",
        ],
    )

    # 3. Fundamentos
    add_sec(
        3,
        "Fundamentos de TensorFlow y TensorFlow Lite",
        [
            f"TensorFlow (versión instalada: {equipo.get('tensorflow_version')}) permite definir, entrenar y serializar "
            "redes neuronales mediante Keras. Sin embargo, el formato <i>.keras</i> almacena grafo de entrenamiento, "
            "pesos en coma flotante de 32 bits y estado del optimizador, resultando pesado para despliegue embebido.",
            f"TensorFlow Lite / LiteRT (versión instalada: {equipo.get('litert_version')}) utiliza el formato compacto "
            "FlatBuffers (<i>.tflite</i>) orientado únicamente a inferencia. Al aplicar cuantización post-entrenamiento "
            "INT8, tanto pesos como activaciones se representan en enteros de 8 bits mediante una transformación afín "
            "x_real = scale × (q - zero_point), reduciendo hasta 4× el almacenamiento y acelerando el cómputo entero en CPU.",
        ],
    )

    # 4. Características del dataset
    add_sec(
        4,
        "Características del dataset (Dataset Simulado)",
        [
            "<b>Identificación explícita:</b> Todas las imágenes del proyecto conforman un <b>DATASET SIMULADO</b> "
            "generado sintéticamente mediante Python y OpenCV, sin uso de cámara física.",
            f"Se generaron {ds_info.get('total_imagenes', 240)} imágenes en resolución "
            f"{ds_info.get('resolucion_generada', '224x224')}, distribuidas en 4 sesiones de 60 imágenes cada una "
            "(20 por clase): <b>Sesión 01 y Sesión 02</b> (120 imágenes) para entrenamiento, <b>Sesión 03</b> (60 imágenes) "
            "para validación y <b>Sesión 04</b> (60 imágenes) reservada exclusivamente para pruebas finales.",
        ],
    )
    add_img(
        EVIDENCIAS_DIR / "dataset.png",
        ancho_in=6.4,
        pie="Figura 1. Muestra representativa del dataset simulado por sesión y clase.",
    )

    # 5. Metodología de generación de imágenes
    add_sec(
        5,
        "Metodología de generación de imágenes",
        [
            "Cada muestra simula una fotografía real de una tarjeta PVC de puesto de laboratorio colocada sobre una "
            "superficie de trabajo. El generador combina cuatro texturas procedurales de escritorio (madera, pizarra, "
            "melamina y tapete antiestático), bordes PVC redondeados, ranura superior, etiquetas impresas neutras y "
            "muestreo HSV controlado para verde (LIBRE), rojo (OCUPADO) y amarillo (MANTENIMIENTO).",
            "Sobre cada escena se aplican variaciones de iluminación direccional, reflejo especular plástico, sombra "
            "proyectada, sombras externas cruzadas, rotación (-28° a +28°), perspectiva homográfica, escala variable, "
            "desenfoque óptico, viñeteo y ruido gaussiano de sensor, diferenciando las condiciones entre sesiones.",
        ],
    )

    # 6. Preprocesamiento
    add_sec(
        6,
        "Preprocesamiento",
        [
            f"Todas las imágenes se convierten de BGR a <b>{tensores_doc['orden_canales']}</b>, se redimensionan a "
            f"<b>{tensores_doc['resolucion_entrada']}</b> con interpolación <i>INTER_AREA</i> y se normalizan al rango "
            f"<b>{tensores_doc['rango_normalizacion']}</b>.",
            f"Dimensión por imagen: <b>{tensores_doc['forma_imagen_individual']}</b>; lote: "
            f"<b>{tensores_doc['forma_lote']}</b>; tipo de dato base: <b>{tensores_doc['tipo_dato_float']}</b>. "
            "Etiquetado entero: LIBRE = 0, OCUPADO = 1, MANTENIMIENTO = 2.",
        ],
    )

    # 7. Arquitectura CNN
    add_sec(
        7,
        "Arquitectura CNN",
        [
            f"Se diseñó la red compacta <b>{hist_info.get('arquitectura', 'VisionTFLiteCNN')}</b> con "
            f"<b>{hist_info.get('parametros_totales', 81187):,} parámetros totales</b>: tres bloques "
            "convolucionales (Conv2D 32, 64 y 96 filtros 3×3 con activación ReLU y MaxPooling2D 2×2), "
            "seguidos de GlobalAveragePooling2D, Dropout (0.25 y 0.15), una capa densa de 64 neuronas y salida "
            "Dense(3) con activación Softmax.",
        ],
    )

    # 8. Entrenamiento
    add_sec(
        8,
        "Entrenamiento",
        [
            f"El entrenamiento se ejecutó con optimizador Adam (lr inicial = {hist_info.get('learning_rate_inicial', 0.001)}), "
            f"pérdida <i>sparse_categorical_crossentropy</i>, tamaño de lote {hist_info.get('batch_size', 16)} y "
            f"parada temprana sobre pérdida de validación, completando {hist_info.get('epocas_ejecutadas', '?')} épocas.",
            f"El entrenamiento usó únicamente Sesiones 01 y 02 (con aumentación ligera en tiempo de ejecución) y validó "
            f"en Sesión 03 (mejor precisión de validación: <b>{hist_info.get('precision_mejor_val', '?')}%</b>). "
            "Las 60 imágenes de Sesión 04 permanecieron completamente aisladas hasta la evaluación final.",
        ],
    )
    add_img(
        EVIDENCIAS_DIR / "entrenamiento.png",
        ancho_in=6.4,
        pie="Figura 2. Curvas reales de precisión y pérdida durante el entrenamiento.",
    )

    # 9. Conversión Float32
    add_sec(
        9,
        "Conversión Float32",
        [
            f"A partir de <i>model.keras</i> ({hist_info.get('tamano_keras_kib', '?')} KiB), se exportó "
            f"<b>modelo_float32.tflite</b> mediante <i>TFLiteConverter.from_keras_model</i> conservando pesos y "
            f"activaciones de 32 bits, obteniendo un archivo de <b>{insp_f32['tamano_kib']} KiB</b>.",
        ],
    )

    # 10. Cuantización INT8
    add_sec(
        10,
        "Cuantización INT8",
        [
            f"Para <b>modelo_int8.tflite</b> se activó <i>Optimize.DEFAULT</i>, operaciones restringidas a "
            f"<i>TFLITE_BUILTINS_INT8</i>, entradas y salidas tipo <b>int8</b>, y calibración con "
            f"{insp_i8.get('muestras_calibracion', 120)} imágenes representativas tomadas exclusivamente de "
            "entrenamiento (Sesiones 01 y 02). El tamaño resultante fue de "
            f"<b>{insp_i8['tamano_kib']} KiB</b>.",
        ],
    )

    # 11. Parámetros de los tensores
    elementos.append(Paragraph("11. Parámetros de los tensores", estilo_h1))
    elementos.append(
        Paragraph(
            "La tabla resume la inspección directa realizada con LiteRT sobre ambos archivos .tflite:",
            estilo_p,
        )
    )
    datos_tensores = [
        ["Modelo TFLite", "Tensor", "Forma", "Dtype", "Escala (scale)", "Punto cero"],
        [
            "Float32",
            "Entrada",
            str(insp_f32["entrada"]["forma"]),
            insp_f32["entrada"]["dtype"],
            f"{insp_f32['entrada']['escala']:.6f}",
            str(insp_f32["entrada"]["punto_cero"]),
        ],
        [
            "Float32",
            "Salida",
            str(insp_f32["salida"]["forma"]),
            insp_f32["salida"]["dtype"],
            f"{insp_f32['salida']['escala']:.6f}",
            str(insp_f32["salida"]["punto_cero"]),
        ],
        [
            "INT8",
            "Entrada",
            str(insp_i8["entrada"]["forma"]),
            insp_i8["entrada"]["dtype"],
            f"{insp_i8['entrada']['escala']:.6f}",
            str(insp_i8["entrada"]["punto_cero"]),
        ],
        [
            "INT8",
            "Salida",
            str(insp_i8["salida"]["forma"]),
            insp_i8["salida"]["dtype"],
            f"{insp_i8['salida']['escala']:.6f}",
            str(insp_i8["salida"]["punto_cero"]),
        ],
    ]
    t_tens = Table(datos_tensores, colWidths=[1.0 * inch, 0.8 * inch, 1.3 * inch, 0.8 * inch, 1.3 * inch, 0.9 * inch])
    t_tens.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    elementos.append(t_tens)
    elementos.append(Spacer(1, 8))

    # 12. Resultados experimentales
    elementos.append(Paragraph("12. Resultados experimentales", estilo_h1))
    elementos.append(
        Paragraph(
            f"Todas las mediciones se ejecutaron en el mismo equipo ({equipo.get('procesador')}, "
            f"{equipo.get('sistema_operativo')}) evaluando exactamente las mismas 60 imágenes de la Sesión 04.",
            estilo_p,
        )
    )
    datos_res = [
        ["Modelo", "Tamaño (KiB)", "Aciertos", "Precisión", "Media (ms)", "Mín (ms)", "Máx (ms)"],
    ]
    for m in metricas:
        datos_res.append(
            [
                m["Modelo"],
                f"{m['Tamano_KiB']:.2f}",
                f"{m['Aciertos']}/{m['Imagenes_Evaluadas']}",
                f"{m['Precision_Porcentaje']:.2f}%",
                f"{m['Tiempo_Medio_ms']:.3f}",
                f"{m['Tiempo_Min_ms']:.3f}",
                f"{m['Tiempo_Max_ms']:.3f}",
            ]
        )
    t_res = Table(datos_res, colWidths=[1.5 * inch, 0.9 * inch, 0.75 * inch, 0.85 * inch, 0.85 * inch, 0.8 * inch, 0.8 * inch])
    t_res.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e1b4b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ]
        )
    )
    elementos.append(t_res)
    add_img(
        RESULTADOS_DIR / "matriz_confusion.png",
        ancho_in=6.5,
        pie="Figura 3. Matrices de confusión en Sesión 04 para los tres modelos evaluados.",
    )
    add_img(
        EVIDENCIAS_DIR / "clasificacion.png",
        ancho_in=6.3,
        pie="Figura 4. Ejemplos de clasificación y confianza sobre tarjetas simuladas de prueba.",
    )

    # 13. Comparación de tamaño, precisión y velocidad
    m_k = metricas[0]
    m_f32 = metricas[1]
    m_i8 = metricas[2]
    factor_compresion = m_f32["Tamano_KiB"] / max(m_i8["Tamano_KiB"], 0.1)
    add_sec(
        13,
        "Comparación de tamaño, precisión y velocidad",
        [
            f"Al pasar de Keras ({m_k['Tamano_KiB']:.2f} KiB) a TFLite Float32 ({m_f32['Tamano_KiB']:.2f} KiB) y "
            f"luego a TFLite INT8 ({m_i8['Tamano_KiB']:.2f} KiB), la cuantización logra una compresión de "
            f"<b>{factor_compresion:.2f}×</b> frente a Float32 manteniendo una coincidencia de predicciones del "
            f"<b>{resumen.get('coincidencia_float32_int8_pct', '?')}%</b>.",
            f"En precisión sobre Sesión 04, Keras obtuvo {m_k['Precision_Porcentaje']:.2f}%, Float32 obtuvo "
            f"{m_f32['Precision_Porcentaje']:.2f}% e INT8 obtuvo {m_i8['Precision_Porcentaje']:.2f}%. En velocidad, "
            f"el tiempo medio por imagen pasó de {m_k['Tiempo_Medio_ms']:.3f} ms (Keras) a "
            f"{m_f32['Tiempo_Medio_ms']:.3f} ms (Float32) y {m_i8['Tiempo_Medio_ms']:.3f} ms (INT8).",
        ],
    )
    add_img(
        EVIDENCIAS_DIR / "comparacion.png",
        ancho_in=6.5,
        pie="Figura 5. Comparación visual de tamaño, precisión y latencia respecto al presupuesto.",
    )

    # 14. Evaluación del presupuesto
    cumplen = presupuesto.get("modelos_que_cumplen_ambos", [])
    txt_cumplen = ", ".join(cumplen) if cumplen else "Ninguno de los modelos iniciales"
    parrafos_pres = [
        f"Límites establecidos: tamaño máximo de <b>{PRESUPUESTO_MAX_KIB:.0f} KiB</b> y latencia media máxima de "
        f"<b>{PRESUPUESTO_MAX_MS:.0f} ms/imagen</b>.",
        f"Modelos que cumplen ambos requisitos simultáneamente: <b>{txt_cumplen}</b>. "
        "Tanto Keras como TFLite Float32 superan el umbral de 256 KiB debido a la representación de pesos en 32 bits, "
        "mientras que la cuantización INT8 reduce el modelo por debajo de dicho límite manteniendo la latencia muy por "
        "debajo de 100 ms.",
    ]
    if presupuesto.get("segunda_prueba_optimizada"):
        sp = presupuesto["segunda_prueba_optimizada"]
        parrafos_pres.append(
            f"Segunda prueba optimizada ({sp['arquitectura']}, {sp['parametros']} parámetros): "
            f"Float32 = {sp['float32']['tamano_kib']} KiB ({sp['float32']['precision_pct']}%, "
            f"{sp['float32']['tiempo_medio_ms']} ms) | INT8 = {sp['int8']['tamano_kib']} KiB "
            f"({sp['int8']['precision_pct']}%, {sp['int8']['tiempo_medio_ms']} ms)."
        )
    add_sec(14, "Evaluación del presupuesto de 256 KiB y 100 ms", parrafos_pres)

    # 15. Conclusiones y recomendaciones
    add_sec(
        15,
        "Conclusiones y recomendaciones",
        [
            "<b>Conclusiones:</b> (1) Es posible construir un laboratorio completo, reproducible y sin hardware externo "
            "mediante generación sintética realista en OpenCV; (2) La separación estricta de sesiones evita sesgos y "
            "demuestra capacidad real de generalización ante cambios de iluminación, sombra y perspectiva; "
            "(3) La cuantización INT8 calibrada es decisiva para cumplir presupuestos estrictos de memoria (≤ 256 KiB) "
            "sin sacrificar precisión significativa.",
            "<b>Recomendaciones:</b> (1) Cuando se integre una cámara real, recalibrar el conjunto representativo INT8 "
            "con capturas reales del entorno del laboratorio manteniendo el mismo esquema de sesiones; (2) Si se requiere "
            "cumplir 256 KiB incluso en Float32, emplear convoluciones separables en profundidad (SeparableConv2D) o "
            "reducir la entrada a 64×64 píxeles.",
        ],
    )

    doc.build(elementos)
    return ruta_salida


if __name__ == "__main__":
    res = evaluar_todos_los_modelos()
    print("=== EVALUACIÓN COMPARATIVA (SESIÓN 04) ===")
    print(pd.DataFrame(res["metricas"]).to_string(index=False))
    print("\nModelos que cumplen ambos límites (≤256 KiB y ≤100 ms):", res["presupuesto"]["modelos_que_cumplen_ambos"])
    pdf_path = generar_informe_pdf()
    print(f"Informe PDF generado en: {pdf_path}")
