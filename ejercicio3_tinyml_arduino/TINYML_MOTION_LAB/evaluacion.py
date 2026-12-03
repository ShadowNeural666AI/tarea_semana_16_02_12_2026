"""Evaluación experimental en computadora sobre la Sesión 3 reservada para prueba.

Genera:
- resultados/predicciones.csv
- resultados/matriz_confusion.png
- resultados/metricas.txt
- evidencias/predicciones.png

Nota: Los tiempos medidos corresponden a la CPU de la computadora de desarrollo,
NO al microcontrolador Arduino Nano 33 BLE Sense Rev2.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from entrenamiento import CLASES, CSV_PATH, cargar_sesion


BASE_DIR = Path(__file__).resolve().parent
TFLITE_PATH = BASE_DIR / "modelo.tflite"
RESULTADOS_DIR = BASE_DIR / "resultados"
EVIDENCIAS_DIR = BASE_DIR / "evidencias"


def _obtener_info_equipo() -> str:
    proc = platform.processor() or platform.machine()
    return f"{platform.system()} {platform.release()} ({platform.machine()}) | CPU: {proc} | Python {platform.python_version()}"


def evaluar() -> dict:
    """Evalúa el modelo INT8 sobre Sesión 3, mide latencia en PC y guarda reportes."""
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCIAS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    x_test, y_test, wids_test = cargar_sesion(df, 3)

    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_scale, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_scale, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])

    def _quant(x_f: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x_f / in_scale + in_zp), -128, 127).astype(np.int8)

    # Warmup
    for i in range(5):
        interpreter.set_tensor(in_det["index"], _quant(x_test[i : i + 1]))
        interpreter.invoke()

    latencias_ms = []
    preds = []
    probs_list = []
    reps = 15

    for r in range(reps):
        for i in range(len(x_test)):
            q_in = _quant(x_test[i : i + 1])
            t0 = time.perf_counter()
            interpreter.set_tensor(in_det["index"], q_in)
            interpreter.invoke()
            q_out = interpreter.get_tensor(out_det["index"])[0]
            t1 = time.perf_counter()
            latencias_ms.append((t1 - t0) * 1000.0)
            if r == 0:
                probs = (q_out.astype(np.float32) - out_zp) * out_scale
                s = float(np.sum(probs))
                if s > 0:
                    probs = probs / s
                probs_list.append(probs)
                preds.append(int(np.argmax(probs)))

    preds_arr = np.asarray(preds, dtype=np.int32)
    probs_arr = np.asarray(probs_list, dtype=np.float32)

    # Guardar predicciones.csv
    filas = []
    for i in range(len(x_test)):
        filas.append(
            {
                "id_ventana": wids_test[i],
                "sesion": 3,
                "origen_datos": "SIMULADO",
                "clase_real": CLASES[int(y_test[i])],
                "clase_predicha": CLASES[int(preds_arr[i])],
                "prob_reposo_horizontal": round(float(probs_arr[i, 0]), 4),
                "prob_inclinacion_sostenida": round(float(probs_arr[i, 1]), 4),
                "prob_oscilacion": round(float(probs_arr[i, 2]), 4),
                "acierto": int(preds_arr[i] == y_test[i]),
                "latencia_pc_ms": round(float(latencias_ms[i]), 4),
            }
        )
    df_pred = pd.DataFrame(filas)
    df_pred.to_csv(RESULTADOS_DIR / "predicciones.csv", index=False, encoding="utf-8")

    # Métricas y matriz de confusión
    acc_global = 100.0 * float(np.mean(preds_arr == y_test))
    cm = confusion_matrix(y_test, preds_arr, labels=[0, 1, 2])
    rep_dict = classification_report(
        y_test,
        preds_arr,
        labels=[0, 1, 2],
        target_names=CLASES,
        output_dict=True,
        zero_division=0,
    )
    rep_text = classification_report(
        y_test,
        preds_arr,
        labels=[0, 1, 2],
        target_names=CLASES,
        digits=4,
        zero_division=0,
    )

    equipo = _obtener_info_equipo()
    lat_mean = float(np.mean(latencias_ms))
    lat_med = float(np.median(latencias_ms))
    lat_p95 = float(np.percentile(latencias_ms, 95))

    metricas_txt = (
        "====================================================================\n"
        "EVALUACION EXPERIMENTAL - TINYML MOTION LAB (DATOS SIMULADOS)\n"
        "====================================================================\n"
        f"Equipo de medicion (PC): {equipo}\n"
        "ADVERTENCIA: Los tiempos de inferencia corresponden a la CPU de esta\n"
        "computadora (interprete TFLite XNNPACK) y NO al microcontrolador nRF52840.\n\n"
        f"Conjunto evaluado: Sesion 3 reservada ({len(x_test)} ventanas = 30 por clase)\n"
        f"Exactitud global: {acc_global:.2f}% ({int(np.sum(preds_arr == y_test))}/{len(x_test)})\n"
        f"Latencia media por ventana (PC): {lat_mean:.4f} ms\n"
        f"Latencia mediana por ventana (PC): {lat_med:.4f} ms\n"
        f"Latencia p95 por ventana (PC): {lat_p95:.4f} ms\n\n"
        "Informe de clasificacion por clase:\n"
        f"{rep_text}\n"
        "Matriz de confusion (filas = real, columnas = predicha):\n"
        f"{cm}\n"
    )
    (RESULTADOS_DIR / "metricas.txt").write_text(metricas_txt, encoding="utf-8")

    # Gráfico de matriz de confusión (estilo oscuro tecnológico)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=170)
    fig.patch.set_facecolor("#0a0d14")
    ax.set_facecolor("#101522")
    im = ax.imshow(cm, cmap="PuBu")
    ax.set_xticks(np.arange(len(CLASES)))
    ax.set_yticks(np.arange(len(CLASES)))
    etiquetas_cortas = ["REPOSO\nHORIZONTAL", "INCLINACIÓN\nSOSTENIDA", "OSCILACIÓN"]
    ax.set_xticklabels(etiquetas_cortas, fontsize=9, color="#e2e8f0")
    ax.set_yticklabels(etiquetas_cortas, fontsize=9, color="#e2e8f0")
    ax.set_xlabel("Predicción del modelo TFLite INT8", color="#93c5fd", fontsize=10)
    ax.set_ylabel("Etiqueta real (Sesión 3 simulada)", color="#c4b5fd", fontsize=10)
    ax.set_title(f"Matriz de Confusión · Exactitud Global: {acc_global:.2f}%", color="#f8fafc", fontsize=11.5, fontweight="bold")

    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            val = cm[i, j]
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="#f8fafc" if val > cm.max() * 0.55 else "#090d16",
                fontsize=13,
                fontweight="bold",
            )
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.tight_layout()
    plt.savefig(RESULTADOS_DIR / "matriz_confusion.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Evidencia visual de predicciones sobre 3 ejemplos de Sesión 3
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), dpi=160)
    fig.patch.set_facecolor("#0a0d14")
    t_eje = np.arange(100) * 0.02
    for col_idx, cls_id in enumerate(range(len(CLASES))):
        idx_sample = int(np.where(y_test == cls_id)[0][0])
        sig = x_test[idx_sample].reshape(100, 3)
        p = probs_arr[idx_sample]
        pred_name = CLASES[int(preds_arr[idx_sample])]
        ax = axes[col_idx]
        ax.set_facecolor("#101522")
        ax.plot(t_eje, sig[:, 0], color="#38bdf8", lw=1.6, label="Eje X")
        ax.plot(t_eje, sig[:, 1], color="#a78bfa", lw=1.6, label="Eje Y")
        ax.plot(t_eje, sig[:, 2], color="#22d3ee", lw=1.6, label="Eje Z")
        ax.set_ylim(-2.1, 2.1)
        ax.set_xlabel("Tiempo (s)", color="#94a3b8", fontsize=8.5)
        if col_idx == 0:
            ax.set_ylabel("Aceleración (g)", color="#94a3b8", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(alpha=0.2, color="#475569")
        ax.set_title(
            f"Real: {CLASES[cls_id]}\nPred: {pred_name} ({np.max(p)*100:.1f}%)",
            color="#f8fafc",
            fontsize=9.2,
            fontweight="bold",
        )
        if col_idx == 2:
            ax.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155")

    plt.suptitle(
        "Evidencia de Predicciones TFLite INT8 (Sesión 3 · Datos Simulados 50 Hz / 2 s)",
        color="#38bdf8",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(EVIDENCIAS_DIR / "predicciones.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    plt.style.use("default")

    resumen = {
        "equipo_medicion": equipo,
        "ventanas_prueba": int(len(x_test)),
        "exactitud_global_pct": round(acc_global, 2),
        "latencia_media_pc_ms": round(lat_mean, 4),
        "latencia_mediana_pc_ms": round(lat_med, 4),
        "latencia_p95_pc_ms": round(lat_p95, 4),
        "matriz_confusion": cm.tolist(),
        "reporte_clases": {
            c: {
                "precision": round(float(rep_dict[c]["precision"]), 4),
                "recall": round(float(rep_dict[c]["recall"]), 4),
                "f1_score": round(float(rep_dict[c]["f1-score"]), 4),
                "support": int(rep_dict[c]["support"]),
            }
            for c in CLASES
        },
    }
    (RESULTADOS_DIR / "evaluacion_resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Evaluación completada: {acc_global:.2f}% | Latencia media PC: {lat_mean:.4f} ms")
    print(f"[OK] Guardados: predicciones.csv, metricas.txt, matriz_confusion.png, evidencias/predicciones.png")
    return resumen


if __name__ == "__main__":
    evaluar()
