"""Simulador de acelerómetro triaxial (X, Y, Z) y clasificador TinyML para EDGE-02.

Si TensorFlow Lite está disponible en el entorno de ejecución, utiliza el modelo
cuantizado INT8 entrenado en el ejercicio anterior (modelo_tinyml/modelo.tflite).
En caso contrario, utiliza una simulación temporal claramente identificada como
SIMULACION_TEMPORAL_HEURISTICA basada en desviación estándar y ángulo de inclinación.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
MODELO_TFLITE_LOCAL = Path(__file__).resolve().parent / "modelo_tinyml" / "modelo.tflite"
MODELO_TFLITE_EJ3 = (
    BASE_DIR.parent.parent / "ejercicio3_tinyml_arduino" / "TINYML_MOTION_LAB" / "modelo.tflite"
)

CLASES = [
    "REPOSO HORIZONTAL",
    "INCLINACIÓN SOSTENIDA",
    "OSCILACIÓN",
]

FS_HZ = 50
MUESTRAS_POR_VENTANA = 100
DT_S = 1.0 / FS_HZ


def localizar_modelo_tflite() -> Optional[Path]:
    """Devuelve la ruta al modelo .tflite entrenado en el ejercicio anterior si existe."""
    for ruta in (MODELO_TFLITE_LOCAL, MODELO_TFLITE_EJ3):
        if ruta.exists():
            return ruta
    return None


def generar_ventana_acelerometro(
    clase_objetivo: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, str]:
    """Simula una ventana (100, 3) en unidades de gravedad (g) para X, Y y Z."""
    gen = rng or np.random.default_rng()
    clase = clase_objetivo if clase_objetivo in CLASES else str(gen.choice(CLASES))
    t = np.arange(MUESTRAS_POR_VENTANA, dtype=np.float32) * DT_S
    bias = gen.normal(0.0, 0.012, size=3).astype(np.float32)

    if clase == "REPOSO HORIZONTAL":
        theta = np.deg2rad(gen.uniform(0.0, 3.5))
        phi = gen.uniform(0.0, 2.0 * np.pi)
        base = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            dtype=np.float32,
        )
        senal = np.tile(base, (MUESTRAS_POR_VENTANA, 1))
        senal += gen.normal(0.0, 0.018, size=senal.shape).astype(np.float32)

    elif clase == "INCLINACIÓN SOSTENIDA":
        theta = np.deg2rad(gen.uniform(24.0, 74.0))
        phi = gen.uniform(0.0, 2.0 * np.pi)
        base = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            dtype=np.float32,
        )
        deriva = 0.018 * np.sin(2.0 * np.pi * 0.22 * t + gen.uniform(0.0, 2.0 * np.pi))[:, None]
        senal = np.tile(base, (MUESTRAS_POR_VENTANA, 1)) + deriva * np.array([0.5, 0.5, -0.3], dtype=np.float32)
        senal += gen.normal(0.0, 0.022, size=senal.shape).astype(np.float32)

    else:
        freq = gen.uniform(1.1, 3.6)
        amp_x = gen.uniform(0.28, 0.78) * gen.choice([-1.0, 1.0])
        amp_y = gen.uniform(0.22, 0.68) * gen.choice([-1.0, 1.0])
        amp_z = gen.uniform(0.12, 0.40)
        ph1 = gen.uniform(0.0, 2.0 * np.pi)
        ph2 = gen.uniform(0.0, 2.0 * np.pi)
        tilt = np.deg2rad(gen.uniform(0.0, 15.0))

        ax = (
            np.sin(tilt) * 0.45
            + amp_x * np.sin(2.0 * np.pi * freq * t + ph1)
            + 0.12 * amp_x * np.sin(4.0 * np.pi * freq * t)
        )
        ay = amp_y * np.sin(2.0 * np.pi * freq * t + ph2)
        az = np.cos(tilt) + amp_z * np.cos(2.0 * np.pi * freq * t + 0.5 * ph1)
        senal = np.stack([ax, ay, az], axis=1).astype(np.float32)
        senal += gen.normal(0.0, 0.028, size=senal.shape).astype(np.float32)

    senal = np.clip(senal + bias[None, :], -2.0, 2.0)
    return senal, clase


class ClasificadorMovimientoEdge:
    """Clasifica ventanas triaxiales localmente en EDGE-02 usando TFLite INT8 o respaldo temporal."""

    def __init__(self) -> None:
        self._interpreter = None
        self._in_det = None
        self._out_det = None
        self.modo = "SIMULACION_TEMPORAL_HEURISTICA"
        self.modelo_path: Optional[Path] = localizar_modelo_tflite()
        self._intentar_cargar_tflite()

    def _intentar_cargar_tflite(self) -> None:
        if self.modelo_path is None:
            return
        try:
            import tensorflow as tf  # type: ignore

            interp = tf.lite.Interpreter(model_path=str(self.modelo_path))
            interp.allocate_tensors()
            self._in_det = interp.get_input_details()[0]
            self._out_det = interp.get_output_details()[0]
            self._interpreter = interp
            self.modo = "TFLITE_INT8_EJERCICIO_ANTERIOR"
        except Exception:
            self._interpreter = None
            self.modo = "SIMULACION_TEMPORAL_HEURISTICA"

    def clasificar_ventana(self, ventana_xyz: np.ndarray) -> dict[str, Any]:
        """Ejecuta la inferencia local sobre una ventana (100, 3) y devuelve clase y probabilidades."""
        arr = np.asarray(ventana_xyz, dtype=np.float32)
        if arr.shape != (MUESTRAS_POR_VENTANA, 3):
            raise ValueError(f"Forma esperada ({MUESTRAS_POR_VENTANA}, 3), recibida {arr.shape}")

        if self._interpreter is not None and self._in_det is not None and self._out_det is not None:
            in_scale, in_zp = float(self._in_det["quantization"][0]), int(self._in_det["quantization"][1])
            out_scale, out_zp = float(self._out_det["quantization"][0]), int(self._out_det["quantization"][1])
            x_in = arr.reshape(1, MUESTRAS_POR_VENTANA, 1, 3)
            q_in = np.clip(np.round(x_in / in_scale + in_zp), -128, 127).astype(np.int8)
            self._interpreter.set_tensor(self._in_det["index"], q_in)
            self._interpreter.invoke()
            q_out = self._interpreter.get_tensor(self._out_det["index"])[0]
            probs = np.maximum((q_out.astype(np.float32) - out_zp) * out_scale, 0.0)
            suma = float(np.sum(probs))
            if suma > 0:
                probs = probs / suma
            else:
                probs = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        else:
            # Simulación temporal explícita cuando TensorFlow no está instalado en el intérprete actual
            std_xy = float(np.mean(np.std(arr[:, :2], axis=0)))
            mean_vec = np.mean(arr, axis=0)
            norm = max(1e-5, float(np.linalg.norm(mean_vec)))
            angulo_deg = float(np.rad2deg(np.arccos(np.clip(mean_vec[2] / norm, -1.0, 1.0))))

            if std_xy > 0.14:
                probs = np.array([0.02, 0.05, 0.93], dtype=np.float32)
            elif angulo_deg > 12.0:
                probs = np.array([0.03, 0.93, 0.04], dtype=np.float32)
            else:
                probs = np.array([0.94, 0.04, 0.02], dtype=np.float32)

        idx = int(np.argmax(probs))
        clase_pred = CLASES[idx]
        confianza = round(float(probs[idx]), 4)

        # Serie resumida a 25 puntos (cada 4 muestras = 80 ms) para transmisión JSON ágil y gráfica dinámica
        paso = 4
        serie_sub = arr[::paso]
        serie_xyz = [
            {
                "t": round(float(i * paso * DT_S), 2),
                "x": round(float(row[0]), 4),
                "y": round(float(row[1]), 4),
                "z": round(float(row[2]), 4),
            }
            for i, row in enumerate(serie_sub)
        ]

        return {
            "resultado": clase_pred,
            "confianza": confianza,
            "probabilidades": {CLASES[i]: round(float(probs[i]), 4) for i in range(len(CLASES))},
            "ax_media": round(float(np.mean(arr[:, 0])), 4),
            "ay_media": round(float(np.mean(arr[:, 1])), 4),
            "az_media": round(float(np.mean(arr[:, 2])), 4),
            "serie_xyz": serie_xyz,
            "modo_clasificador": self.modo,
            "modelo_archivo": self.modelo_path.name if self.modelo_path else "N/A",
        }
