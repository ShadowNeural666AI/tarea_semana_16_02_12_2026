"""Generador de señales simuladas de acelerómetro (50 Hz, 2 s, 100 lecturas/ventana).

IMPORTANTE: Todos los datos generados por este script son SIMULADOS en computadora
para representar el comportamiento del acelerómetro Bosch BMI270 (ejes X, Y, Z en g)
en ausencia de la placa física Arduino Nano 33 BLE Sense Rev2.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CSV_PATH = DATASET_DIR / "senales_acelerometro.csv"

CLASES = [
    "REPOSO HORIZONTAL",
    "INCLINACIÓN SOSTENIDA",
    "OSCILACIÓN",
]

FS_HZ = 50
DURACION_S = 2.0
MUESTRAS_POR_VENTANA = int(FS_HZ * DURACION_S)  # 100 lecturas por ventana
DT_S = 1.0 / FS_HZ  # 0.02 s
VENTANAS_POR_CLASE_SESION = 30
SESIONES = [1, 2, 3]  # 3 sesiones x 30 ventanas x 3 clases = 270 ventanas totales


def _parametros_sesion(sesion: int) -> dict:
    """Introduce variaciones naturales de calibración y ruido entre sesiones."""
    configs = {
        1: {"noise_mult": 1.00, "bias": np.array([0.000, 0.000, 0.000], dtype=np.float32)},
        2: {"noise_mult": 1.12, "bias": np.array([0.018, -0.014, 0.010], dtype=np.float32)},
        3: {"noise_mult": 1.22, "bias": np.array([-0.015, 0.020, -0.012], dtype=np.float32)},
    }
    return configs[sesion]


def simular_ventana(clase: str, sesion: int, rng: np.random.Generator) -> np.ndarray:
    """Genera una ventana simulada (100, 3) en unidades de gravedad (g)."""
    t = np.arange(MUESTRAS_POR_VENTANA, dtype=np.float32) * DT_S
    cfg = _parametros_sesion(sesion)
    nm = cfg["noise_mult"]
    bias = cfg["bias"] + rng.normal(0.0, 0.010, size=3).astype(np.float32)

    if clase == "REPOSO HORIZONTAL":
        # Gravedad concentrada principalmente en el eje Z (~+1g) con mínima inclinación de mesa (<= 3.5°)
        theta = np.deg2rad(rng.uniform(0.0, 3.5))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        base = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            dtype=np.float32,
        )
        senal = np.tile(base, (MUESTRAS_POR_VENTANA, 1))
        senal += rng.normal(0.0, 0.016 * nm, size=senal.shape).astype(np.float32)

    elif clase == "INCLINACIÓN SOSTENIDA":
        # Redistribución persistente del vector gravedad entre X, Y y Z (ángulo de 22° a 75°)
        theta = np.deg2rad(rng.uniform(22.0, 75.0))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        base = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            dtype=np.float32,
        )
        micro_deriva = 0.018 * np.sin(2.0 * np.pi * 0.20 * t + rng.uniform(0.0, 2.0 * np.pi))[:, None]
        senal = np.tile(base, (MUESTRAS_POR_VENTANA, 1)) + micro_deriva * np.array([0.5, 0.5, -0.3], dtype=np.float32)
        senal += rng.normal(0.0, 0.020 * nm, size=senal.shape).astype(np.float32)

    else:  # OSCILACIÓN
        # Variaciones periódicas multi-eje (1.0 Hz a 3.6 Hz) que abarcan múltiples ciclos en 2 s
        freq = rng.uniform(1.0, 3.6)
        amp_x = rng.uniform(0.28, 0.78) * rng.choice([-1.0, 1.0])
        amp_y = rng.uniform(0.22, 0.68) * rng.choice([-1.0, 1.0])
        amp_z = rng.uniform(0.12, 0.40)
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        ph2 = rng.uniform(0.0, 2.0 * np.pi)
        inclinacion_media = np.deg2rad(rng.uniform(0.0, 15.0))

        ax = (
            np.sin(inclinacion_media) * 0.45
            + amp_x * np.sin(2.0 * np.pi * freq * t + ph1)
            + 0.12 * amp_x * np.sin(4.0 * np.pi * freq * t)
        )
        ay = amp_y * np.sin(2.0 * np.pi * freq * t + ph2)
        az = np.cos(inclinacion_media) + amp_z * np.cos(2.0 * np.pi * freq * t + 0.5 * ph1)
        senal = np.stack([ax, ay, az], axis=1).astype(np.float32)
        senal += rng.normal(0.0, 0.028 * nm, size=senal.shape).astype(np.float32)

    return np.clip(senal + bias[None, :], -2.0, 2.0)


def generar_dataset() -> Path:
    """Genera las 270 ventanas simuladas (27,000 lecturas) en CSV."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261203)

    columnas = [
        "id_ventana",
        "sesion",
        "tiempo",
        "eje_x",
        "eje_y",
        "eje_z",
        "etiqueta",
        "origen_datos",
    ]

    total_ventanas = 0
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columnas)
        writer.writeheader()

        id_ventana = 0
        for sesion in SESIONES:
            for clase in CLASES:
                for _ in range(VENTANAS_POR_CLASE_SESION):
                    win = simular_ventana(clase, sesion, rng)
                    for idx in range(MUESTRAS_POR_VENTANA):
                        writer.writerow(
                            {
                                "id_ventana": id_ventana,
                                "sesion": sesion,
                                "tiempo": round(idx * DT_S, 4),
                                "eje_x": round(float(win[idx, 0]), 5),
                                "eje_y": round(float(win[idx, 1]), 5),
                                "eje_z": round(float(win[idx, 2]), 5),
                                "etiqueta": clase,
                                "origen_datos": "SIMULADO",
                            }
                        )
                    id_ventana += 1
                    total_ventanas += 1

    print(
        f"[OK] Dataset SIMULADO generado: {total_ventanas} ventanas "
        f"({total_ventanas * MUESTRAS_POR_VENTANA} lecturas) -> {CSV_PATH}"
    )
    return CSV_PATH


if __name__ == "__main__":
    generar_dataset()
