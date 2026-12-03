"""
Módulo de configuración global para INSPECTOR LAB.
Define estados, rangos de color HSV, dimensiones de tablero normalizado,
rutas del proyecto y registro de versiones del entorno.
"""

from pathlib import Path
import platform
import sys
import cv2
import numpy as np
import pandas as pd

# Rutas principales del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
EVIDENCIAS_DIR = BASE_DIR / "evidencias"
REGISTRO_MANUAL_PATH = DATASET_DIR / "registro_manual.csv"

# Identificadores de los cuatro puestos de laboratorio
PUESTOS = ["P01", "P02", "P03", "P04"]

# Estados válidos del sistema
ESTADO_LIBRE = "LIBRE"
ESTADO_OCUPADO = "OCUPADO"
ESTADO_MANTENIMIENTO = "MANTENIMIENTO"
ESTADO_SIN_SENAL = "SIN SEÑAL"

ESTADOS_VALIDOS = [
    ESTADO_LIBRE,
    ESTADO_OCUPADO,
    ESTADO_MANTENIMIENTO,
    ESTADO_SIN_SENAL,
]

# Colores BGR (OpenCV) y Hex (Tkinter) asociados a cada estado
COLORES_ESTADO_BGR = {
    ESTADO_LIBRE: (60, 195, 65),          # Verde
    ESTADO_OCUPADO: (55, 60, 230),        # Rojo
    ESTADO_MANTENIMIENTO: (30, 195, 245), # Amarillo/Ámbar
    ESTADO_SIN_SENAL: (130, 130, 140),    # Gris pizarra
}

COLORES_ESTADO_HEX = {
    ESTADO_LIBRE: "#22C55E",
    ESTADO_OCUPADO: "#EF4444",
    ESTADO_MANTENIMIENTO: "#F59E0B",
    ESTADO_SIN_SENAL: "#64748B",
}

# Mapeo de color de tarjeta -> estado
MAPEO_COLOR_ESTADO = {
    "VERDE": ESTADO_LIBRE,
    "ROJO": ESTADO_OCUPADO,
    "AMARILLO": ESTADO_MANTENIMIENTO,
}

# Rangos HSV estándar de OpenCV: H en [0, 179], S en [0, 255], V en [0, 255]
# Nota: el rojo envuelve el círculo cromático (0..12 y 168..179)
HSV_RANGOS_CONFIG_A = {
    "VERDE": [((36, 65, 55), (85, 255, 255))],
    "AMARILLO": [((18, 80, 80), (35, 255, 255))],
    "ROJO": [
        ((0, 75, 65), (12, 255, 255)),
        ((168, 75, 65), (179, 255, 255)),
    ],
}

# Rangos HSV calibrados para Configuración B (post-ecualización y homografía)
HSV_RANGOS_CONFIG_B = {
    "VERDE": [((36, 45, 45), (88, 255, 255))],
    "AMARILLO": [((17, 65, 65), (35, 255, 255))],
    "ROJO": [
        ((0, 55, 50), (13, 255, 255)),
        ((166, 55, 50), (179, 255, 255)),
    ],
}

# Dimensiones canónicas del tablero rectificado en Configuración B (ancho x alto)
CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 340

# Regiones normalizadas (x_min, y_min, x_max, y_max) de cada puesto dentro del tablero rectificado
# Se dejan márgenes para los marcadores fiduciales en las esquinas y rótulos superiores.
ZONAS_PUESTOS_CANONICAS = {
    "P01": (65, 85, 275, 295),
    "P02": (290, 85, 500, 295),
    "P03": (515, 85, 725, 295),
    "P04": (740, 85, 950, 295),
}


def obtener_info_entorno() -> dict:
    """Retorna un diccionario con las versiones registradas del entorno de ejecución."""
    return {
        "python": sys.version.split()[0],
        "sistema": f"{platform.system()} {platform.release()}",
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
