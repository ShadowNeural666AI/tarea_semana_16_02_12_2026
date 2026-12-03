"""
Módulo de preprocesamiento de imágenes para VISION TFLITE LAB.

Implementa:
- Conversión de BGR a RGB.
- Redimensionamiento estándar a 96 × 96 píxeles.
- Normalización de valores de píxel al rango [0.0, 1.0] en float32.
- Preparación de tensores de entrada y etiquetas de las tres clases.
- Separación estricta de sesiones (entrenamiento: 1 y 2; validación: 3; prueba: 4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELOS_DIR = BASE_DIR / "modelos"
RESULTADOS_DIR = BASE_DIR / "resultados"
EVIDENCIAS_DIR = BASE_DIR / "evidencias"
INFORME_DIR = BASE_DIR / "informe"

CLASES: list[str] = ["LIBRE", "OCUPADO", "MANTENIMIENTO"]
CLASE_DESCRIPCION: dict[str, str] = {
    "LIBRE": "Tarjeta verde (puesto disponible)",
    "OCUPADO": "Tarjeta roja (puesto ocupado)",
    "MANTENIMIENTO": "Tarjeta amarilla (puesto en mantenimiento)",
}
CLASE_A_ID: dict[str, int] = {nombre: idx for idx, nombre in enumerate(CLASES)}
ID_A_CLASE: dict[int, str] = {idx: nombre for idx, nombre in enumerate(CLASES)}
NUM_CLASES: int = len(CLASES)

IMG_ANCHO: int = 96
IMG_ALTO: int = 96
IMG_CANALES: int = 3
IMG_SIZE: tuple[int, int] = (IMG_ANCHO, IMG_ALTO)

SESIONES_ENTRENAMIENTO: list[str] = ["sesion_01", "sesion_02"]
SESIONES_VALIDACION: list[str] = ["sesion_03"]
SESIONES_PRUEBA: list[str] = ["sesion_04"]
TODAS_SESIONES: list[str] = (
    SESIONES_ENTRENAMIENTO + SESIONES_VALIDACION + SESIONES_PRUEBA
)

PRESUPUESTO_MAX_KIB: float = 256.0
PRESUPUESTO_MAX_MS: float = 100.0


def asegurar_directorios() -> None:
    """Crea la estructura de carpetas requerida del proyecto si no existe."""
    for carpeta in (
        DATASET_DIR,
        MODELOS_DIR,
        RESULTADOS_DIR,
        EVIDENCIAS_DIR,
        INFORME_DIR,
    ):
        carpeta.mkdir(parents=True, exist_ok=True)
    for sesion in TODAS_SESIONES:
        for clase in CLASES:
            (DATASET_DIR / sesion / clase).mkdir(parents=True, exist_ok=True)


def cargar_imagen_rgb(ruta: str | Path) -> np.ndarray:
    """Carga una imagen desde disco y la convierte de BGR a RGB uint8."""
    ruta_path = Path(ruta)
    img_bgr = cv2.imread(str(ruta_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta_path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preprocesar_imagen(
    imagen: np.ndarray,
    desde_bgr: bool = False,
    tamano: tuple[int, int] = IMG_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Preprocesa una imagen individual para inferencia o entrenamiento.

    Pasos:
    1. Convierte de BGR a RGB si `desde_bgr=True`.
    2. Redimensiona a `tamano` (por defecto 96 × 96 píxeles).
    3. Normaliza los valores de [0, 255] a [0.0, 1.0] en tipo `float32`.

    Retorna:
    - `tensor_norm`: ndarray float32 de forma (alto, ancho, 3) en [0.0, 1.0].
    - `img_rgb_redim`: ndarray uint8 de forma (alto, ancho, 3) para visualización.
    """
    if imagen is None or imagen.size == 0:
        raise ValueError("La imagen de entrada está vacía.")

    if imagen.ndim == 2:
        img_rgb = cv2.cvtColor(imagen, cv2.COLOR_GRAY2RGB)
    elif imagen.shape[2] == 4:
        conv = cv2.COLOR_BGRA2RGB if desde_bgr else cv2.COLOR_RGBA2RGB
        img_rgb = cv2.cvtColor(imagen, conv)
    elif desde_bgr:
        img_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = imagen.copy()

    if img_rgb.dtype != np.uint8:
        if img_rgb.max() <= 1.0:
            img_rgb = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

    img_redim = cv2.resize(img_rgb, tamano, interpolation=cv2.INTER_AREA)
    tensor_norm = img_redim.astype(np.float32) / 255.0
    return tensor_norm, img_redim


def preparar_tensor_lote(
    imagen_o_lista: np.ndarray | list[np.ndarray],
    desde_bgr: bool = False,
    tamano: tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Prepara un lote de tensores (N, alto, ancho, 3) float32 normalizado."""
    if isinstance(imagen_o_lista, np.ndarray) and imagen_o_lista.ndim == 3:
        tensor, _ = preprocesar_imagen(
            imagen_o_lista, desde_bgr=desde_bgr, tamano=tamano
        )
        return np.expand_dims(tensor, axis=0)

    lote = []
    for img in imagen_o_lista:
        tensor, _ = preprocesar_imagen(img, desde_bgr=desde_bgr, tamano=tamano)
        lote.append(tensor)
    if not lote:
        return np.empty((0, tamano[1], tamano[0], IMG_CANALES), dtype=np.float32)
    return np.stack(lote, axis=0).astype(np.float32)


def codificar_one_hot(etiquetas: np.ndarray, num_clases: int = NUM_CLASES) -> np.ndarray:
    """Convierte etiquetas enteras (N,) a codificación one-hot (N, num_clases) float32."""
    return np.eye(num_clases, dtype=np.float32)[etiquetas.astype(np.int32)]


def cargar_sesion(
    nombre_sesion: str,
    tamano: tuple[int, int] = IMG_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Carga y preprocesa todas las imágenes de una sesión específica.

    Retorna:
    - X: float32 de forma (N, alto, ancho, 3) en [0.0, 1.0].
    - y: int32 de forma (N,) con IDs de clase [0, 1, 2].
    - y_onehot: float32 de forma (N, 3).
    - rutas: lista de rutas absolutas ordenadas determinísticamente.
    """
    dir_sesion = DATASET_DIR / nombre_sesion
    if not dir_sesion.exists():
        raise FileNotFoundError(f"No existe la carpeta de sesión: {dir_sesion}")

    imagenes: list[np.ndarray] = []
    etiquetas: list[int] = []
    rutas: list[str] = []

    extensiones = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    for clase in CLASES:
        dir_clase = dir_sesion / clase
        if not dir_clase.exists():
            continue
        archivos = sorted(
            p for p in dir_clase.iterdir() if p.is_file() and p.suffix.lower() in extensiones
        )
        clase_id = CLASE_A_ID[clase]
        for archivo in archivos:
            img_rgb = cargar_imagen_rgb(archivo)
            tensor_norm, _ = preprocesar_imagen(
                img_rgb, desde_bgr=False, tamano=tamano
            )
            imagenes.append(tensor_norm)
            etiquetas.append(clase_id)
            rutas.append(str(archivo.resolve()))

    if not imagenes:
        raise RuntimeError(
            f"La sesión '{nombre_sesion}' no contiene imágenes válidas en {dir_sesion}."
        )

    X = np.stack(imagenes, axis=0).astype(np.float32)
    y = np.array(etiquetas, dtype=np.int32)
    y_onehot = codificar_one_hot(y)
    return X, y, y_onehot, rutas


def cargar_conjuntos_experimentales(
    tamano: tuple[int, int] = IMG_SIZE,
) -> dict[str, Any]:
    """
    Carga entrenamiento (sesiones 1 y 2), validación (sesión 3) y prueba (sesión 4).

    Verifica explícitamente que no exista fuga ni mezcla de archivos entre particiones.
    """
    x_train_list, y_train_list, r_train_list = [], [], []
    for s in SESIONES_ENTRENAMIENTO:
        xs, ys, _, rs = cargar_sesion(s, tamano=tamano)
        x_train_list.append(xs)
        y_train_list.append(ys)
        r_train_list.extend(rs)

    X_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    y_train_oh = codificar_one_hot(y_train)

    X_val, y_val, y_val_oh, r_val = cargar_sesion(SESIONES_VALIDACION[0], tamano=tamano)
    X_test, y_test, y_test_oh, r_test = cargar_sesion(SESIONES_PRUEBA[0], tamano=tamano)

    set_train = set(r_train_list)
    set_val = set(r_val)
    set_test = set(r_test)
    if not set_train.isdisjoint(set_test) or not set_val.isdisjoint(set_test):
        raise RuntimeError(
            "Error crítico de integridad: se detectaron imágenes de prueba mezcladas en entrenamiento o validación."
        )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_onehot": y_train_oh,
        "rutas_train": r_train_list,
        "X_val": X_val,
        "y_val": y_val,
        "y_val_onehot": y_val_oh,
        "rutas_val": r_val,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_onehot": y_test_oh,
        "rutas_test": r_test,
    }


def documentar_tensores(tamano: tuple[int, int] = IMG_SIZE) -> dict[str, Any]:
    """Devuelve la especificación técnica formal de los tensores de entrada y salida."""
    ancho, alto = tamano
    return {
        "resolucion_entrada": f"{ancho} × {alto} píxeles",
        "orden_canales": "RGB (3 canales: Rojo, Verde, Azul)",
        "forma_imagen_individual": f"({alto}, {ancho}, {IMG_CANALES})",
        "forma_lote": f"(N, {alto}, {ancho}, {IMG_CANALES})",
        "tipo_dato_float": "float32",
        "rango_normalizacion": "[0.0, 1.0] (división por 255.0)",
        "tipo_dato_int8": "int8 (cuantizado con scale y zero_point de calibración)",
        "etiquetas": CLASE_A_ID.copy(),
        "total_clases": NUM_CLASES,
        "particiones": {
            "entrenamiento": "sesiones 01 y 02 (120 imágenes)",
            "validacion": "sesion 03 (60 imágenes)",
            "prueba": "sesion 04 (60 imágenes, estrictamente aislada)",
        },
    }


if __name__ == "__main__":
    import json

    print("=== ESPECIFICACIÓN DE PREPROCESAMIENTO ===")
    print(json.dumps(documentar_tensores(), indent=2, ensure_ascii=False))
    if (DATASET_DIR / "sesion_01").exists():
        try:
            datos = cargar_conjuntos_experimentales()
            print(
                f"Entrenamiento: {datos['X_train'].shape} ({datos['X_train'].dtype}) | "
                f"Validación: {datos['X_val'].shape} | Prueba: {datos['X_test'].shape}"
            )
        except Exception as exc:
            print(f"Aviso al cargar dataset: {exc}")
