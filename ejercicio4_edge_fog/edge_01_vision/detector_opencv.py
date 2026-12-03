"""Detector OpenCV local para clasificar los puestos P01..P04 en imágenes de laboratorio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
IMAGENES_DIR = Path(__file__).resolve().parent / "imagenes_prueba"
ULTIMO_FRAME_PATH = BASE_DIR / "evidencias" / "ultimo_frame_vision.png"

PUESTOS = ["P01", "P02", "P03", "P04"]

ESTADO_LIBRE = "LIBRE"
ESTADO_OCUPADO = "OCUPADO"
ESTADO_MANTENIMIENTO = "MANTENIMIENTO"
ESTADO_SIN_SENAL = "SIN SEÑAL"

MAPEO_COLOR_ESTADO = {
    "VERDE": ESTADO_LIBRE,
    "ROJO": ESTADO_OCUPADO,
    "AMARILLO": ESTADO_MANTENIMIENTO,
}

COLORES_BGR = {
    ESTADO_LIBRE: (94, 197, 34),
    ESTADO_OCUPADO: (68, 68, 239),
    ESTADO_MANTENIMIENTO: (11, 158, 245),
    ESTADO_SIN_SENAL: (139, 116, 100),
}

HSV_RANGOS = {
    "VERDE": [((36, 45, 45), (88, 255, 255))],
    "AMARILLO": [((17, 65, 65), (35, 255, 255))],
    "ROJO": [
        ((0, 55, 50), (13, 255, 255)),
        ((166, 55, 50), (179, 255, 255)),
    ],
}

CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 340
ZONAS_PUESTOS_CANONICAS = {
    "P01": (65, 85, 275, 295),
    "P02": (290, 85, 500, 295),
    "P03": (515, 85, 725, 295),
    "P04": (740, 85, 950, 295),
}


@dataclass
class DeteccionPuesto:
    puesto: str
    estado: str
    color_detectado: Optional[str]
    area_px: float
    confianza: float
    bbox: Optional[Tuple[int, int, int, int]]


def _ordenar_esquinas(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    ordenado = np.zeros((4, 2), dtype=np.float32)
    suma = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    ordenado[0] = pts[np.argmin(suma)]
    ordenado[2] = pts[np.argmax(suma)]
    ordenado[1] = pts[np.argmin(diff)]
    ordenado[3] = pts[np.argmax(diff)]
    return ordenado


def _detectar_esquinas_tablero(imagen_bgr: np.ndarray) -> Optional[np.ndarray]:
    h, w = imagen_bgr.shape[:2]
    area_img = float(h * w)
    lab = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2LAB)
    l_chan, _, _ = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_chan)
    suave = cv2.GaussianBlur(l_eq, (5, 5), 0)

    _, th_otsu = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_adapt = cv2.adaptiveThreshold(suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -8)
    bordes = cv2.dilate(cv2.Canny(suave, 45, 135), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    mapas = [
        cv2.morphologyEx(th_otsu, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)),
        cv2.morphologyEx(th_adapt, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)),
        cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)),
    ]

    mejor_quad = None
    mejor_area = 0.0
    for mapa in mapas:
        contornos, _ = cv2.findContours(mapa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contornos:
            area = float(cv2.contourArea(cnt))
            if area < area_img * 0.12 or area > area_img * 0.88:
                continue
            approx = cv2.approxPolyDP(cnt, 0.025 * cv2.arcLength(cnt, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            esq = _ordenar_esquinas(approx)
            ancho_med = 0.5 * (np.linalg.norm(esq[1] - esq[0]) + np.linalg.norm(esq[2] - esq[3]))
            alto_med = 0.5 * (np.linalg.norm(esq[3] - esq[0]) + np.linalg.norm(esq[2] - esq[1]))
            if alto_med <= 20:
                continue
            razon = ancho_med / alto_med
            if 1.55 <= razon <= 4.80 and area > mejor_area:
                mejor_area = area
                mejor_quad = esq
    return mejor_quad


def _ecualizar_iluminacion(imagen_bgr: np.ndarray) -> np.ndarray:
    hsv_tmp = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)
    mascara_neutros = (hsv_tmp[:, :, 1] < 125) & (hsv_tmp[:, :, 2] > 95)
    bgr_float = imagen_bgr.astype(np.float32)
    if np.count_nonzero(mascara_neutros) > 500:
        ref = np.percentile(bgr_float[mascara_neutros], 88, axis=0)
    else:
        ref = np.percentile(bgr_float.reshape(-1, 3), 90, axis=0)
    ref = np.maximum(ref, 10.0)
    factores = np.clip(float(np.mean(ref)) / ref, 0.65, 1.50)
    balanceada = np.clip(bgr_float * factores[None, None, :], 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(balanceada, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(l_chan)
    p5, p95 = np.percentile(l_eq, (5, 95))
    if (p95 - p5) > 25 and p95 < 190:
        l_eq = np.clip((l_eq.astype(np.float32) - p5) * (225.0 / (p95 - p5)) + 15.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def _segmentar_color(imagen_hsv: np.ndarray, rangos: list) -> np.ndarray:
    mascara = np.zeros(imagen_hsv.shape[:2], dtype=np.uint8)
    for bajo, alto in rangos:
        parcial = cv2.inRange(imagen_hsv, np.array(bajo, dtype=np.uint8), np.array(alto, dtype=np.uint8))
        mascara = cv2.bitwise_or(mascara, parcial)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k_open)
    return cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, k_close)


def _evaluar_forma(cnt: np.ndarray, area_min: float, area_max: float) -> Tuple[bool, float]:
    area = float(cv2.contourArea(cnt))
    if area < area_min or area > area_max:
        return False, 0.0
    _, (rw, rh), _ = cv2.minAreaRect(cnt)
    if rw <= 1 or rh <= 1 or (max(rw, rh) / min(rw, rh)) > 1.75:
        return False, 0.0
    rect_ratio = area / max(1.0, float(rw * rh))
    solidez = area / max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
    approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
    if rect_ratio < 0.68 or solidez < 0.80 or not (4 <= len(approx) <= 7):
        return False, 0.0
    return True, area * (0.6 * rect_ratio + 0.4 * solidez)


def listar_imagenes_prueba() -> List[Path]:
    """Lista las imágenes de prueba disponibles para simular la cámara de laboratorio."""
    if not IMAGENES_DIR.exists():
        return []
    return sorted(IMAGENES_DIR.glob("*.png"))


def analizar_imagen_laboratorio(ruta_imagen: Path, guardar_preview: bool = True) -> dict:
    """Ejecuta inferencia OpenCV local sobre una imagen de laboratorio para P01..P04."""
    img = cv2.imread(str(ruta_imagen))
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta_imagen}")

    esquinas = _detectar_esquinas_tablero(img)
    homografia = esquinas is not None
    if homografia:
        pts_dst = np.array(
            [[0, 0], [CANONICAL_WIDTH - 1, 0], [CANONICAL_WIDTH - 1, CANONICAL_HEIGHT - 1], [0, CANONICAL_HEIGHT - 1]],
            dtype=np.float32,
        )
        matriz_h = cv2.getPerspectiveTransform(esquinas, pts_dst)
        matriz_h_inv = np.linalg.inv(matriz_h)
        tablero = cv2.warpPerspective(img, matriz_h, (CANONICAL_WIDTH, CANONICAL_HEIGHT), flags=cv2.INTER_LINEAR)
        zonas = ZONAS_PUESTOS_CANONICAS
        area_min, area_max = 7500.0, 36500.0
    else:
        h_raw, w_raw = img.shape[:2]
        tablero = img.copy()
        matriz_h_inv = None
        col_w = w_raw / len(PUESTOS)
        zonas = {p: (int(i * col_w), int(h_raw * 0.15), int((i + 1) * col_w), int(h_raw * 0.85)) for i, p in enumerate(PUESTOS)}
        area_min, area_max = max(1500.0, h_raw * w_raw * 0.008), h_raw * w_raw * 0.22

    hsv = cv2.cvtColor(_ecualizar_iluminacion(tablero), cv2.COLOR_BGR2HSV)
    mascaras = {c: _segmentar_color(hsv, r) for c, r in HSV_RANGOS.items()}

    anotada = img.copy()
    if esquinas is not None:
        cv2.polylines(anotada, [esquinas.astype(np.int32)], True, (248, 189, 56), 3, cv2.LINE_AA)

    detecciones: Dict[str, DeteccionPuesto] = {}
    for puesto in PUESTOS:
        zx1, zy1, zx2, zy2 = zonas[puesto]
        mejor = None
        mejor_score = 0.0
        for color_key, mask_full in mascaras.items():
            roi = mask_full[zy1:zy2, zx1:zx2]
            contornos, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contornos:
                ok, score = _evaluar_forma(cnt, area_min, area_max)
                if ok and score > mejor_score:
                    mejor_score = score
                    area_cnt = float(cv2.contourArea(cnt))
                    box_roi = cv2.boxPoints(cv2.minAreaRect(cnt)) + np.array([[zx1, zy1]], dtype=np.float32)
                    if homografia and matriz_h_inv is not None:
                        box_orig = cv2.perspectiveTransform(box_roi.reshape(-1, 1, 2), matriz_h_inv).reshape(-1, 2)
                    else:
                        box_orig = box_roi
                    xs, ys = box_orig[:, 0], box_orig[:, 1]
                    bx, by = int(np.min(xs)), int(np.min(ys))
                    bw, bh = int(np.max(xs) - bx), int(np.max(ys) - by)
                    mejor = (color_key, area_cnt, (bx, by, bw, bh), box_orig)

        if mejor is None:
            det = DeteccionPuesto(puesto=puesto, estado=ESTADO_SIN_SENAL, color_detectado=None, area_px=0.0, confianza=0.0, bbox=None)
            if homografia and matriz_h_inv is not None:
                z_pts = np.array([[zx1 + 18, zy1 + 18], [zx2 - 18, zy1 + 18], [zx2 - 18, zy2 - 18], [zx1 + 18, zy2 - 18]], dtype=np.float32).reshape(-1, 1, 2)
                z_orig = cv2.perspectiveTransform(z_pts, matriz_h_inv).reshape(-1, 2).astype(np.int32)
                cv2.polylines(anotada, [z_orig], True, COLORES_BGR[ESTADO_SIN_SENAL], 2, cv2.LINE_AA)
                tx, ty = int(z_orig[0][0]), max(32, int(z_orig[0][1]) - 8)
                cv2.putText(anotada, f"{puesto}: SIN SENAL", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLORES_BGR[ESTADO_SIN_SENAL], 2, cv2.LINE_AA)
        else:
            color_key, area_cnt, bbox, poly = mejor
            estado = MAPEO_COLOR_ESTADO[color_key]
            area_ideal = 29500.0 if homografia else max(1.0, (zx2 - zx1) * (zy2 - zy1) * 0.45)
            conf = round(float(min(1.0, area_cnt / area_ideal)), 3)
            det = DeteccionPuesto(puesto=puesto, estado=estado, color_detectado=color_key, area_px=round(area_cnt, 1), confianza=conf, bbox=bbox)
            col_bgr = COLORES_BGR[estado]
            cv2.polylines(anotada, [poly.astype(np.int32)], True, col_bgr, 3, cv2.LINE_AA)
            cv2.rectangle(anotada, (bbox[0], max(0, bbox[1] - 28)), (bbox[0] + 215, bbox[1]), (15, 23, 42), -1)
            cv2.putText(anotada, f"{puesto}: {estado}", (bbox[0] + 6, max(18, bbox[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_bgr, 2, cv2.LINE_AA)

        detecciones[puesto] = det

    # Barra superior informativa en imagen anotada
    cv2.rectangle(anotada, (0, 0), (anotada.shape[1], 36), (10, 15, 30), -1)
    cv2.putText(
        anotada,
        f"EDGE-01 OpenCV | Fuente: {ruta_imagen.name} | Homografia: {'SI' if homografia else 'NO'}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )

    if guardar_preview:
        ULTIMO_FRAME_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ULTIMO_FRAME_PATH), anotada)

    return {
        "imagen": ruta_imagen.name,
        "homografia_aplicada": homografia,
        "detecciones": detecciones,
    }
