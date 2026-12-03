"""
CONFIGURACIÓN B: Pipeline robusto de inspección visual.

Etapas implementadas según especificación:
1. Corrección de perspectiva mediante transformación homográfica.
2. Ecualización de iluminación (balance de blancos + CLAHE en LAB).
3. Conversión a HSV.
4. Segmentación por colores.
5. Operaciones morfológicas (apertura y cierre).
6. Filtrado por área y forma de tarjeta.
"""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from .config import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    ESTADO_SIN_SENAL,
    HSV_RANGOS_CONFIG_B,
    MAPEO_COLOR_ESTADO,
    PUESTOS,
    ZONAS_PUESTOS_CANONICAS,
)
from .detector_base import (
    DeteccionPuesto,
    ResultadoInspeccion,
    calcular_estadisticas_color,
    dibujar_anotaciones_inspeccion,
)


def _ordenar_esquinas_cuadrilatero(pts: np.ndarray) -> np.ndarray:
    """
    Ordena 4 puntos 2D en sentido horario:
    [superior-izq, superior-der, inferior-der, inferior-izq].
    """
    pts = pts.reshape(4, 2).astype(np.float32)
    ordenado = np.zeros((4, 2), dtype=np.float32)

    suma = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()

    ordenado[0] = pts[np.argmin(suma)]   # Top-left: x+y mínimo
    ordenado[2] = pts[np.argmax(suma)]   # Bottom-right: x+y máximo
    ordenado[1] = pts[np.argmin(diff)]   # Top-right: y-x mínimo
    ordenado[3] = pts[np.argmax(diff)]   # Bottom-left: y-x máximo
    return ordenado


def _detectar_esquinas_tablero(imagen_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Localiza automáticamente el cuadrilátero del tablero de laboratorio
    combinando ecualización previa de luminancia, umbralización adaptativa
    y detección de bordes para soportar ángulos oblicuos y penumbra.
    """
    h, w = imagen_bgr.shape[:2]
    area_img = float(h * w)

    lab = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2LAB)
    l_chan, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    suave = cv2.GaussianBlur(l_eq, (5, 5), 0)

    # Mapa 1: Binarización de tablero claro respecto a fondo oscuro/marco
    _, th_otsu = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_adapt = cv2.adaptiveThreshold(
        suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -8
    )
    # Mapa 2: Bordes Canny cerrados
    bordes = cv2.Canny(suave, 45, 135)
    bordes = cv2.dilate(bordes, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    candidatos_mapas = [
        cv2.morphologyEx(th_otsu, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)),
        cv2.morphologyEx(th_adapt, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)),
        cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)),
    ]

    mejor_quad = None
    mejor_area = 0.0

    for mapa in candidatos_mapas:
        contornos, _ = cv2.findContours(mapa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contornos:
            area = float(cv2.contourArea(cnt))
            if area < area_img * 0.12 or area > area_img * 0.88:
                continue

            perimetro = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.025 * perimetro, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue

            esquinas = _ordenar_esquinas_cuadrilatero(approx)
            ancho_top = np.linalg.norm(esquinas[1] - esquinas[0])
            ancho_bot = np.linalg.norm(esquinas[2] - esquinas[3])
            alto_izq = np.linalg.norm(esquinas[3] - esquinas[0])
            alto_der = np.linalg.norm(esquinas[2] - esquinas[1])

            ancho_med = 0.5 * (ancho_top + ancho_bot)
            alto_med = 0.5 * (alto_izq + alto_der)
            if alto_med <= 20:
                continue

            razon = ancho_med / alto_med
            # El tablero físico tiene proporción ~2.94:1; en oblicuo puede oscilar entre 1.6 y 4.8
            if 1.55 <= razon <= 4.80 and area > mejor_area:
                mejor_area = area
                mejor_quad = esquinas

    return mejor_quad


def _ecualizar_iluminacion(imagen_bgr: np.ndarray) -> np.ndarray:
    """
    Aplica corrección de temperatura de color (White-Patch sobre fondo neutro)
    seguida de ecualización local CLAHE sobre el canal de luminancia (LAB).
    """
    # 1) Estimación de iluminante usando píxeles claros de saturación baja-media del tablero
    # (en luz tungsteno muy cálida el fondo blanco alcanza S~90-115, por ello el umbral S<125)
    hsv_tmp = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)
    mascara_neutros = (hsv_tmp[:, :, 1] < 125) & (hsv_tmp[:, :, 2] > 95)

    bgr_float = imagen_bgr.astype(np.float32)
    if np.count_nonzero(mascara_neutros) > 500:
        muestras = bgr_float[mascara_neutros]
        ref = np.percentile(muestras, 88, axis=0)
    else:
        ref = np.percentile(bgr_float.reshape(-1, 3), 90, axis=0)

    ref = np.maximum(ref, 10.0)
    media_gris = float(np.mean(ref))
    factores = np.clip(media_gris / ref, 0.65, 1.50)
    balanceada = np.clip(bgr_float * factores[None, None, :], 0, 255).astype(np.uint8)

    # 2) Ecualización adaptativa de luminancia CLAHE en espacio CIE LAB
    lab = cv2.cvtColor(balanceada, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)

    # Ajuste suave del rango dinámico global si la escena está muy subexpuesta
    p5, p95 = np.percentile(l_eq, (5, 95))
    if (p95 - p5) > 25 and p95 < 190:
        l_eq = np.clip((l_eq.astype(np.float32) - p5) * (225.0 / (p95 - p5)) + 15.0, 0, 255).astype(
            np.uint8
        )

    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def _segmentar_y_limpiar_color(
    imagen_hsv: np.ndarray,
    rangos: list,
) -> np.ndarray:
    """Segmenta un color en HSV y aplica operaciones morfológicas de apertura y cierre."""
    mascara = np.zeros(imagen_hsv.shape[:2], dtype=np.uint8)
    for (bajo, alto) in rangos:
        parcial = cv2.inRange(
            imagen_hsv,
            np.array(bajo, dtype=np.uint8),
            np.array(alto, dtype=np.uint8),
        )
        mascara = cv2.bitwise_or(mascara, parcial)

    # 5. Operaciones morfológicas: apertura elimina ruido aislado, cierre rellena reflejos
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel_open)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel_close)
    return mascara


def _evaluar_forma_tarjeta(
    cnt: np.ndarray,
    area_min: float,
    area_max: float,
) -> Tuple[bool, float]:
    """
    6. Filtrado por área y forma de tarjeta:
    Verifica área, relación de aspecto, rectangularidad y solidez convexa.
    Retorna (es_valida, puntuacion_forma).
    """
    area = float(cv2.contourArea(cnt))
    if area < area_min or area > area_max:
        return False, 0.0

    (_, (rw, rh), _) = cv2.minAreaRect(cnt)
    if rw <= 1 or rh <= 1:
        return False, 0.0

    aspecto = max(rw, rh) / min(rw, rh)
    if aspecto > 1.75:
        return False, 0.0

    area_rect = float(rw * rh)
    rectangularidad = area / max(1.0, area_rect)
    if rectangularidad < 0.68:
        return False, 0.0

    hull = cv2.convexHull(cnt)
    area_hull = float(cv2.contourArea(hull))
    solidez = area / max(1.0, area_hull)
    if solidez < 0.80:
        return False, 0.0

    perimetro = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.04 * perimetro, True)
    if not (4 <= len(approx) <= 7):
        return False, 0.0

    score = area * (0.6 * rectangularidad + 0.4 * solidez)
    return True, score


def procesar_configuracion_b(
    imagen_bgr: np.ndarray,
    ruta_imagen: str = "",
    estados_esperados: Optional[Dict[str, str]] = None,
) -> ResultadoInspeccion:
    """
    Ejecuta la inspección visual robusta con la Configuración B.
    """
    if imagen_bgr is None or imagen_bgr.size == 0:
        raise ValueError("La imagen de entrada está vacía o no se pudo decodificar.")

    # 1. Corrección de perspectiva mediante transformación homográfica
    esquinas = _detectar_esquinas_tablero(imagen_bgr)
    homografia_aplicada = esquinas is not None

    if homografia_aplicada:
        pts_dst = np.array(
            [
                [0, 0],
                [CANONICAL_WIDTH - 1, 0],
                [CANONICAL_WIDTH - 1, CANONICAL_HEIGHT - 1],
                [0, CANONICAL_HEIGHT - 1],
            ],
            dtype=np.float32,
        )
        matriz_h = cv2.getPerspectiveTransform(esquinas, pts_dst)
        matriz_h_inv = np.linalg.inv(matriz_h)
        tablero_rect = cv2.warpPerspective(
            imagen_bgr, matriz_h, (CANONICAL_WIDTH, CANONICAL_HEIGHT), flags=cv2.INTER_LINEAR
        )
        zonas_trabajo = ZONAS_PUESTOS_CANONICAS
        area_min_card = 7500.0
        area_max_card = 36500.0
    else:
        # Respaldo seguro para imágenes externas sin tablero perimetral
        h_raw, w_raw = imagen_bgr.shape[:2]
        tablero_rect = imagen_bgr.copy()
        matriz_h_inv = None
        ancho_col = w_raw / len(PUESTOS)
        zonas_trabajo = {
            puesto: (int(i * ancho_col), int(h_raw * 0.15), int((i + 1) * ancho_col), int(h_raw * 0.85))
            for i, puesto in enumerate(PUESTOS)
        }
        area_total = float(h_raw * w_raw)
        area_min_card = max(1500.0, area_total * 0.008)
        area_max_card = area_total * 0.22

    # 2. Ecualización de iluminación
    tablero_eq = _ecualizar_iluminacion(tablero_rect)

    # 3. Conversión a HSV
    tablero_hsv = cv2.cvtColor(tablero_eq, cv2.COLOR_BGR2HSV)

    # 4. Segmentación por colores + 5. Operaciones morfológicas
    mascaras_limpias: Dict[str, np.ndarray] = {
        color_key: _segmentar_y_limpiar_color(tablero_hsv, rangos)
        for color_key, rangos in HSV_RANGOS_CONFIG_B.items()
    }

    # 6. Filtrado por área y forma de tarjeta dentro de cada zona de puesto
    detecciones: Dict[str, DeteccionPuesto] = {}
    for puesto in PUESTOS:
        zx1, zy1, zx2, zy2 = zonas_trabajo[puesto]
        mejor_det = None
        mejor_score = 0.0

        for color_key, mascara_full in mascaras_limpias.items():
            roi_mask = mascara_full[zy1:zy2, zx1:zx2]
            contornos, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contornos:
                es_valida, score = _evaluar_forma_tarjeta(cnt, area_min_card, area_max_card)
                if not es_valida:
                    continue

                if score > mejor_score:
                    mejor_score = score
                    area_cnt = float(cv2.contourArea(cnt))
                    # Convertir caja mínima rotada de coordenadas ROI -> tablero rectificado -> imagen original
                    rect_rot = cv2.minAreaRect(cnt)
                    box_roi = cv2.boxPoints(rect_rot)
                    box_tab = box_roi + np.array([[zx1, zy1]], dtype=np.float32)

                    if homografia_aplicada and matriz_h_inv is not None:
                        box_orig = cv2.perspectiveTransform(box_tab.reshape(-1, 1, 2), matriz_h_inv).reshape(-1, 2)
                    else:
                        box_orig = box_tab

                    xs = box_orig[:, 0]
                    ys = box_orig[:, 1]
                    bx, by = int(np.min(xs)), int(np.min(ys))
                    bw, bh = int(np.max(xs) - bx), int(np.max(ys) - by)

                    mejor_det = (color_key, area_cnt, (bx, by, bw, bh), box_orig)

        if mejor_det is None:
            poligono_vacio = None
            bbox_vacio = None
            if homografia_aplicada and matriz_h_inv is not None:
                zona_tab = np.array(
                    [[zx1 + 18, zy1 + 18], [zx2 - 18, zy1 + 18], [zx2 - 18, zy2 - 18], [zx1 + 18, zy2 - 18]],
                    dtype=np.float32,
                ).reshape(-1, 1, 2)
                poligono_vacio = cv2.perspectiveTransform(zona_tab, matriz_h_inv).reshape(-1, 2)
                xs, ys = poligono_vacio[:, 0], poligono_vacio[:, 1]
                bbox_vacio = (int(np.min(xs)), int(np.min(ys)), int(np.max(xs) - np.min(xs)), int(np.max(ys) - np.min(ys)))

            detecciones[puesto] = DeteccionPuesto(
                puesto=puesto,
                estado=ESTADO_SIN_SENAL,
                color_detectado=None,
                area_px=0.0,
                confianza=0.0,
                bbox=bbox_vacio,
                poligono=poligono_vacio,
            )
        else:
            color_key, area_cnt, bbox, poligono = mejor_det
            area_ideal = 29500.0 if homografia_aplicada else max(1.0, (zx2 - zx1) * (zy2 - zy1) * 0.45)
            conf = float(min(1.0, area_cnt / area_ideal))
            detecciones[puesto] = DeteccionPuesto(
                puesto=puesto,
                estado=MAPEO_COLOR_ESTADO[color_key],
                color_detectado=color_key,
                area_px=round(area_cnt, 1),
                confianza=round(conf, 3),
                bbox=bbox,
                poligono=poligono,
            )

    stats_color = calcular_estadisticas_color(detecciones, mascaras_limpias)
    imagen_anotada = dibujar_anotaciones_inspeccion(
        imagen_bgr=imagen_bgr,
        detecciones=detecciones,
        titulo_config="Configuracion B (Homografia + CLAHE + Morfologia + Forma)",
        esquinas_tablero=esquinas,
        zonas_respaldo=None if homografia_aplicada else zonas_trabajo,
        estados_esperados=estados_esperados,
    )

    nota = (
        "Homografía aplicada sobre las 4 esquinas del tablero + balance de blancos + CLAHE."
        if homografia_aplicada
        else "No se detectó contorno de tablero; se aplicó ecualización y morfología en encuadre directo."
    )

    return ResultadoInspeccion(
        configuracion="Configuración B",
        ruta_imagen=ruta_imagen,
        detecciones=detecciones,
        imagen_anotada=imagen_anotada,
        imagen_procesada=tablero_eq,
        homografia_aplicada=homografia_aplicada,
        esquinas_tablero=esquinas,
        mascaras_color=mascaras_limpias,
        estadisticas_color=stats_color,
        notas=nota,
    )
