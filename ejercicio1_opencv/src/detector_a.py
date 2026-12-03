"""
CONFIGURACIÓN A: Pipeline básico de inspección visual.

Etapas implementadas según especificación:
1. Conversión a HSV.
2. Segmentación por rangos de colores.
3. Filtro Gaussiano.
4. Detección de contornos (sobre regiones fijas sin corrección de perspectiva ni iluminación).
"""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from .config import (
    ESTADO_SIN_SENAL,
    HSV_RANGOS_CONFIG_A,
    MAPEO_COLOR_ESTADO,
    PUESTOS,
)
from .detector_base import (
    DeteccionPuesto,
    ResultadoInspeccion,
    calcular_estadisticas_color,
    dibujar_anotaciones_inspeccion,
)


def _segmentar_color_hsv(imagen_hsv: np.ndarray, rangos: list) -> np.ndarray:
    """Combina uno o más intervalos HSV en una máscara binaria."""
    mascara_total = np.zeros(imagen_hsv.shape[:2], dtype=np.uint8)
    for (bajo, alto) in rangos:
        parcial = cv2.inRange(
            imagen_hsv,
            np.array(bajo, dtype=np.uint8),
            np.array(alto, dtype=np.uint8),
        )
        mascara_total = cv2.bitwise_or(mascara_total, parcial)
    return mascara_total


def procesar_configuracion_a(
    imagen_bgr: np.ndarray,
    ruta_imagen: str = "",
    estados_esperados: Optional[Dict[str, str]] = None,
) -> ResultadoInspeccion:
    """
    Ejecuta la inspección visual con la Configuración A (sin homografía ni ecualización).
    """
    if imagen_bgr is None or imagen_bgr.size == 0:
        raise ValueError("La imagen de entrada está vacía o no se pudo decodificar.")

    h, w = imagen_bgr.shape[:2]
    area_imagen = float(h * w)
    # Área mínima para descartar ruido diminuto (~0.35% del encuadre)
    area_minima = max(1200.0, area_imagen * 0.0035)

    # 1. Conversión a espacio de color HSV
    imagen_hsv = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)

    # 2. Segmentación por rangos de colores + 3. Filtro Gaussiano
    mascaras_filtradas: Dict[str, np.ndarray] = {}
    contornos_por_color: Dict[str, list] = {}

    for color_key, rangos in HSV_RANGOS_CONFIG_A.items():
        mascara_cruda = _segmentar_color_hsv(imagen_hsv, rangos)
        # Suavizado Gaussiano sobre la máscara segmentada y re-umbralizado
        mascara_gauss = cv2.GaussianBlur(mascara_cruda, (7, 7), 1.5)
        _, mascara_bin = cv2.threshold(mascara_gauss, 127, 255, cv2.THRESH_BINARY)
        mascaras_filtradas[color_key] = mascara_bin

        # 4. Detección de contornos
        contornos, _ = cv2.findContours(mascara_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contornos_por_color[color_key] = [
            c for c in contornos if cv2.contourArea(c) >= area_minima
        ]

    # Zonas fijas horizontales sobre la imagen original (asume encuadre frontal centrado)
    # En una toma frontal estándar, el tablero ocupa aproximadamente [12% .. 88%] en X
    margen_x = int(w * 0.10)
    ancho_util = w - 2 * margen_x
    ancho_puesto = ancho_util / len(PUESTOS)
    y_top = int(h * 0.22)
    y_bot = int(h * 0.78)

    zonas_fijas: Dict[str, Tuple[int, int, int, int]] = {}
    detecciones: Dict[str, DeteccionPuesto] = {}

    for idx, puesto in enumerate(PUESTOS):
        zx1 = int(margen_x + idx * ancho_puesto)
        zx2 = int(margen_x + (idx + 1) * ancho_puesto)
        zonas_fijas[puesto] = (zx1, y_top, zx2, y_bot)

        mejor_candidato = None
        mejor_area = 0.0

        # Buscar el contorno dominante cuyo centroide cae en esta columna fija
        for color_key, contornos in contornos_por_color.items():
            for cnt in contornos:
                area = float(cv2.contourArea(cnt))
                mom = cv2.moments(cnt)
                if mom["m00"] <= 0:
                    continue
                cx = mom["m10"] / mom["m00"]
                cy = mom["m01"] / mom["m00"]

                if zx1 <= cx < zx2 and y_top <= cy <= y_bot:
                    if area > mejor_area:
                        bx, by, bw, bh = cv2.boundingRect(cnt)
                        mejor_area = area
                        mejor_candidato = (color_key, area, (bx, by, bw, bh))

        if mejor_candidato is None:
            detecciones[puesto] = DeteccionPuesto(
                puesto=puesto,
                estado=ESTADO_SIN_SENAL,
                color_detectado=None,
                area_px=0.0,
                confianza=0.0,
                bbox=None,
            )
        else:
            color_key, area, bbox = mejor_candidato
            area_esperada = (ancho_puesto * (y_bot - y_top)) * 0.35
            conf = float(min(1.0, area / max(1.0, area_esperada)))
            detecciones[puesto] = DeteccionPuesto(
                puesto=puesto,
                estado=MAPEO_COLOR_ESTADO[color_key],
                color_detectado=color_key,
                area_px=round(area, 1),
                confianza=round(conf, 3),
                bbox=bbox,
            )

    stats_color = calcular_estadisticas_color(detecciones, mascaras_filtradas)
    imagen_anotada = dibujar_anotaciones_inspeccion(
        imagen_bgr=imagen_bgr,
        detecciones=detecciones,
        titulo_config="Configuracion A (HSV + Gauss + Contornos)",
        zonas_respaldo=zonas_fijas,
        estados_esperados=estados_esperados,
    )

    return ResultadoInspeccion(
        configuracion="Configuración A",
        ruta_imagen=ruta_imagen,
        detecciones=detecciones,
        imagen_anotada=imagen_anotada,
        imagen_procesada=imagen_hsv,
        homografia_aplicada=False,
        mascaras_color=mascaras_filtradas,
        estadisticas_color=stats_color,
        notas="Detección directa en espacio HSV sin corrección homográfica ni ecualización.",
    )
