"""
Estructuras de datos compartidas y utilidades de visualización/anotación
para los detectores de Configuración A y Configuración B.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import (
    COLORES_ESTADO_BGR,
    ESTADO_LIBRE,
    ESTADO_MANTENIMIENTO,
    ESTADO_OCUPADO,
    ESTADO_SIN_SENAL,
    PUESTOS,
)


@dataclass
class DeteccionPuesto:
    """Resultado de detección para un puesto individual (P01..P04)."""

    puesto: str
    estado: str
    color_detectado: Optional[str] = None
    area_px: float = 0.0
    confianza: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) en imagen original
    poligono: Optional[np.ndarray] = None  # Puntos (N, 2) en imagen original


@dataclass
class ResultadoInspeccion:
    """Resultado completo de inspección de una fotografía."""

    configuracion: str
    ruta_imagen: str
    detecciones: Dict[str, DeteccionPuesto]
    imagen_anotada: np.ndarray
    imagen_procesada: Optional[np.ndarray] = None
    homografia_aplicada: bool = False
    esquinas_tablero: Optional[np.ndarray] = None
    mascaras_color: Dict[str, np.ndarray] = field(default_factory=dict)
    estadisticas_color: Dict[str, dict] = field(default_factory=dict)
    notas: str = ""

    def contadores_estados(self) -> Dict[str, int]:
        """Cuenta cuántos puestos hay en cada estado."""
        conteo = {
            ESTADO_LIBRE: 0,
            ESTADO_OCUPADO: 0,
            ESTADO_MANTENIMIENTO: 0,
            ESTADO_SIN_SENAL: 0,
        }
        for puesto in PUESTOS:
            det = self.detecciones.get(puesto)
            estado = det.estado if det else ESTADO_SIN_SENAL
            conteo[estado] = conteo.get(estado, 0) + 1
        return conteo


def calcular_estadisticas_color(
    detecciones: Dict[str, DeteccionPuesto],
    mascaras_color: Dict[str, np.ndarray],
) -> Dict[str, dict]:
    """
    Calcula indicadores estadísticos por color (VERDE, ROJO, AMARILLO, SIN_TARJETA):
    cantidad de puestos, porcentaje de puestos y porcentaje de área segmentada.
    """
    total_px = 1
    for m in mascaras_color.values():
        if m is not None and m.size > 0:
            total_px = m.size
            break

    mapa_clave = {
        "VERDE": ESTADO_LIBRE,
        "ROJO": ESTADO_OCUPADO,
        "AMARILLO": ESTADO_MANTENIMIENTO,
    }
    stats = {}
    for color_key, estado_ref in mapa_clave.items():
        puestos_cnt = sum(1 for d in detecciones.values() if d.estado == estado_ref)
        mascara = mascaras_color.get(color_key)
        px_activos = int(np.count_nonzero(mascara)) if mascara is not None else 0
        area_det = sum(d.area_px for d in detecciones.values() if d.estado == estado_ref)
        stats[color_key] = {
            "estado": estado_ref,
            "puestos": puestos_cnt,
            "porcentaje_puestos": (puestos_cnt / len(PUESTOS)) * 100.0,
            "porcentaje_area_imagen": (px_activos / total_px) * 100.0,
            "area_detectada_px": round(area_det, 1),
        }

    sin_cnt = sum(1 for d in detecciones.values() if d.estado == ESTADO_SIN_SENAL)
    stats["SIN_TARJETA"] = {
        "estado": ESTADO_SIN_SENAL,
        "puestos": sin_cnt,
        "porcentaje_puestos": (sin_cnt / len(PUESTOS)) * 100.0,
        "porcentaje_area_imagen": 0.0,
        "area_detectada_px": 0.0,
    }
    return stats


def dibujar_anotaciones_inspeccion(
    imagen_bgr: np.ndarray,
    detecciones: Dict[str, DeteccionPuesto],
    titulo_config: str,
    esquinas_tablero: Optional[np.ndarray] = None,
    zonas_respaldo: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    estados_esperados: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """
    Dibuja sobre una copia de la imagen original los rectángulos/polígonos detectados,
    etiquetas de puesto (P01..P04), estado detectado y banner resumen superior.
    """
    canvas = imagen_bgr.copy()
    h, w = canvas.shape[:2]

    # Contorno del tablero si Config B aplicó homografía
    if esquinas_tablero is not None:
        pts = esquinas_tablero.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(255, 195, 45), thickness=3, lineType=cv2.LINE_AA)

    for idx, puesto in enumerate(PUESTOS):
        det = detecciones[puesto]
        color = COLORES_ESTADO_BGR.get(det.estado, (140, 140, 140))

        # Dibujar geometría detectada (polígono proyectado o rectángulo)
        anchor_x, anchor_y = int((idx + 0.5) * (w / 4)), int(h * 0.30)
        card_bottom = int(h * 0.72)
        if det.poligono is not None and len(det.poligono) >= 3:
            poly = det.poligono.astype(np.int32).reshape((-1, 1, 2))
            grosor = 2 if det.estado == ESTADO_SIN_SENAL else 4
            cv2.polylines(canvas, [poly], True, color, grosor, cv2.LINE_AA)
            xs = det.poligono[:, 0]
            ys = det.poligono[:, 1]
            anchor_x = int(np.min(xs))
            anchor_y = max(48, int(np.min(ys)) - 10)
            card_bottom = int(np.max(ys))
        elif det.bbox is not None:
            bx, by, bw, bh = det.bbox
            grosor = 2 if det.estado == ESTADO_SIN_SENAL else 4
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, grosor, cv2.LINE_AA)
            anchor_x = bx
            anchor_y = max(48, by - 10)
            card_bottom = by + bh
        elif zonas_respaldo and puesto in zonas_respaldo:
            zx1, zy1, zx2, zy2 = zonas_respaldo[puesto]
            cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), color, 2, cv2.LINE_AA)
            anchor_x = zx1 + 8
            anchor_y = max(48, zy1 + 26)
            card_bottom = zy2

        # Etiqueta compacta legible sobre fondo oscuro; alternar arriba/abajo para evitar solapamientos
        etiqueta = f"{puesto}: {det.estado}"
        if estados_esperados and puesto in estados_esperados:
            marca = "OK" if det.estado == estados_esperados[puesto] else f"ERR"
            etiqueta = f"{etiqueta} [{marca}]"

        escala = 0.46
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
        tx = max(6, min(anchor_x, w - tw - 16))
        if idx % 2 == 1:
            ty = min(h - 12, card_bottom + th + 14)
        else:
            ty = max(th + 46, min(anchor_y, h - 12))

        cv2.rectangle(canvas, (tx - 4, ty - th - 6), (tx + tw + 6, ty + 5), (18, 22, 28), -1)
        cv2.rectangle(canvas, (tx - 4, ty - th - 6), (tx + tw + 6, ty + 5), color, 2)
        cv2.putText(canvas, etiqueta, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, escala, (245, 248, 250), 2, cv2.LINE_AA)

    # Banner superior informativo
    cv2.rectangle(canvas, (0, 0), (w, 36), (15, 23, 42), -1)
    cv2.putText(
        canvas,
        f"INSPECTOR LAB | {titulo_config}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (241, 245, 249),
        2,
        cv2.LINE_AA,
    )
    return canvas
