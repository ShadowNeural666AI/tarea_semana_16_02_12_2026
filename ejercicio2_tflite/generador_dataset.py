"""
Generador automático de dataset simulado con Python y OpenCV para VISION TFLITE LAB.

IMPORTANTE:
Este módulo genera un DATASET SIMULADO (imágenes sintéticas fotorrealistas),
diseñado para reproducir tarjetas de estado de puestos de laboratorio sin cámara física:
- Clase 0: LIBRE (tarjeta verde)
- Clase 1: OCUPADO (tarjeta roja)
- Clase 2: MANTENIMIENTO (tarjeta amarilla)

Sesiones:
- sesion_01: 60 imágenes (20/clase) -> Entrenamiento (iluminación fluorescente neutra)
- sesion_02: 60 imágenes (20/clase) -> Entrenamiento (luz cálida lateral y brillos)
- sesion_03: 60 imágenes (20/clase) -> Validación (luz tenue y ruido ISO)
- sesion_04: 60 imágenes (20/clase) -> Pruebas (condiciones mixtas y perspectiva exigente)
Total: 240 imágenes.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocesamiento import (
    CLASES,
    CLASE_A_ID,
    DATASET_DIR,
    EVIDENCIAS_DIR,
    TODAS_SESIONES,
    asegurar_directorios,
)

TAMANO_GENERACION = 224  # Se genera a 224x224 para luego redimensionar a 96x96
IMAGENES_POR_CLASE_SESION = 20

# Rangos HSV (escala OpenCV: H in [0,179], S in [0,255], V in [0,255])
RANGOS_HSV_CLASE: dict[str, list[tuple[int, int, int, int, int, int]]] = {
    "LIBRE": [
        (44, 74, 125, 235, 110, 220),
    ],
    "OCUPADO": [
        (0, 7, 140, 245, 120, 230),
        (171, 179, 140, 245, 120, 230),
    ],
    "MANTENIMIENTO": [
        (20, 31, 145, 245, 150, 245),
    ],
}

CONFIG_SESIONES: dict[str, dict[str, Any]] = {
    "sesion_01": {
        "rol": "Entrenamiento",
        "iluminacion": "Fluorescente neutra de laboratorio",
        "temp_color": (1.0, 1.0, 1.02),
        "angulo_max": 18.0,
        "perspectiva": 0.08,
        "escala_min": 0.56,
        "escala_max": 0.80,
        "ruido_std": 5.5,
        "prob_desenfoque": 0.25,
        "intensidad_brillo": 0.28,
        "prob_sombra_cruzada": 0.35,
    },
    "sesion_02": {
        "rol": "Entrenamiento",
        "iluminacion": "Luz cálida lateral con reflejo especular",
        "temp_color": (0.94, 1.0, 1.07),  # BGR: más rojo/amarillo cálido
        "angulo_max": 24.0,
        "perspectiva": 0.11,
        "escala_min": 0.50,
        "escala_max": 0.82,
        "ruido_std": 7.0,
        "prob_desenfoque": 0.35,
        "intensidad_brillo": 0.42,
        "prob_sombra_cruzada": 0.45,
    },
    "sesion_03": {
        "rol": "Validación",
        "iluminacion": "Ambiente tenue con temperatura fría y grano ISO",
        "temp_color": (1.07, 1.01, 0.93),  # BGR: más azulado frío
        "angulo_max": 25.0,
        "perspectiva": 0.12,
        "escala_min": 0.48,
        "escala_max": 0.78,
        "ruido_std": 10.5,
        "prob_desenfoque": 0.45,
        "intensidad_brillo": 0.25,
        "prob_sombra_cruzada": 0.55,
    },
    "sesion_04": {
        "rol": "Pruebas (evaluación final aislada)",
        "iluminacion": "Condiciones mixtas adversas, sombras cruzadas y perspectiva",
        "temp_color": (1.02, 0.99, 1.02),
        "angulo_max": 28.0,
        "perspectiva": 0.14,
        "escala_min": 0.46,
        "escala_max": 0.84,
        "ruido_std": 11.5,
        "prob_desenfoque": 0.50,
        "intensidad_brillo": 0.45,
        "prob_sombra_cruzada": 0.70,
    },
}


def _generar_fondo_laboratorio(
    tam: int, rng: np.random.Generator, sesion: str
) -> np.ndarray:
    """Genera texturas realistas de superficies de mesa o estación de laboratorio (BGR)."""
    tipo_fondo = int(rng.integers(0, 4))
    yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float32)

    if tipo_fondo == 0:
        # Mesa de madera laminada
        base = np.array([62, 86, 118], dtype=np.float32) + rng.uniform(-12, 12, size=3)
        freq = rng.uniform(0.06, 0.14)
        angulo = rng.uniform(-0.3, 0.3)
        coord = xx * np.sin(angulo) + yy * np.cos(angulo)
        vetas = np.sin(coord * freq + 2.5 * np.sin(xx * 0.025)) * 12.0
        grano = rng.normal(0, 4.0, size=(tam, tam)).astype(np.float32)
        fondo = base[None, None, :] + vetas[:, :, None] + grano[:, :, None]
    elif tipo_fondo == 1:
        # Cubierta oscura tipo granito/pizarra de laboratorio
        base = np.array([44, 46, 52], dtype=np.float32) + rng.uniform(-10, 14, size=3)
        moteado = rng.normal(0, 9.0, size=(tam, tam, 1)).astype(np.float32)
        moteado_suave = cv2.GaussianBlur(moteado, (3, 3), 0)[:, :, None]
        fondo = base[None, None, :] + moteado_suave
    elif tipo_fondo == 2:
        # Mesa melamina gris claro con unión sutil de baldosa/mesa
        base = np.array([158, 162, 166], dtype=np.float32) + rng.uniform(-18, 18, size=3)
        ruido = rng.normal(0, 5.0, size=(tam, tam, 3)).astype(np.float32)
        fondo = base[None, None, :] + ruido
        if rng.random() < 0.7:
            pos_linea = int(rng.integers(25, tam - 25))
            if rng.random() < 0.5:
                fondo[pos_linea : pos_linea + 2, :, :] -= 22.0
            else:
                fondo[:, pos_linea : pos_linea + 2, :] -= 22.0
    else:
        # Tapete antiestático azul-gris de banco electrónico
        base = np.array([104, 86, 72], dtype=np.float32) + rng.uniform(-14, 14, size=3)
        micro = rng.normal(0, 6.0, size=(tam, tam)).astype(np.float32)
        fondo = base[None, None, :] + micro[:, :, None]

    # Gradiente suave de iluminación sobre la mesa
    cx = rng.uniform(0.1 * tam, 0.9 * tam)
    cy = rng.uniform(0.1 * tam, 0.9 * tam)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (tam * 1.2)
    luz_mesa = np.clip(1.12 - 0.32 * dist, 0.68, 1.15)[:, :, None]
    fondo = fondo * luz_mesa

    # Objetos desenfocados ocasionales en el borde (cables o borde de libreta)
    if rng.random() < 0.45:
        x1, y1 = int(rng.integers(0, tam)), int(rng.integers(0, 20))
        x2, y2 = int(rng.integers(0, tam)), int(rng.integers(tam - 20, tam))
        color_obj = (
            int(rng.integers(25, 95)),
            int(rng.integers(25, 95)),
            int(rng.integers(25, 95)),
        )
        cv2.line(fondo, (x1, y1), (x2, y2), color_obj, thickness=int(rng.integers(4, 9)))
        fondo = cv2.GaussianBlur(fondo, (7, 7), 1.8)

    if sesion == "sesion_04" and rng.random() < 0.4:
        # Cambio ligero de contraste del fondo en sesión de pruebas
        fondo = fondo * rng.uniform(0.85, 1.12)

    return np.clip(fondo, 0, 255).astype(np.uint8)


def _muestrear_color_bgr(clase: str, rng: np.random.Generator) -> tuple[int, int, int]:
    """Muestrea un color realista en HSV para la clase y lo convierte a BGR."""
    rangos = RANGOS_HSV_CLASE[clase]
    h_min, h_max, s_min, s_max, v_min, v_max = rangos[int(rng.integers(0, len(rangos)))]
    h = int(rng.integers(h_min, h_max + 1))
    s = int(rng.integers(s_min, s_max + 1))
    v = int(rng.integers(v_min, v_max + 1))
    hsv_px = np.uint8([[[h, s, v]]])
    bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr_px[0]), int(bgr_px[1]), int(bgr_px[2])


def _crear_tarjeta_con_mascara(
    clase: str, tam: int, rng: np.random.Generator, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye una tarjeta PVC realista sobre un lienzo auxiliar con su máscara binaria.

    Incluye borde blanco/gris laminado, textura de impresión, banda superior,
    ranura de porta-credencial y detalles sutiles idénticos entre clases.
    """
    lienzo = np.zeros((tam, tam, 3), dtype=np.uint8)
    mascara = np.zeros((tam, tam), dtype=np.uint8)

    escala = float(rng.uniform(cfg["escala_min"], cfg["escala_max"]))
    aspecto = float(rng.uniform(1.30, 1.62))
    w_card = int(tam * escala)
    h_card = int(w_card / aspecto)
    h_card = max(44, min(h_card, int(tam * 0.78)))

    cx = tam // 2 + int(rng.integers(-int(tam * 0.08), int(tam * 0.08) + 1))
    cy = tam // 2 + int(rng.integers(-int(tam * 0.08), int(tam * 0.08) + 1))
    x0 = max(10, cx - w_card // 2)
    y0 = max(10, cy - h_card // 2)
    x1 = min(tam - 10, x0 + w_card)
    y1 = min(tam - 10, y0 + h_card)
    w_card = x1 - x0
    h_card = y1 - y0

    radio = max(6, int(min(w_card, h_card) * 0.09))

    def dibujar_rect_redondeado(
        img: np.ndarray,
        p0: tuple[int, int],
        p1: tuple[int, int],
        r: int,
        color: tuple[int, int, int] | int,
    ) -> None:
        ax, ay = p0
        bx, by = p1
        r = min(r, (bx - ax) // 2 - 1, (by - ay) // 2 - 1)
        cv2.rectangle(img, (ax + r, ay), (bx - r, by), color, -1)
        cv2.rectangle(img, (ax, ay + r), (bx, by - r), color, -1)
        for px, py in [
            (ax + r, ay + r),
            (bx - r, ay + r),
            (ax + r, by - r),
            (bx - r, by - r),
        ]:
            cv2.circle(img, (px, py), r, color, -1)

    # Borde exterior PVC blanco/marfil
    borde_pvc = int(rng.integers(215, 245))
    color_borde = (borde_pvc - 4, borde_pvc, borde_pvc)
    dibujar_rect_redondeado(lienzo, (x0, y0), (x1, y1), radio, color_borde)
    dibujar_rect_redondeado(mascara, (x0, y0), (x1, y1), radio, 255)

    # Cuerpo principal coloreado de la tarjeta
    margen = max(3, int(min(w_card, h_card) * 0.045))
    color_bgr = _muestrear_color_bgr(clase, rng)
    dibujar_rect_redondeado(
        lienzo,
        (x0 + margen, y0 + margen),
        (x1 - margen, y1 - margen),
        max(3, radio - 2),
        color_bgr,
    )

    # Gradiente sutil de tinta impresa + textura micro-mate sobre la tarjeta
    yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float32)
    grad_tarjeta = (
        1.0
        + 0.12 * ((xx - cx) / max(w_card, 1))
        - 0.10 * ((yy - cy) / max(h_card, 1))
    )
    grano_tarjeta = rng.normal(0.0, 4.2, size=(tam, tam, 1)).astype(np.float32)
    lienzo_f = lienzo.astype(np.float32) * grad_tarjeta[:, :, None] + grano_tarjeta

    # Detalles gráficos realistas neutros (comunes a todas las clases para no sesgar)
    area_interna = mascara.copy()
    cv2.rectangle(area_interna, (0, 0), (tam, y0 + margen + 2), 0, -1)
    lienzo = np.clip(lienzo_f, 0, 255).astype(np.uint8)

    # Banda blanca superior semitransparente (etiqueta de laboratorio)
    alto_banda = max(8, int(h_card * 0.16))
    by0 = y0 + margen + 3
    by1 = min(y1 - margen - 6, by0 + alto_banda)
    if by1 > by0 + 4:
        overlay = lienzo.copy()
        cv2.rectangle(
            overlay,
            (x0 + margen + 5, by0),
            (x1 - margen - 5, by1),
            (242, 244, 246),
            -1,
        )
        lienzo = cv2.addWeighted(overlay, 0.55, lienzo, 0.45, 0)

    # Líneas simuladas de texto / código impreso en zona inferior de la tarjeta
    ly = by1 + max(6, int(h_card * 0.14))
    for factor_ancho in (0.52, 0.36):
        if ly + 4 < y1 - margen - 4:
            lx0 = x0 + margen + int(w_card * 0.10)
            lx1 = lx0 + int(w_card * factor_ancho)
            overlay = lienzo.copy()
            cv2.rectangle(overlay, (lx0, ly), (lx1, ly + 3), (245, 245, 245), -1)
            lienzo = cv2.addWeighted(overlay, 0.42, lienzo, 0.58, 0)
            ly += max(6, int(h_card * 0.09))

    # Ranura superior de porta-credencial
    slot_w = max(12, int(w_card * 0.22))
    slot_h = max(3, int(h_card * 0.045))
    sx0 = cx - slot_w // 2
    sy0 = y0 + max(2, margen // 2)
    cv2.rectangle(lienzo, (sx0, sy0), (sx0 + slot_w, sy0 + slot_h), (48, 52, 58), -1)
    cv2.rectangle(mascara, (sx0, sy0), (sx0 + slot_w, sy0 + slot_h), 0, -1)

    # Reflejo especular plástico diagonal sobre la tarjeta
    if rng.random() < 0.85:
        brillo_mask = np.zeros((tam, tam), dtype=np.float32)
        p_a = (int(rng.integers(x0, x1)), y0)
        p_b = (int(rng.integers(x0, x1)), y1)
        grosor = int(rng.integers(max(10, w_card // 6), max(18, w_card // 3)))
        cv2.line(brillo_mask, p_a, p_b, 1.0, thickness=grosor)
        brillo_mask = cv2.GaussianBlur(brillo_mask, (31, 31), 0)
        intensidad = float(rng.uniform(0.12, cfg["intensidad_brillo"]))
        tarjeta_f = lienzo.astype(np.float32)
        tarjeta_f = tarjeta_f + brillo_mask[:, :, None] * (255.0 - tarjeta_f) * intensidad
        lienzo = np.clip(tarjeta_f, 0, 255).astype(np.uint8)

    # Transformación afín (rotación) + perspectiva homográfica
    angulo = float(rng.uniform(-cfg["angulo_max"], cfg["angulo_max"]))
    M_rot = cv2.getRotationMatrix2D((tam / 2.0, tam / 2.0), angulo, 1.0)
    lienzo = cv2.warpAffine(
        lienzo, M_rot, (tam, tam), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    mascara = cv2.warpAffine(
        mascara, M_rot, (tam, tam), flags=cv2.INTER_NEAREST, borderValue=0
    )

    p_amt = cfg["perspectiva"] * tam * 0.35
    src = np.float32([[0, 0], [tam - 1, 0], [tam - 1, tam - 1], [0, tam - 1]])
    dst = src + rng.uniform(-p_amt, p_amt, size=(4, 2)).astype(np.float32)
    M_persp = cv2.getPerspectiveTransform(src, dst)
    lienzo = cv2.warpPerspective(
        lienzo, M_persp, (tam, tam), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    mascara = cv2.warpPerspective(
        mascara, M_persp, (tam, tam), flags=cv2.INTER_NEAREST, borderValue=0
    )

    return lienzo, mascara


def _componer_escena(
    fondo: np.ndarray,
    tarjeta: np.ndarray,
    mascara: np.ndarray,
    rng: np.random.Generator,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Combina tarjeta + sombra proyectada + iluminación global + ruido óptico."""
    tam = fondo.shape[0]

    # Sombra proyectada por la tarjeta sobre el escritorio
    dx = int(rng.integers(5, 14)) * (1 if rng.random() < 0.5 else -1)
    dy = int(rng.integers(6, 16))
    M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
    sombra_raw = cv2.warpAffine(mascara, M_shift, (tam, tam)).astype(np.float32) / 255.0
    sombra_blur = cv2.GaussianBlur(sombra_raw, (25, 25), 0)
    opacidad_sombra = float(rng.uniform(0.32, 0.56))
    escena = fondo.astype(np.float32) * (1.0 - opacidad_sombra * sombra_blur[:, :, None])

    # Mezcla suave en los bordes de la tarjeta (antialiasing realista)
    alfa = cv2.GaussianBlur(mascara.astype(np.float32) / 255.0, (3, 3), 0)[:, :, None]
    escena = escena * (1.0 - alfa) + tarjeta.astype(np.float32) * alfa

    # Sombra cruzada externa (p. ej. sombra de monitor o mano parcial)
    if rng.random() < cfg["prob_sombra_cruzada"]:
        yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float32)
        theta = rng.uniform(0, 2 * np.pi)
        desp = rng.uniform(-0.25 * tam, 0.25 * tam)
        proy = (xx - tam / 2.0) * np.cos(theta) + (yy - tam / 2.0) * np.sin(theta) - desp
        sombra_ext = 1.0 / (1.0 + np.exp(-proy / rng.uniform(12.0, 26.0)))
        factor_oscuridad = float(rng.uniform(0.35, 0.58))
        escena *= 1.0 - factor_oscuridad * sombra_ext[:, :, None]

    # Temperatura de color de sesión y exposición global
    b_t, g_t, r_t = cfg["temp_color"]
    exposicion = float(rng.uniform(0.84, 1.14))
    balance = np.array(
        [
            b_t * rng.uniform(0.96, 1.04),
            g_t * rng.uniform(0.96, 1.04),
            r_t * rng.uniform(0.96, 1.04),
        ],
        dtype=np.float32,
    )
    escena = escena * exposicion * balance[None, None, :]

    # Viñeteo sutil de lente
    yy, xx = np.mgrid[0:tam, 0:tam].astype(np.float32)
    r2 = ((xx - tam / 2.0) ** 2 + (yy - tam / 2.0) ** 2) / ((tam * 0.72) ** 2)
    vineteado = np.clip(1.0 - rng.uniform(0.08, 0.22) * r2, 0.70, 1.0)[:, :, None]
    escena = escena * vineteado

    # Desenfoque óptico sutil ocasional
    if rng.random() < cfg["prob_desenfoque"]:
        k = int(rng.choice([3, 5]))
        escena = cv2.GaussianBlur(escena, (k, k), rng.uniform(0.4, 1.0))

    # Ruido visual del sensor
    ruido = rng.normal(0.0, cfg["ruido_std"], size=escena.shape).astype(np.float32)
    escena = escena + ruido

    return np.clip(escena, 0, 255).astype(np.uint8)


def generar_collage_evidencia(
    rutas_muestra: dict[tuple[str, str], Path],
    ruta_salida: Path | None = None,
) -> Path:
    """Genera el collage visual de evidencia mostrando muestras del dataset simulado."""
    if ruta_salida is None:
        ruta_salida = EVIDENCIAS_DIR / "dataset.png"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(CLASES),
        len(TODAS_SESIONES),
        figsize=(12, 8.5),
        facecolor="#07080f",
    )
    fig.suptitle(
        "VISION TFLITE LAB — DATASET SIMULADO (Imágenes sintéticas OpenCV)",
        color="#f1f5f9",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        "Sin cámara física · 240 imágenes totales (20 por clase y sesión) · Sesiones 1-2: Train | Sesión 3: Val | Sesión 4: Test",
        ha="center",
        color="#a78bfa",
        fontsize=10,
    )

    for fila, clase in enumerate(CLASES):
        for col, sesion in enumerate(TODAS_SESIONES):
            ax = axes[fila, col]
            ax.set_facecolor("#111426")
            ruta_img = rutas_muestra.get((sesion, clase))
            if ruta_img and ruta_img.exists():
                img_bgr = cv2.imread(str(ruta_img), cv2.IMREAD_COLOR)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                ax.imshow(img_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#3b82f6")
                spine.set_linewidth(1.0)
            if fila == 0:
                rol = CONFIG_SESIONES[sesion]["rol"].split(" ")[0]
                ax.set_title(f"{sesion} ({rol})", color="#93c5fd", fontsize=10, pad=6)
            if col == 0:
                ax.set_ylabel(
                    f"Clase {CLASE_A_ID[clase]}: {clase}",
                    color="#f1f5f9",
                    fontsize=10,
                    fontweight="bold",
                    labelpad=8,
                )

    plt.tight_layout(rect=[0.02, 0.02, 0.99, 0.90])
    fig.savefig(ruta_salida, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return ruta_salida


def generar_dataset_completo(
    imagenes_por_clase_sesion: int = IMAGENES_POR_CLASE_SESION,
    seed: int = 42,
    limpiar_previo: bool = True,
) -> dict[str, Any]:
    """
    Genera todas las imágenes simuladas organizadas por sesión y clase.

    Retorna un diccionario resumen con conteos, rutas y metadatos del dataset simulado.
    """
    asegurar_directorios()
    rng = np.random.default_rng(seed)

    if limpiar_previo:
        for sesion in TODAS_SESIONES:
            for clase in CLASES:
                carpeta = DATASET_DIR / sesion / clase
                for archivo in carpeta.glob("*.png"):
                    archivo.unlink()

    conteos: dict[str, dict[str, int]] = {}
    rutas_muestra: dict[tuple[str, str], Path] = {}
    total_imagenes = 0

    for sesion in TODAS_SESIONES:
        cfg = CONFIG_SESIONES[sesion]
        conteos[sesion] = {}
        for clase in CLASES:
            carpeta = DATASET_DIR / sesion / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            for idx in range(1, imagenes_por_clase_sesion + 1):
                fondo = _generar_fondo_laboratorio(TAMANO_GENERACION, rng, sesion)
                tarjeta, mascara = _crear_tarjeta_con_mascara(
                    clase, TAMANO_GENERACION, rng, cfg
                )
                escena = _componer_escena(fondo, tarjeta, mascara, rng, cfg)
                nombre_archivo = f"SIM_{sesion}_{clase}_{idx:03d}.png"
                ruta_archivo = carpeta / nombre_archivo
                cv2.imwrite(str(ruta_archivo), escena)
                if idx == 1:
                    rutas_muestra[(sesion, clase)] = ruta_archivo
                total_imagenes += 1
            conteos[sesion][clase] = imagenes_por_clase_sesion

    ruta_collage = generar_collage_evidencia(rutas_muestra)

    metadata = {
        "proyecto": "VISION TFLITE LAB",
        "tipo_dataset": "DATASET SIMULADO (Imágenes sintéticas generadas con Python y OpenCV)",
        "fecha_generacion": datetime.now().isoformat(timespec="seconds"),
        "semilla": seed,
        "resolucion_generada": f"{TAMANO_GENERACION}x{TAMANO_GENERACION}",
        "imagenes_por_clase_y_sesion": imagenes_por_clase_sesion,
        "total_imagenes": total_imagenes,
        "clases": CLASE_A_ID,
        "variaciones_aplicadas": [
            "Iluminación direccional y temperatura de color por sesión",
            "Sombras proyectadas y sombras cruzadas externas",
            "Rotación 2D aleatoria (-28° a +28°)",
            "Transformación de perspectiva homográfica",
            "Variación de tamaño y posición de la tarjeta",
            "Fondos procedurales de laboratorio (madera, pizarra, melamina, tapete ESD)",
            "Ruido visual del sensor, desenfoque óptico y viñeteo",
            "Variación de tonalidad HSV y brillo especular plástico",
        ],
        "sesiones": {
            s: {
                "rol": CONFIG_SESIONES[s]["rol"],
                "iluminacion": CONFIG_SESIONES[s]["iluminacion"],
                "conteo_por_clase": conteos[s],
                "total_sesion": sum(conteos[s].values()),
            }
            for s in TODAS_SESIONES
        },
        "ruta_evidencia_collage": str(ruta_collage),
    }

    ruta_meta = DATASET_DIR / "METADATA_DATASET_SIMULADO.json"
    ruta_meta.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    resumen = generar_dataset_completo()
    print("=== DATASET SIMULADO GENERADO ===")
    print(f"Tipo: {resumen['tipo_dataset']}")
    print(f"Total imágenes: {resumen['total_imagenes']}")
    for s, info in resumen["sesiones"].items():
        print(f"  - {s} ({info['rol']}): {info['total_sesion']} imágenes -> {info['conteo_por_clase']}")
    print(f"Evidencia guardada en: {resumen['ruta_evidencia_collage']}")
