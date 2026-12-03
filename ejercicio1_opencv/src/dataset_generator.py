"""
Generador reproducible del dataset de pruebas (12 fotografías de laboratorio)
y del registro manual de referencia (48 estados esperados).

Produce:
- 4 fotografías frontales (img_01_frontal.png .. img_04_frontal.png)
- 4 fotografías oblicuas con perspectiva 3D simulada (img_05_oblicua.png .. img_08_oblicua.png)
- 4 fotografías con condiciones de iluminación desafiantes (img_09_iluminacion.png .. img_12_iluminacion.png)
- dataset/registro_manual.csv con las 48 etiquetas esperadas.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from .config import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    DATASET_DIR,
    ESTADO_LIBRE,
    ESTADO_MANTENIMIENTO,
    ESTADO_OCUPADO,
    ESTADO_SIN_SENAL,
    PUESTOS,
    REGISTRO_MANUAL_PATH,
    ZONAS_PUESTOS_CANONICAS,
)

# Colores BGR realistas de tarjetas impresas (no saturación extrema artificial)
TARJETA_COLORES_BGR = {
    ESTADO_LIBRE: (68, 178, 58),          # Verde laboratorio
    ESTADO_OCUPADO: (48, 54, 210),        # Rojo señalización
    ESTADO_MANTENIMIENTO: (42, 205, 240), # Amarillo industrial
}

# Definición reproducible de los 12 escenarios y sus 48 estados esperados
ESCENARIOS_DATASET: List[Dict] = [
    # --- 4 FRONTALES ---
    {
        "archivo": "img_01_frontal.png",
        "categoria": "Frontal",
        "descripcion": "Vista frontal estándar con iluminación uniforme de laboratorio.",
        "estados": [ESTADO_LIBRE, ESTADO_OCUPADO, ESTADO_MANTENIMIENTO, ESTADO_LIBRE],
        "vista": "frontal_estandar",
        "iluminacion": "normal",
        "seed": 101,
    },
    {
        "archivo": "img_02_frontal.png",
        "categoria": "Frontal",
        "descripcion": "Vista frontal con ligera rotación de cámara y variación cromática.",
        "estados": [ESTADO_OCUPADO, ESTADO_LIBRE, ESTADO_OCUPADO, ESTADO_MANTENIMIENTO],
        "vista": "frontal_leve",
        "iluminacion": "normal",
        "seed": 102,
    },
    {
        "archivo": "img_03_frontal.png",
        "categoria": "Frontal",
        "descripcion": "Vista frontal con puesto P02 sin tarjeta (SIN SEÑAL).",
        "estados": [ESTADO_MANTENIMIENTO, ESTADO_SIN_SENAL, ESTADO_LIBRE, ESTADO_OCUPADO],
        "vista": "frontal_estandar",
        "iluminacion": "normal",
        "seed": 103,
    },
    {
        "archivo": "img_04_frontal.png",
        "categoria": "Frontal",
        "descripcion": "Vista frontal con puesto P03 sin tarjeta (SIN SEÑAL).",
        "estados": [ESTADO_LIBRE, ESTADO_MANTENIMIENTO, ESTADO_SIN_SENAL, ESTADO_OCUPADO],
        "vista": "frontal_desplazada",
        "iluminacion": "normal",
        "seed": 104,
    },
    # --- 4 OBLICUAS ---
    {
        "archivo": "img_05_oblicua.png",
        "categoria": "Oblicua",
        "descripcion": "Toma oblicua desde el lateral izquierdo (~32 grados).",
        "estados": [ESTADO_OCUPADO, ESTADO_MANTENIMIENTO, ESTADO_LIBRE, ESTADO_LIBRE],
        "vista": "oblicua_izq",
        "iluminacion": "normal",
        "seed": 205,
    },
    {
        "archivo": "img_06_oblicua.png",
        "categoria": "Oblicua",
        "descripcion": "Toma oblicua desde el lateral derecho con ángulo picado.",
        "estados": [ESTADO_LIBRE, ESTADO_OCUPADO, ESTADO_MANTENIMIENTO, ESTADO_OCUPADO],
        "vista": "oblicua_der",
        "iluminacion": "normal",
        "seed": 206,
    },
    {
        "archivo": "img_07_oblicua.png",
        "categoria": "Oblicua",
        "descripcion": "Toma oblicua pronunciada con puesto P01 sin tarjeta.",
        "estados": [ESTADO_SIN_SENAL, ESTADO_LIBRE, ESTADO_OCUPADO, ESTADO_MANTENIMIENTO],
        "vista": "oblicua_fuerte_izq",
        "iluminacion": "leve_gradiente",
        "seed": 207,
    },
    {
        "archivo": "img_08_oblicua.png",
        "categoria": "Oblicua",
        "descripcion": "Toma oblicua en perspectiva elevada con puesto P04 sin tarjeta.",
        "estados": [ESTADO_MANTENIMIENTO, ESTADO_OCUPADO, ESTADO_LIBRE, ESTADO_SIN_SENAL],
        "vista": "oblicua_picado",
        "iluminacion": "normal",
        "seed": 208,
    },
    # --- 4 ILUMINACIÓN VARIABLE ---
    {
        "archivo": "img_09_iluminacion.png",
        "categoria": "Iluminacion",
        "descripcion": "Baja iluminación ambiental (penumbra) en mesa de laboratorio.",
        "estados": [ESTADO_LIBRE, ESTADO_OCUPADO, ESTADO_LIBRE, ESTADO_MANTENIMIENTO],
        "vista": "frontal_leve",
        "iluminacion": "oscura",
        "seed": 309,
    },
    {
        "archivo": "img_10_iluminacion.png",
        "categoria": "Iluminacion",
        "descripcion": "Iluminación cálida intensa (tungsteno) con brillo especular.",
        "estados": [ESTADO_OCUPADO, ESTADO_MANTENIMIENTO, ESTADO_OCUPADO, ESTADO_LIBRE],
        "vista": "frontal_estandar",
        "iluminacion": "calida_brillo",
        "seed": 310,
    },
    {
        "archivo": "img_11_iluminacion.png",
        "categoria": "Iluminacion",
        "descripcion": "Sombra diagonal marcada con puesto P03 sin tarjeta.",
        "estados": [ESTADO_MANTENIMIENTO, ESTADO_LIBRE, ESTADO_SIN_SENAL, ESTADO_OCUPADO],
        "vista": "frontal_leve",
        "iluminacion": "sombra_diagonal",
        "seed": 311,
    },
    {
        "archivo": "img_12_iluminacion.png",
        "categoria": "Iluminacion",
        "descripcion": "Iluminación mixta: ángulo oblicuo suave, subexposición lateral y tinte frío.",
        "estados": [ESTADO_LIBRE, ESTADO_LIBRE, ESTADO_MANTENIMIENTO, ESTADO_OCUPADO],
        "vista": "oblicua_mixta",
        "iluminacion": "fria_contraste",
        "seed": 312,
    },
]


def _dibujar_tablero_canonico(estados: List[str], rng: np.random.Generator) -> np.ndarray:
    """
    Construye el tablero físico de 4 puestos en vista canónica (1000x340).
    Incluye un marco oscuro de referencia para detección geométrica, etiquetas
    impresas de puesto y tarjetas con textura sutil y ligera variación de posición.
    """
    w, h = CANONICAL_WIDTH, CANONICAL_HEIGHT
    # Fondo del tablero (superficie acrílica blanca/gris clara con grano)
    tablero = np.full((h, w, 3), 234, dtype=np.uint8)
    ruido_base = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    tablero = np.clip(tablero.astype(np.int16) + ruido_base, 0, 255).astype(np.uint8)

    # Marco perimetral oscuro sólido (facilita identificar la placa en perspectiva)
    cv2.rectangle(tablero, (4, 4), (w - 5, h - 5), (30, 34, 40), thickness=12)
    cv2.rectangle(tablero, (18, 18), (w - 19, h - 19), (185, 190, 198), thickness=2)

    # Marcas de registro en esquinas internas
    for (cx, cy) in [(26, 26), (w - 26, 26), (w - 26, h - 26), (26, h - 26)]:
        cv2.circle(tablero, (cx, cy), 5, (45, 50, 58), -1)

    # Encabezado impreso del módulo de laboratorio
    cv2.putText(
        tablero,
        "LAB-CONTROL | PUESTOS DE TRABAJO",
        (310, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (55, 62, 72),
        2,
        cv2.LINE_AA,
    )

    for puesto, estado in zip(PUESTOS, estados):
        x1, y1, x2, y2 = ZONAS_PUESTOS_CANONICAS[puesto]
        # Ranura porta-tarjetas
        cv2.rectangle(tablero, (x1, y1), (x2, y2), (212, 216, 222), -1)
        cv2.rectangle(tablero, (x1, y1), (x2, y2), (145, 152, 162), 2)

        # Rótulo superior del puesto
        cv2.putText(
            tablero,
            puesto,
            (x1 + 78, y1 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (40, 45, 52),
            2,
            cv2.LINE_AA,
        )

        if estado == ESTADO_SIN_SENAL:
            # Ranura vacía con símbolo tenue de ausencia
            cv2.rectangle(tablero, (x1 + 22, y1 + 22), (x2 - 22, y2 - 22), (185, 190, 196), 1)
            cv2.putText(
                tablero,
                "VACIO",
                (x1 + 72, (y1 + y2) // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (150, 155, 162),
                1,
                cv2.LINE_AA,
            )
            continue

        # Tarjeta colocada con pequeña variación natural de desplazamiento y rotación
        dx = int(rng.integers(-6, 7))
        dy = int(rng.integers(-6, 7))
        angulo = float(rng.uniform(-3.0, 3.0))

        cx = (x1 + x2) // 2 + dx
        cy = (y1 + y2) // 2 + dy
        card_w = (x2 - x1) - 36
        card_h = (y2 - y1) - 36

        rect_rot = ((cx, cy), (card_w, card_h), angulo)
        box = cv2.boxPoints(rect_rot).astype(np.int32)

        # Sombra sutil debajo de la tarjeta
        box_sombra = box + np.array([5, 6], dtype=np.int32)
        cv2.fillPoly(tablero, [box_sombra], (160, 164, 170))

        # Cuerpo principal de la tarjeta con textura de cartulina
        color_bgr = TARJETA_COLORES_BGR[estado]
        mascara_card = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mascara_card, [box], 255)

        capa_color = np.zeros_like(tablero)
        capa_color[:, :] = color_bgr
        textura = rng.integers(-10, 11, size=(h, w, 3), dtype=np.int16)
        capa_color = np.clip(capa_color.astype(np.int16) + textura, 0, 255).astype(np.uint8)

        tablero[mascara_card == 255] = capa_color[mascara_card == 255]
        cv2.polylines(tablero, [box], True, (245, 245, 245), 2, cv2.LINE_AA)

    return tablero


def _generar_fondo_laboratorio(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Genera una mesa de laboratorio realista con textura sutil de madera/laminado grisáceo."""
    fondo = np.zeros((height, width, 3), dtype=np.uint8)
    # Color base gris cálido de mesón de laboratorio
    fondo[:, :] = (92, 98, 105)

    # Vetas horizontales sutiles
    y_grad = np.linspace(-12, 12, height, dtype=np.float32).reshape(-1, 1, 1)
    x_ondas = (np.sin(np.linspace(0, 18, width)) * 5).reshape(1, -1, 1)
    ruido = rng.normal(0, 5.5, size=(height, width, 3))

    mesa = fondo.astype(np.float32) + y_grad + x_ondas + ruido
    mesa = np.clip(mesa, 30, 220).astype(np.uint8)

    # Elementos discretos de escritorio en bordes (bandeja/regla) lejos de tarjetas
    cv2.rectangle(mesa, (25, height - 65), (260, height - 22), (70, 74, 80), -1)
    cv2.rectangle(mesa, (width - 210, 22), (width - 25, 62), (76, 80, 86), -1)
    return mesa


def _obtener_puntos_destino(vista: str, w_canvas: int, h_canvas: int) -> np.ndarray:
    """Define las 4 esquinas proyectadas del tablero según el tipo de toma."""
    esquinas_vistas: Dict[str, List[Tuple[int, int]]] = {
        "frontal_estandar": [(140, 190), (1140, 190), (1140, 530), (140, 530)],
        "frontal_leve": [(155, 182), (1125, 198), (1118, 536), (148, 520)],
        "frontal_desplazada": [(90, 195), (1080, 185), (1085, 525), (95, 535)],
        "oblicua_izq": [(70, 120), (880, 235), (845, 485), (55, 595)],
        "oblicua_der": [(380, 225), (1205, 115), (1225, 585), (410, 495)],
        "oblicua_fuerte_izq": [(60, 105), (920, 255), (890, 470), (45, 610)],
        "oblicua_picado": [(220, 145), (1060, 145), (1210, 575), (70, 575)],
        "oblicua_mixta": [(260, 165), (1200, 240), (1165, 525), (225, 560)],
    }
    pts = esquinas_vistas.get(vista, esquinas_vistas["frontal_estandar"])
    return np.array(pts, dtype=np.float32)


def _aplicar_iluminacion(img: np.ndarray, modo: str, rng: np.random.Generator) -> np.ndarray:
    """Aplica condiciones reales de iluminación (penumbra, tinte cálido/brillo, sombras, contraste)."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    if modo == "normal":
        # Viñeta muy suave natural de lente
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt(((X - w / 2) / (w / 2)) ** 2 + ((Y - h / 2) / (h / 2)) ** 2)
        factor = np.clip(1.04 - 0.12 * (dist ** 2), 0.85, 1.04)[:, :, None]
        out = out * factor

    elif modo == "oscura":
        # Subexposición marcada (~24%-36% de brillo) + ruido de sensor ISO alto
        grad = np.linspace(0.24, 0.36, w, dtype=np.float32).reshape(1, w, 1)
        out = out * grad + rng.normal(0, 5.5, size=out.shape)

    elif modo == "calida_brillo":
        # Luz tungsteno intensa + reflejo especular sobre centro-izquierda
        tint = np.array([0.64, 1.02, 1.28], dtype=np.float32).reshape(1, 1, 3)
        out = out * tint + 14.0
        Y, X = np.ogrid[:h, :w]
        glare = np.exp(-(((X - w * 0.42) ** 2) / (2 * 165 ** 2) + ((Y - h * 0.48) ** 2) / (2 * 110 ** 2)))
        out = out + (glare[:, :, None] * 110.0)

    elif modo == "sombra_diagonal":
        # Sombra diagonal pronunciada cruzando los puestos P01-P03
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        plano = (xx / w) * 0.9 + (yy / h) * 0.65
        sombra = np.clip((plano - 0.52) * 3.0, 0.22, 1.06)[:, :, None]
        out = out * sombra

    elif modo == "fria_contraste":
        # Luz fría lateral (azulada) + caída fuerte de intensidad hacia la izquierda
        grad = np.linspace(0.32, 1.08, w, dtype=np.float32).reshape(1, w, 1)
        tint = np.array([1.18, 0.98, 0.80], dtype=np.float32).reshape(1, 1, 3)
        out = out * grad * tint

    elif modo == "leve_gradiente":
        grad = np.linspace(0.82, 1.05, w, dtype=np.float32).reshape(1, w, 1)
        out = out * grad

    # Suavizado óptico ligero realista
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.5)
    return out


def generar_dataset(directorio_salida: Path = DATASET_DIR, sobrescribir: bool = True) -> pd.DataFrame:
    """
    Genera las 12 fotografías de prueba y el archivo registro_manual.csv (48 filas).
    Retorna el DataFrame del registro manual.
    """
    directorio_salida.mkdir(parents=True, exist_ok=True)
    w_canvas, h_canvas = 1280, 720

    pts_src = np.array(
        [
            [0, 0],
            [CANONICAL_WIDTH - 1, 0],
            [CANONICAL_WIDTH - 1, CANONICAL_HEIGHT - 1],
            [0, CANONICAL_HEIGHT - 1],
        ],
        dtype=np.float32,
    )

    registros = []

    for esc in ESCENARIOS_DATASET:
        rng = np.random.default_rng(esc["seed"])
        ruta_img = directorio_salida / esc["archivo"]

        if sobrescribir or not ruta_img.exists():
            tablero = _dibujar_tablero_canonico(esc["estados"], rng)
            fondo = _generar_fondo_laboratorio(w_canvas, h_canvas, rng)
            pts_dst = _obtener_puntos_destino(esc["vista"], w_canvas, h_canvas)

            matriz_h = cv2.getPerspectiveTransform(pts_src, pts_dst)
            tablero_warp = cv2.warpPerspective(
                tablero, matriz_h, (w_canvas, h_canvas), flags=cv2.INTER_LINEAR
            )

            # Máscara del tablero proyectado para fusionarlo con sombra sobre el mesón
            mascara = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)
            mascara_warp = cv2.warpPerspective(mascara, matriz_h, (w_canvas, h_canvas))

            # Sombra proyectada del tablero sobre la mesa
            kernel_sombra = np.ones((11, 11), np.uint8)
            sombra_shift = np.roll(mascara_warp, shift=(8, 10), axis=(0, 1))
            sombra_suave = cv2.GaussianBlur(cv2.dilate(sombra_shift, kernel_sombra), (21, 21), 8)
            alpha_sombra = (sombra_suave.astype(np.float32) / 255.0) * 0.35
            fondo = np.clip(
                fondo.astype(np.float32) * (1.0 - alpha_sombra[:, :, None]), 0, 255
            ).astype(np.uint8)

            # Composición limpia con bordes suavizados
            alpha_tablero = (cv2.GaussianBlur(mascara_warp, (3, 3), 0).astype(np.float32) / 255.0)[
                :, :, None
            ]
            escena = (
                tablero_warp.astype(np.float32) * alpha_tablero
                + fondo.astype(np.float32) * (1.0 - alpha_tablero)
            ).astype(np.uint8)

            escena_final = _aplicar_iluminacion(escena, esc["iluminacion"], rng)
            cv2.imwrite(str(ruta_img), escena_final)

        for puesto, estado in zip(PUESTOS, esc["estados"]):
            registros.append(
                {
                    "fotografia": esc["archivo"],
                    "categoria": esc["categoria"],
                    "puesto": puesto,
                    "estado_esperado": estado,
                    "descripcion": esc["descripcion"],
                }
            )

    df_registro = pd.DataFrame(registros)
    df_registro.to_csv(REGISTRO_MANUAL_PATH, index=False, encoding="utf-8-sig")
    return df_registro
