"""
VISION TFLITE LAB — Interfaz Gráfica Profesional en Streamlit.

Aplicación interactiva con diseño oscuro tecnológico (negro, violeta y azul)
para demostrar el ciclo completo de clasificación y optimización de modelos
visuales entre TensorFlow/Keras, TFLite Float32 y TFLite INT8.
"""

from __future__ import annotations

import gc
import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import ai_edge_litert
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

from conversion_tflite import (
    convertir_a_float32,
    convertir_a_int8,
    inferir_con_interprete,
    inspeccionar_modelo_tflite,
)
from entrenamiento import entrenar_modelo
from evaluacion import (
    ejecutar_segunda_prueba_optimizada,
    evaluar_todos_los_modelos,
    generar_informe_pdf,
    obtener_info_equipo,
)
from generador_dataset import generar_dataset_completo
from preprocesamiento import (
    CLASES,
    CLASE_DESCRIPCION,
    DATASET_DIR,
    EVIDENCIAS_DIR,
    IMG_SIZE,
    INFORME_DIR,
    MODELOS_DIR,
    PRESUPUESTO_MAX_KIB,
    PRESUPUESTO_MAX_MS,
    RESULTADOS_DIR,
    TODAS_SESIONES,
    asegurar_directorios,
    documentar_tensores,
    preprocesar_imagen,
)

st.set_page_config(
    page_title="VISION TFLITE LAB",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

asegurar_directorios()

OPCIONES_MODELO = ["TensorFlow / Keras", "TFLite Float32", "TFLite INT8"]


@st.cache_resource(max_entries=4)
def cargar_modelo_keras_cached(ruta_str: str, mtime: float) -> tf.keras.Model:
    """Carga y cachea el modelo Keras según la marca temporal del archivo."""
    _ = mtime
    return tf.keras.models.load_model(ruta_str)


@st.cache_resource(max_entries=6)
def cargar_interprete_tflite_cached(ruta_str: str, mtime: float) -> Interpreter:
    """Carga y cachea el intérprete LiteRT en memoria sin bloquear el archivo en disco."""
    _ = mtime
    modelo_bytes = Path(ruta_str).read_bytes()
    interprete = Interpreter(model_content=modelo_bytes)
    interprete.allocate_tensors()
    return interprete


@st.cache_data(ttl=300)
def cargar_json_cached(ruta_str: str, mtime: float) -> dict[str, Any]:
    """Lee un archivo JSON de resultados o metadatos."""
    _ = mtime
    return json.loads(Path(ruta_str).read_text(encoding="utf-8"))


@st.cache_data(ttl=300)
def cargar_csv_cached(ruta_str: str, mtime: float) -> pd.DataFrame:
    """Lee un archivo CSV de resultados."""
    _ = mtime
    return pd.read_csv(ruta_str)


def _limpiar_caches() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()
    gc.collect()


def _estado_artefactos() -> dict[str, bool]:
    return {
        "dataset": (DATASET_DIR / "sesion_04").exists()
        and any((DATASET_DIR / "sesion_04" / "LIBRE").glob("*.png")),
        "keras": (MODELOS_DIR / "model.keras").exists(),
        "float32": (MODELOS_DIR / "modelo_float32.tflite").exists(),
        "int8": (MODELOS_DIR / "modelo_int8.tflite").exists(),
        "evaluacion": (RESULTADOS_DIR / "resumen_evaluacion.json").exists(),
        "informe": (INFORME_DIR / "informe_final.pdf").exists(),
    }


def _listar_imagenes_sesion_04() -> list[Path]:
    carpeta = DATASET_DIR / "sesion_04"
    if not carpeta.exists():
        return []
    rutas: list[Path] = []
    for clase in CLASES:
        sub = carpeta / clase
        if sub.exists():
            rutas.extend(sorted(sub.glob("*.png")))
    return rutas


def _predecir_un_modelo(
    nombre_modelo: str, tensor_norm: np.ndarray
) -> dict[str, Any] | None:
    """Ejecuta inferencia individual sobre una imagen preprocesada (96x96x3 float32)."""
    if nombre_modelo == "TensorFlow / Keras":
        ruta = MODELOS_DIR / "model.keras"
        if not ruta.exists():
            return None
        modelo = cargar_modelo_keras_cached(str(ruta), ruta.stat().st_mtime)
        x_in = tf.convert_to_tensor(np.expand_dims(tensor_norm, axis=0), dtype=tf.float32)
        t0 = time.perf_counter()
        probs = modelo(x_in, training=False).numpy()[0]
        lat_ms = (time.perf_counter() - t0) * 1000.0
    elif nombre_modelo == "TFLite Float32":
        ruta = MODELOS_DIR / "modelo_float32.tflite"
        if not ruta.exists():
            return None
        interp = cargar_interprete_tflite_cached(str(ruta), ruta.stat().st_mtime)
        t0 = time.perf_counter()
        probs = inferir_con_interprete(interp, tensor_norm)
        lat_ms = (time.perf_counter() - t0) * 1000.0
    else:
        ruta = MODELOS_DIR / "modelo_int8.tflite"
        if not ruta.exists():
            return None
        interp = cargar_interprete_tflite_cached(str(ruta), ruta.stat().st_mtime)
        t0 = time.perf_counter()
        probs = inferir_con_interprete(interp, tensor_norm)
        lat_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.asarray(probs, dtype=np.float32)
    idx = int(np.argmax(probs))
    return {
        "modelo": nombre_modelo,
        "clase": CLASES[idx],
        "confianza_pct": float(probs[idx]) * 100.0,
        "latencia_ms": lat_ms,
        "probabilidades": {CLASES[i]: float(probs[i]) * 100.0 for i in range(len(CLASES))},
        "tamano_kib": ruta.stat().st_size / 1024.0,
    }


def _construir_paquete_evidencias_zip() -> bytes:
    """Empaqueta evidencias, resultados, modelos TFLite e informe PDF en un ZIP descargable."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for carpeta in (EVIDENCIAS_DIR, RESULTADOS_DIR, INFORME_DIR, MODELOS_DIR):
            if carpeta.exists():
                for archivo in sorted(carpeta.rglob("*")):
                    if archivo.is_file():
                        zf.write(archivo, arcname=str(archivo.relative_to(MODELOS_DIR.parent)))
    buf.seek(0)
    return buf.getvalue()


def _badge_clase(clase: str) -> None:
    mapa = {
        "LIBRE": ("LIBRE — Tarjeta verde", "green", ":material/check_circle:"),
        "OCUPADO": ("OCUPADO — Tarjeta roja", "red", ":material/cancel:"),
        "MANTENIMIENTO": (
            "MANTENIMIENTO — Tarjeta amarilla",
            "yellow",
            ":material/build:",
        ),
    }
    texto, color, icono = mapa.get(clase, (clase, "violet", ":material/help:"))
    st.badge(texto, color=color, icon=icono)


# ==============================================================================
# PANEL SUPERIOR
# ==============================================================================
estado = _estado_artefactos()
todo_listo = all(estado.values())
litert_ver = getattr(ai_edge_litert, "__version__", "instalado")

with st.container(border=True):
    col_titulo, col_estado = st.columns([3, 2], vertical_alignment="center")
    with col_titulo:
        st.title(":material/biotech: VISION TFLITE LAB")
        st.caption(
            "Sistema académico de clasificación visual de tarjetas de laboratorio y optimización "
            "comparativa entre TensorFlow/Keras, TFLite Float32 y Cuantización INT8."
        )
    with col_estado:
        with st.container(horizontal=True, horizontal_alignment="right"):
            if todo_listo:
                st.badge("Sistema operativo · Flujo completo", color="green", icon=":material/verified:")
            elif estado["dataset"] and estado["keras"]:
                st.badge("Modelos parcialmente listos", color="blue", icon=":material/memory:")
            else:
                st.badge("Pendiente de entrenamiento", color="orange", icon=":material/pending:")

    with st.grid(4, gap="small"):
        st.metric(
            "Estado del sistema",
            "Listo" if todo_listo else "En configuración",
            border=True,
            height="stretch",
        )
        st.metric(
            "TensorFlow",
            f"v{tf.__version__}",
            border=True,
            height="stretch",
        )
        st.metric(
            "LiteRT (TFLite)",
            f"v{litert_ver}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Presupuesto límite",
            f"{PRESUPUESTO_MAX_KIB:.0f} KiB · {PRESUPUESTO_MAX_MS:.0f} ms",
            border=True,
            height="stretch",
        )


# ==============================================================================
# BARRA DE ACCIONES DEL LABORATORIO (BOTONES FUNCIONALES)
# ==============================================================================
with st.container(border=True):
    st.subheader(":material/tune: Controles del laboratorio paso a paso")
    st.caption(
        "Ejecute cada etapa secuencialmente para generar el dataset simulado, entrenar la CNN, "
        "convertir a Float32/INT8, evaluar en Sesión 04 y exportar el paquete de evidencias."
    )
    cols_r1 = st.columns(4, gap="small")
    with cols_r1[0]:
        btn_dataset = st.button(
            "Generar dataset",
            key="btn_generar_dataset",
            icon=":material/collections:",
            width="stretch",
        )
    with cols_r1[1]:
        btn_entrenar = st.button(
            "Entrenar modelo",
            key="btn_entrenar_modelo",
            icon=":material/model_training:",
            width="stretch",
        )
    with cols_r1[2]:
        btn_f32 = st.button(
            "Convertir a Float32",
            key="btn_convertir_f32",
            icon=":material/transform:",
            width="stretch",
        )
    with cols_r1[3]:
        btn_int8 = st.button(
            "Cuantizar a INT8",
            key="btn_cuantizar_int8",
            icon=":material/compress:",
            width="stretch",
        )

    cols_r2 = st.columns(3, gap="small")
    with cols_r2[0]:
        btn_evaluar = st.button(
            "Evaluar modelos",
            key="btn_evaluar_modelos",
            icon=":material/speed:",
            width="stretch",
        )
    with cols_r2[1]:
        btn_comparar = st.button(
            "Comparar resultados",
            key="btn_comparar_resultados",
            icon=":material/analytics:",
            type="primary",
            width="stretch",
        )
    with cols_r2[2]:
        btn_exportar = st.button(
            "Exportar evidencias",
            key="btn_exportar_evidencias",
            icon=":material/ios_share:",
            width="stretch",
        )

    if st.session_state.get("ultimo_mensaje_accion"):
        st.success(
            st.session_state["ultimo_mensaje_accion"],
            icon=":material/check_circle:",
        )

    if btn_dataset:
        _limpiar_caches()
        with st.status("Generando dataset simulado con OpenCV (240 imágenes)...", expanded=True) as s:
            meta = generar_dataset_completo()
            _limpiar_caches()
            msg = f"Dataset simulado generado: {meta['total_imagenes']} imágenes en 4 sesiones (20 por clase y sesión)."
            s.update(label=msg, state="complete")
        st.session_state["ultimo_mensaje_accion"] = msg
        st.rerun()

    if btn_entrenar:
        if not _estado_artefactos()["dataset"]:
            st.warning("Primero genere el dataset simulado.", title="Dataset requerido")
        else:
            _limpiar_caches()
            with st.status("Entrenando CNN compacta (Sesiones 1-2 train, Sesión 3 val)...", expanded=True) as s:
                res_ent = entrenar_modelo()
                _limpiar_caches()
                msg = (
                    f"Entrenamiento completado ({res_ent['epocas_ejecutadas']} épocas) · "
                    f"Val (Sesión 3): {res_ent['precision_mejor_val']}% · "
                    f"Test aislado (Sesión 4): {res_ent['precision_prueba_sesion_04']}% · "
                    f"model.keras: {res_ent['tamano_keras_kib']} KiB."
                )
                s.update(label=msg, state="complete")
            st.session_state["ultimo_mensaje_accion"] = msg
            st.rerun()

    if btn_f32:
        if not _estado_artefactos()["keras"]:
            st.warning("Primero entrene el modelo Keras.", title="Modelo Keras requerido")
        else:
            _limpiar_caches()
            with st.status("Convirtiendo a TFLite Float32...", expanded=True) as s:
                res_f32 = convertir_a_float32()
                _limpiar_caches()
                msg = (
                    f"modelo_float32.tflite exportado ({res_f32['tamano_kib']} KiB) · "
                    f"Entrada {res_f32['entrada']['dtype']} {res_f32['entrada']['forma']}."
                )
                s.update(label=msg, state="complete")
            st.session_state["ultimo_mensaje_accion"] = msg
            st.rerun()

    if btn_int8:
        if not _estado_artefactos()["keras"]:
            st.warning("Primero entrene el modelo Keras.", title="Modelo Keras requerido")
        else:
            _limpiar_caches()
            with st.status("Cuantizando a TFLite INT8 con calibración representativa...", expanded=True) as s:
                res_i8 = convertir_a_int8()
                _limpiar_caches()
                msg = (
                    f"modelo_int8.tflite cuantizado ({res_i8['tamano_kib']} KiB) · "
                    f"Entrada int8 (scale={res_i8['entrada']['escala']:.6f}, zp={res_i8['entrada']['punto_cero']})."
                )
                s.update(label=msg, state="complete")
            st.session_state["ultimo_mensaje_accion"] = msg
            st.rerun()

    if btn_evaluar:
        est_act = _estado_artefactos()
        if not (est_act["keras"] and est_act["float32"] and est_act["int8"]):
            st.warning(
                "Asegúrese de tener `model.keras`, `modelo_float32.tflite` y `modelo_int8.tflite` antes de evaluar.",
                title="Modelos faltantes",
            )
        else:
            _limpiar_caches()
            with st.status("Evaluando los tres modelos sobre las 60 imágenes de Sesión 04...", expanded=True) as s:
                res_eval = evaluar_todos_los_modelos()
                _limpiar_caches()
                cumplen_txt = ", ".join(res_eval["presupuesto"]["modelos_que_cumplen_ambos"]) or "Ninguno"
                msg = f"Evaluación en Sesión 04 completada (60 imágenes). Cumplen presupuesto (≤256 KiB y ≤100 ms): {cumplen_txt}."
                s.update(label=msg, state="complete")
            st.session_state["ultimo_mensaje_accion"] = msg
            st.rerun()

    if btn_comparar:
        est_act = _estado_artefactos()
        if not est_act["evaluacion"]:
            if not (est_act["keras"] and est_act["float32"] and est_act["int8"]):
                st.warning(
                    "Primero genere y convierta los tres modelos para poder compararlos.",
                    title="Modelos requeridos",
                )
            else:
                _limpiar_caches()
                with st.status("Ejecutando evaluación y comparación de los 3 modelos...", expanded=True) as s:
                    res_eval = evaluar_todos_los_modelos()
                    _limpiar_caches()
                    s.update(label="Comparación actualizada.", state="complete")
                st.session_state["vista_panel_inferior"] = "Comparación interactiva"
                cumplen_txt = ", ".join(res_eval["presupuesto"]["modelos_que_cumplen_ambos"]) or "Ninguno"
                st.session_state["ultimo_mensaje_accion"] = (
                    f"Comparación actualizada en el panel inferior · Cumplen presupuesto: {cumplen_txt}."
                )
                st.rerun()
        else:
            res_eval = cargar_json_cached(
                str(RESULTADOS_DIR / "resumen_evaluacion.json"),
                (RESULTADOS_DIR / "resumen_evaluacion.json").stat().st_mtime,
            )
            m_list = {m["Modelo"]: m for m in res_eval["metricas"]}
            k = m_list["TensorFlow / Keras"]
            f32 = m_list["TFLite Float32"]
            i8 = m_list["TFLite INT8"]
            st.session_state["vista_panel_inferior"] = "Comparación interactiva"
            st.session_state["ultimo_mensaje_accion"] = (
                f"Comparación activa — Keras: {k['Tamano_KiB']:.1f} KiB ({k['Precision_Porcentaje']}%, {k['Tiempo_Medio_ms']:.2f} ms) | "
                f"Float32: {f32['Tamano_KiB']:.1f} KiB ({f32['Precision_Porcentaje']}%, {f32['Tiempo_Medio_ms']:.2f} ms) | "
                f"INT8: {i8['Tamano_KiB']:.1f} KiB ({i8['Precision_Porcentaje']}%, {i8['Tiempo_Medio_ms']:.2f} ms)."
            )
            st.rerun()

    if btn_exportar:
        est_act = _estado_artefactos()
        if not est_act["evaluacion"] and not (est_act["keras"] and est_act["float32"] and est_act["int8"]):
            st.warning("Ejecute entrenamiento, conversión y evaluación antes de exportar evidencias.", title="Sin resultados")
        else:
            _limpiar_caches()
            with st.status("Generando informe académico PDF y paquete de evidencias...", expanded=True) as s:
                if not est_act["evaluacion"]:
                    evaluar_todos_los_modelos()
                pdf_out = generar_informe_pdf()
                _limpiar_caches()
                msg = (
                    f"Evidencias exportadas: {pdf_out.name} ({pdf_out.stat().st_size / 1024.0:.1f} KiB), "
                    "metricas.csv, predicciones.csv, gráficas PNG y paquete ZIP disponibles abajo."
                )
                s.update(label=msg, state="complete")
            st.session_state["paquete_exportado"] = True
            st.session_state["ultimo_mensaje_accion"] = msg
            st.rerun()

    if st.session_state.get("paquete_exportado") or _estado_artefactos()["informe"]:
        with st.container(horizontal=True, vertical_alignment="center"):
            ruta_pdf = INFORME_DIR / "informe_final.pdf"
            if ruta_pdf.exists():
                st.download_button(
                    "Descargar informe_final.pdf",
                    data=ruta_pdf.read_bytes(),
                    file_name="informe_final.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    key="dl_pdf",
                )
            ruta_m_csv = RESULTADOS_DIR / "metricas.csv"
            if ruta_m_csv.exists():
                st.download_button(
                    "Descargar metricas.csv",
                    data=ruta_m_csv.read_bytes(),
                    file_name="metricas.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                    key="dl_csv",
                )
            if _estado_artefactos()["evaluacion"]:
                st.download_button(
                    "Descargar paquete ZIP de evidencias",
                    data=_construir_paquete_evidencias_zip(),
                    file_name="vision_tflite_lab_evidencias.zip",
                    mime="application/zip",
                    icon=":material/folder_zip:",
                    key="dl_zip",
                )


# ==============================================================================
# PANEL IZQUIERDO Y PANEL CENTRAL (CLASIFICACIÓN EN VIVO)
# ==============================================================================
col_izq, col_cen = st.columns([5, 7], gap="medium")

imagen_rgb_cargada: np.ndarray | None = None
origen_imagen_texto = ""

with col_izq:
    with st.container(border=True):
        st.subheader(":material/image_search: Entrada y preprocesamiento")

        archivo_subido = st.file_uploader(
            "Cargar imagen de tarjeta (PNG, JPG)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="uploader_tarjeta",
        )

        muestras_s04 = _listar_imagenes_sesion_04()
        opciones_muestra = ["(Ninguna seleccionada)"] + [
            f"{p.parent.name} / {p.name}" for p in muestras_s04
        ]
        sel_muestra = st.selectbox(
            "O seleccionar muestra simulada de prueba (Sesión 04)",
            options=opciones_muestra,
            index=1 if len(opciones_muestra) > 1 else 0,
            key="select_muestra_s04",
        )

        if archivo_subido is not None:
            with Image.open(archivo_subido) as im:
                imagen_rgb_cargada = np.array(im.convert("RGB"), dtype=np.uint8)
            origen_imagen_texto = f"Archivo subido: {archivo_subido.name}"
        elif sel_muestra != "(Ninguna seleccionada)":
            clase_sel, nombre_sel = sel_muestra.split(" / ", 1)
            ruta_sel = DATASET_DIR / "sesion_04" / clase_sel / nombre_sel
            if ruta_sel.exists():
                with Image.open(ruta_sel) as im:
                    imagen_rgb_cargada = np.array(im.convert("RGB"), dtype=np.uint8)
                origen_imagen_texto = f"Sesión 04 (dataset simulado) · Etiqueta real: {clase_sel}"

        modelo_activo = st.segmented_control(
            "Seleccionar modelo de clasificación",
            options=OPCIONES_MODELO,
            default="TFLite INT8",
            key="modelo_seleccionado",
        )
        if not modelo_activo:
            modelo_activo = "TFLite INT8"

        if imagen_rgb_cargada is not None:
            tensor_norm, img_96_rgb = preprocesar_imagen(imagen_rgb_cargada, desde_bgr=False)
            c_orig, c_proc = st.columns(2, gap="small")
            with c_orig:
                st.caption("Imagen original")
                st.image(
                    imagen_rgb_cargada,
                    alt="Imagen original cargada para clasificar el estado del puesto",
                    width="stretch",
                )
            with c_proc:
                st.caption(f"Procesada ({IMG_SIZE[0]}×{IMG_SIZE[1]} RGB)")
                st.image(
                    img_96_rgb,
                    alt="Imagen preprocesada redimensionada a 96 por 96 píxeles en RGB",
                    width="stretch",
                )
            st.caption(
                f"{origen_imagen_texto} · Tensor float32 {tensor_norm.shape} en [{tensor_norm.min():.2f}, {tensor_norm.max():.2f}]"
            )
        else:
            tensor_norm = None
            st.info(
                "Cargue una imagen o genere el dataset simulado para seleccionar una tarjeta de prueba.",
                title="Esperando imagen",
            )

with col_cen:
    with st.container(border=True):
        st.subheader(":material/psychology: Clasificación y comparación en vivo")

        if tensor_norm is None:
            st.caption("Seleccione o cargue una imagen en el panel izquierdo para ejecutar inferencia.")
        else:
            resultados_vivo: dict[str, dict[str, Any]] = {}
            for nom in OPCIONES_MODELO:
                r = _predecir_un_modelo(nom, tensor_norm)
                if r is not None:
                    resultados_vivo[nom] = r

            pred_principal = resultados_vivo.get(modelo_activo)
            if pred_principal is None:
                st.warning(
                    f"El modelo '{modelo_activo}' aún no ha sido generado. Use los botones superiores.",
                    title="Modelo no disponible",
                )
            else:
                clase_pred = pred_principal["clase"]
                confianza = pred_principal["confianza_pct"]

                _badge_clase(clase_pred)
                st.caption(CLASE_DESCRIPCION.get(clase_pred, ""))

                m1, m2, m3 = st.columns(3, gap="small")
                m1.metric("Estado predicho", clase_pred, border=True, height="stretch")
                m2.metric("Confianza", f"{confianza:.2f}%", border=True, height="stretch")
                m3.metric(
                    "Latencia inferencia",
                    f"{pred_principal['latencia_ms']:.2f} ms",
                    border=True,
                    height="stretch",
                )

                st.progress(
                    min(max(confianza / 100.0, 0.0), 1.0),
                    text=f"Indicador de confianza ({modelo_activo}): {confianza:.2f}%",
                )

                # Probabilidades de las tres clases
                df_probs = pd.DataFrame(
                    {
                        "Clase": CLASES,
                        "Probabilidad (%)": [
                            round(pred_principal["probabilidades"][c], 2) for c in CLASES
                        ],
                    }
                )
                chart_probs = (
                    alt.Chart(df_probs)
                    .mark_bar(cornerRadiusEnd=6)
                    .encode(
                        x=alt.X("Probabilidad (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Clase:N", sort=CLASES, title=None),
                        color=alt.Color(
                            "Clase:N",
                            scale=alt.Scale(
                                domain=["LIBRE", "OCUPADO", "MANTENIMIENTO"],
                                range=["#22c55e", "#ef4444", "#eab308"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Clase:N", alt.Tooltip("Probabilidad (%):Q", format=".2f")],
                    )
                    .properties(height=155, title=f"Probabilidades por clase ({modelo_activo})")
                )
                st.altair_chart(
                    chart_probs,
                    alt="Gráfica de barras con las probabilidades de LIBRE, OCUPADO y MANTENIMIENTO",
                )

            if resultados_vivo:
                st.markdown("**Comparación de predicciones entre los tres modelos**")
                filas_cmp = []
                for nom in OPCIONES_MODELO:
                    r = resultados_vivo.get(nom)
                    if r:
                        filas_cmp.append(
                            {
                                "Modelo": r["modelo"],
                                "Predicción": r["clase"],
                                "Confianza (%)": round(r["confianza_pct"], 2),
                                "Latencia (ms)": round(r["latencia_ms"], 3),
                                "Tamaño (KiB)": round(r["tamano_kib"], 2),
                            }
                        )
                st.dataframe(
                    pd.DataFrame(filas_cmp),
                    hide_index=True,
                    column_config={
                        "Confianza (%)": st.column_config.ProgressColumn(
                            "Confianza (%)", min_value=0, max_value=100, format="%.2f%%"
                        ),
                        "Latencia (ms)": st.column_config.NumberColumn("Latencia (ms)", format="%.3f ms"),
                        "Tamaño (KiB)": st.column_config.NumberColumn("Tamaño (KiB)", format="%.2f KiB"),
                    },
                    alt="Comparación en vivo de predicciones y tiempos entre Keras, TFLite Float32 y TFLite INT8",
                )


# ==============================================================================
# PANEL INFERIOR (MÉTRICAS, PRESUPUESTO, TABLA COMPARATIVA Y GRÁFICAS)
# ==============================================================================
with st.container(border=True):
    st.subheader(":material/analytics: Panel inferior — Evaluación comparativa y presupuesto de recursos")

    ruta_resumen = RESULTADOS_DIR / "resumen_evaluacion.json"
    ruta_metricas = RESULTADOS_DIR / "metricas.csv"

    if not ruta_resumen.exists() or not ruta_metricas.exists():
        st.info(
            "Aún no hay una evaluación comparativa registrada. Haga clic en **Evaluar modelos** para ejecutar las pruebas en Sesión 04.",
            title="Evaluación pendiente",
        )
    else:
        resumen = cargar_json_cached(str(ruta_resumen), ruta_resumen.stat().st_mtime)
        df_metricas = cargar_csv_cached(str(ruta_metricas), ruta_metricas.stat().st_mtime)

        m_k = df_metricas[df_metricas["Modelo"] == "TensorFlow / Keras"].iloc[0]
        m_f32 = df_metricas[df_metricas["Modelo"] == "TFLite Float32"].iloc[0]
        m_i8 = df_metricas[df_metricas["Modelo"] == "TFLite INT8"].iloc[0]
        cumplen = resumen["presupuesto"]["modelos_que_cumplen_ambos"]

        with st.grid(4, gap="small"):
            st.metric(
                "Tamaño INT8 vs Float32",
                f"{m_i8['Tamano_KiB']:.2f} KiB",
                delta=f"-{m_f32['Tamano_KiB'] - m_i8['Tamano_KiB']:.1f} KiB vs Float32",
                delta_color="normal",
                border=True,
                height="stretch",
            )
            st.metric(
                "Precisión Sesión 04 (INT8)",
                f"{m_i8['Precision_Porcentaje']:.2f}%",
                delta=f"{m_i8['Aciertos']}/{m_i8['Imagenes_Evaluadas']} aciertos",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Latencia media (INT8)",
                f"{m_i8['Tiempo_Medio_ms']:.3f} ms",
                delta=f"Keras: {m_k['Tiempo_Medio_ms']:.2f} ms",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Cumplen ≤256 KiB y ≤100 ms",
                ", ".join(cumplen) if cumplen else "Ninguno",
                delta="Presupuesto verificado" if cumplen else "Requiere optimización",
                delta_color="normal" if cumplen else "inverse",
                border=True,
                height="stretch",
            )

        st.markdown("**Tabla comparativa oficial (60 imágenes de Sesión 04, mismo equipo)**")
        st.dataframe(
            df_metricas,
            hide_index=True,
            column_config={
                "Tamano_KiB": st.column_config.NumberColumn("Tamaño (KiB)", format="%.2f KiB"),
                "Precision_Porcentaje": st.column_config.ProgressColumn(
                    "Precisión (%)", min_value=0, max_value=100, format="%.2f%%"
                ),
                "Tiempo_Medio_ms": st.column_config.NumberColumn("Media (ms)", format="%.3f ms"),
                "Tiempo_Min_ms": st.column_config.NumberColumn("Mín (ms)", format="%.3f ms"),
                "Tiempo_Max_ms": st.column_config.NumberColumn("Máx (ms)", format="%.3f ms"),
                "Cumple_Tamano_256KiB": st.column_config.TextColumn("≤ 256 KiB"),
                "Cumple_Latencia_100ms": st.column_config.TextColumn("≤ 100 ms"),
                "Cumple_Presupuesto_Completo": st.column_config.TextColumn("Presupuesto OK"),
            },
            alt="Tabla comparativa de tamaño, aciertos, precisión y latencia de los tres modelos",
        )

        vista_grafica = st.segmented_control(
            "Vista de resultados y evidencias",
            options=[
                "Comparación interactiva",
                "Matrices de confusión y entrenamiento",
                "Inspección TFLite y hardware",
                "Predicciones detalladas y guía",
            ],
            default="Comparación interactiva",
            key="vista_panel_inferior",
        )
        if not vista_grafica:
            vista_grafica = "Comparación interactiva"

        if vista_grafica == "Comparación interactiva":
            g1, g2, g3 = st.columns(3, gap="small")
            with g1:
                c_tam = (
                    alt.Chart(df_metricas)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Modelo:N", title=None, axis=alt.Axis(labelAngle=-12)),
                        y=alt.Y("Tamano_KiB:Q", title="Tamaño (KiB)"),
                        color=alt.Color("Modelo:N", legend=None),
                        tooltip=["Modelo:N", alt.Tooltip("Tamano_KiB:Q", format=".2f")],
                    )
                    .properties(height=250, title="Tamaño vs límite 256 KiB")
                )
                regla_kib = (
                    alt.Chart(pd.DataFrame({"y": [PRESUPUESTO_MAX_KIB]}))
                    .mark_rule(color="#ef4444", strokeDash=[5, 4], strokeWidth=2)
                    .encode(y="y:Q")
                )
                st.altair_chart(
                    c_tam + regla_kib,
                    alt="Comparación de tamaño en KiB frente al límite de 256 KiB",
                )

            with g2:
                c_prec = (
                    alt.Chart(df_metricas)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Modelo:N", title=None, axis=alt.Axis(labelAngle=-12)),
                        y=alt.Y(
                            "Precision_Porcentaje:Q",
                            title="Precisión (%)",
                            scale=alt.Scale(domain=[0, 105]),
                        ),
                        color=alt.Color("Modelo:N", legend=None),
                        tooltip=[
                            "Modelo:N",
                            alt.Tooltip("Precision_Porcentaje:Q", format=".2f"),
                            "Aciertos:Q",
                        ],
                    )
                    .properties(height=250, title="Precisión en Sesión 04 (%)")
                )
                st.altair_chart(
                    c_prec,
                    alt="Precisión porcentual de los tres modelos en la sesión 04",
                )

            with g3:
                c_lat = (
                    alt.Chart(df_metricas)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Modelo:N", title=None, axis=alt.Axis(labelAngle=-12)),
                        y=alt.Y("Tiempo_Medio_ms:Q", title="Latencia media (ms)"),
                        color=alt.Color("Modelo:N", legend=None),
                        tooltip=[
                            "Modelo:N",
                            alt.Tooltip("Tiempo_Medio_ms:Q", format=".3f"),
                            alt.Tooltip("Tiempo_Min_ms:Q", format=".3f"),
                            alt.Tooltip("Tiempo_Max_ms:Q", format=".3f"),
                        ],
                    )
                    .properties(height=250, title="Latencia media vs límite 100 ms")
                )
                regla_ms = (
                    alt.Chart(pd.DataFrame({"y": [PRESUPUESTO_MAX_MS]}))
                    .mark_rule(color="#ef4444", strokeDash=[5, 4], strokeWidth=2)
                    .encode(y="y:Q")
                )
                st.altair_chart(
                    c_lat + regla_ms,
                    alt="Comparación de latencia media por imagen frente al límite de 100 ms",
                )

            ruta_comp_img = EVIDENCIAS_DIR / "comparacion.png"
            if ruta_comp_img.exists():
                st.image(
                    str(ruta_comp_img),
                    caption="Gráfico consolidado guardado en evidencias/comparacion.png",
                    alt="Gráfico comparativo de tamaño, precisión y latencia de los tres modelos",
                    width="stretch",
                )

        elif vista_grafica == "Matrices de confusión y entrenamiento":
            c_ev1, c_ev2 = st.columns(2, gap="medium")
            with c_ev1:
                ruta_ent = EVIDENCIAS_DIR / "entrenamiento.png"
                if ruta_ent.exists():
                    st.image(
                        str(ruta_ent),
                        caption="Curvas de entrenamiento y validación (Sesiones 1-3)",
                        alt="Gráficas de precisión y pérdida durante el entrenamiento de la CNN",
                        width="stretch",
                    )
                ruta_ds = EVIDENCIAS_DIR / "dataset.png"
                if ruta_ds.exists():
                    st.image(
                        str(ruta_ds),
                        caption="Muestra del dataset simulado (240 imágenes)",
                        alt="Mosaico del dataset simulado de tarjetas verdes, rojas y amarillas",
                        width="stretch",
                    )
            with c_ev2:
                ruta_cm = RESULTADOS_DIR / "matriz_confusion.png"
                if ruta_cm.exists():
                    st.image(
                        str(ruta_cm),
                        caption="Matrices de confusión en Sesión 04",
                        alt="Matrices de confusión lado a lado para Keras, TFLite Float32 y TFLite INT8",
                        width="stretch",
                    )
                ruta_cl = EVIDENCIAS_DIR / "clasificacion.png"
                if ruta_cl.exists():
                    st.image(
                        str(ruta_cl),
                        caption="Evidencia de clasificación en Sesión 04",
                        alt="Muestras de tarjetas de prueba clasificadas por los tres modelos",
                        width="stretch",
                    )

        elif vista_grafica == "Inspección TFLite y hardware":
            insp_f32 = resumen["inspeccion_tflite"]["float32"]
            insp_i8 = resumen["inspeccion_tflite"]["int8"]
            eq = resumen["equipo"]

            st.markdown("**Inspección de tensores TFLite (LiteRT)**")
            df_tens = pd.DataFrame(
                [
                    {
                        "Modelo": "TFLite Float32",
                        "Tensor": "Entrada",
                        "Forma": str(insp_f32["entrada"]["forma"]),
                        "Dtype": insp_f32["entrada"]["dtype"],
                        "Escala": insp_f32["entrada"]["escala"],
                        "Punto cero": insp_f32["entrada"]["punto_cero"],
                    },
                    {
                        "Modelo": "TFLite Float32",
                        "Tensor": "Salida",
                        "Forma": str(insp_f32["salida"]["forma"]),
                        "Dtype": insp_f32["salida"]["dtype"],
                        "Escala": insp_f32["salida"]["escala"],
                        "Punto cero": insp_f32["salida"]["punto_cero"],
                    },
                    {
                        "Modelo": "TFLite INT8",
                        "Tensor": "Entrada",
                        "Forma": str(insp_i8["entrada"]["forma"]),
                        "Dtype": insp_i8["entrada"]["dtype"],
                        "Escala": insp_i8["entrada"]["escala"],
                        "Punto cero": insp_i8["entrada"]["punto_cero"],
                    },
                    {
                        "Modelo": "TFLite INT8",
                        "Tensor": "Salida",
                        "Forma": str(insp_i8["salida"]["forma"]),
                        "Dtype": insp_i8["salida"]["dtype"],
                        "Escala": insp_i8["salida"]["escala"],
                        "Punto cero": insp_i8["salida"]["punto_cero"],
                    },
                ]
            )
            st.dataframe(
                df_tens,
                hide_index=True,
                alt="Parámetros de entrada y salida de los modelos Float32 e INT8",
            )

            st.markdown("**Características del equipo de medición y preprocesamiento**")
            c_hw, c_prep = st.columns(2, gap="medium")
            with c_hw:
                st.json(eq)
            with c_prep:
                st.json(documentar_tensores())

            if st.button(
                "Ejecutar benchmark adicional CNN Ultra-Compacta (64×64 SeparableConv2D)",
                key="btn_segunda_prueba",
                icon=":material/rocket_launch:",
            ):
                with st.status("Entrenando y comparando segunda arquitectura optimizada (64×64)...") as s:
                    sp = ejecutar_segunda_prueba_optimizada()
                    st.session_state["segunda_prueba_manual"] = sp
                    s.update(label="Segunda prueba optimizada completada.", state="complete")

            sp_mostrar = st.session_state.get("segunda_prueba_manual") or resumen[
                "presupuesto"
            ].get("segunda_prueba_optimizada")
            if sp_mostrar:
                st.markdown("**Resultado de arquitectura ultra-compacta (Optimización adicional)**")
                st.json(sp_mostrar)

        else:
            ruta_pred = RESULTADOS_DIR / "predicciones.csv"
            if ruta_pred.exists():
                df_pred = cargar_csv_cached(str(ruta_pred), ruta_pred.stat().st_mtime)
                st.dataframe(
                    df_pred,
                    hide_index=True,
                    alt="Predicciones individuales de los tres modelos sobre las 60 imágenes de Sesión 04",
                )
            with st.container(border=True):
                st.markdown("**Guía didáctica paso a paso para estudiantes**")
                st.markdown(
                    """
1. **Generación simulada (OpenCV):** Se crean 240 fotografías sintéticas de tarjetas PVC verdes (`LIBRE`), rojas (`OCUPADO`) y amarillas (`MANTENIMIENTO`) con variaciones de luz, sombras, perspectiva y ruido en 4 sesiones independientes.
2. **Preprocesamiento (96×96 RGB):** Todas las imágenes se convierten de BGR a RGB, se redimensionan a `96×96` y se normalizan a `float32` en `[0.0, 1.0]`.
3. **Entrenamiento aislado:** La CNN compacta aprende solo con Sesiones 01 y 02 (120 imágenes), valida con Sesión 03 (60 imágenes) y **nunca** ve Sesión 04 hasta el examen final.
4. **Conversión Float32 vs Cuantización INT8:** Float32 conserva pesos de 32 bits; INT8 calibra los rangos dinámicos con imágenes de entrenamiento y comprime pesos y activaciones a 8 bits (`int8`), reduciendo el tamaño en ~3.5× para cumplir el límite de **256 KiB** y **100 ms**.
"""
                )
