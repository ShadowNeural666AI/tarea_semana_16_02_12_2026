"""Dashboard Unificado de Control · Semana 16 (4 Ejercicios).

- Todos los ejercicios inician APAGADOS para evitar sobrecalentamiento de CPU.
- Muestra simultáneamente los 4 proyectos con su interruptor ON/OFF individual.
- Incluye 4 navegadores web interactivos dedicados (uno para cada ejercicio).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from hub_gestor import (
    EJERCICIOS,
    ROOT_DIR,
    apagar_ejercicio,
    apagar_todos,
    encender_ejercicio,
    estado_ejercicio,
    lanzar_ventana_escritorio,
    obtener_telemetria_cpu,
)


st.set_page_config(
    page_title="Centro unificado · 4 proyectos (Semana 16)",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inicializar_estado() -> None:
    if "hub_inicializado" not in st.session_state:
        apagar_todos()
        for clave in EJERCICIOS:
            st.session_state[f"sw_{clave}"] = False
        st.session_state["nav_ejercicio"] = "ej1"
        st.session_state["ej3_sim_ventana"] = None
        st.session_state["hub_inicializado"] = True


def _seleccionar_navegador(clave: str) -> None:
    st.session_state["nav_ejercicio"] = clave


def _encender_y_abrir(clave: str) -> None:
    encender_ejercicio(clave)
    st.session_state[f"sw_{clave}"] = True
    st.session_state["nav_ejercicio"] = clave


def _on_toggle_ejercicio(clave: str) -> None:
    encender = bool(st.session_state.get(f"sw_{clave}", False))
    if encender:
        encender_ejercicio(clave)
        st.session_state["nav_ejercicio"] = clave
    else:
        apagar_ejercicio(clave)
        if clave == "ej3":
            _cargar_modelo_ej3.clear()
            st.session_state["ej3_sim_ventana"] = None


def _apagar_todo_callback() -> None:
    apagar_todos()
    for clave in EJERCICIOS:
        st.session_state[f"sw_{clave}"] = False
    _cargar_modelo_ej3.clear()
    st.session_state["ej3_sim_ventana"] = None


@st.cache_data(ttl=15)
def _leer_csv(ruta_str: str) -> pd.DataFrame | None:
    p = Path(ruta_str)
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(max_entries=1)
def _cargar_modelo_ej3() -> tuple[Any, dict[str, Any]]:
    from ai_edge_litert.interpreter import Interpreter

    base = ROOT_DIR / "ejercicio3_tinyml_arduino" / "TINYML_MOTION_LAB"
    interpreter = Interpreter(model_path=str(base / "modelo.tflite"))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    meta = {
        "in_idx": in_det["index"],
        "out_idx": out_det["index"],
        "in_scale": float(in_det["quantization"][0]),
        "in_zp": int(in_det["quantization"][1]),
        "out_scale": float(out_det["quantization"][0]),
        "out_zp": int(out_det["quantization"][1]),
    }
    return interpreter, meta


def _badge_estado_modulo(encendido: bool) -> str:
    return (
        ":green-badge[:material/bolt: ENCENDIDO]"
        if encendido
        else ":gray-badge[:material/power_off: APAGADO]"
    )


def _badge_puesto(estado: str) -> str:
    est = estado.upper()
    if est == "LIBRE":
        return ":green-badge[:material/check_circle: LIBRE]"
    if est == "OCUPADO":
        return ":red-badge[:material/person: OCUPADO]"
    if est == "MANTENIMIENTO":
        return ":orange-badge[:material/build: MANTENIMIENTO]"
    return ":gray-badge[:material/signal_wifi_off: SIN SEÑAL]"


def _render_panel_control(estados: dict[str, dict]) -> None:
    iconos = {
        "ej1": ":material/visibility:",
        "ej2": ":material/memory:",
        "ej3": ":material/sensors:",
        "ej4": ":material/lan:",
    }
    grid = st.grid(4, gap="medium")
    for clave in ["ej1", "ej2", "ej3", "ej4"]:
        cfg = EJERCICIOS[clave]
        est = estados[clave]
        st.session_state[f"sw_{clave}"] = est["encendido"]

        with grid.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"{iconos[clave]} **{cfg['titulo']}**")
                st.markdown(_badge_estado_modulo(est["encendido"]), text_alignment="right")

            st.markdown(f"**{cfg['nombre_app']}**")
            st.caption(cfg["descripcion"])
            st.space("stretch")

            if est["encendido"]:
                info_proc = f"Puerto {cfg['puerto']}" if cfg["puerto"] else (
                    f"Web activa (PID {est['desktop_pid']})" if est["desktop_pid"] else "Navegador web activo"
                )
                st.caption(f"Estado: {info_proc}")
            else:
                st.caption("Estado: 0% CPU (en reposo)")

            with st.container(horizontal=True, vertical_alignment="center"):
                st.toggle(
                    f"Encender {cfg['codigo']}",
                    key=f"sw_{clave}",
                    on_change=_on_toggle_ejercicio,
                    args=(clave,),
                )
                es_activo = st.session_state.get("nav_ejercicio") == clave
                st.button(
                    "En vista" if es_activo else "Abrir vista",
                    key=f"btn_nav_{clave}",
                    on_click=_seleccionar_navegador,
                    args=(clave,),
                    type="primary" if es_activo else "secondary",
                    width="content",
                )


def _render_standby(clave: str, titulo: str, subtitulo: str, extras: str) -> None:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader(titulo, anchor=False)
                st.caption(subtitulo)
            st.markdown(":gray-badge[:material/power_off: APAGADO · 0% CPU]")

        st.info(extras, icon=":material/energy_savings_leaf:")
        st.button(
            f"Encender {EJERCICIOS[clave]['nombre_app']}",
            key=f"btn_start_{clave}",
            on_click=_encender_y_abrir,
            args=(clave,),
            type="primary",
            icon=":material/power_settings_new:",
        )


def _render_navegador_ej1(est: dict) -> None:
    if not est["encendido"]:
        _render_standby(
            "ej1",
            "Navegador 1 · INSPECTOR LAB (OpenCV)",
            "Detección de tarjetas Verde / Roja / Amarilla / Sin señal en puestos P01–P04.",
            "El módulo está apagado para no consumir CPU. Enciéndelo para inspeccionar fotografías en vivo con Configuración A y Configuración B.",
        )
        return

    base = ROOT_DIR / "ejercicio1_opencv"
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))

    import cv2
    from src.detector_a import procesar_configuracion_a
    from src.detector_b import procesar_configuracion_b
    from src.evaluator import cargar_o_crear_registro

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Navegador 1 · INSPECTOR LAB (OpenCV)", icon=":material/visibility:", anchor=False)
                st.caption(f"Python {sys.version.split()[0]} · OpenCV {cv2.__version__} · Ejecución en vivo bajo demanda")
            st.button(
                "Abrir ventana Tkinter",
                key="open_tk_ej1",
                on_click=lanzar_ventana_escritorio,
                args=("ej1",),
                icon=":material/open_in_new:",
            )

        fuente = st.segmented_control(
            "Fuente de fotografía",
            ["Dataset oficial (12 fotos)", "Pruebas adicionales (18 fotos)", "Subir imagen"],
            default="Dataset oficial (12 fotos)",
            key="ej1_fuente",
            required=True,
        )

        img_bgr = None
        esperados = None
        nombre_sel = ""

        if fuente == "Dataset oficial (12 fotos)":
            imgs = sorted((base / "dataset").glob("img_*.png"))
            nombres = [p.name for p in imgs]
            nombre_sel = st.selectbox("Selecciona fotografía del dataset", nombres, key="ej1_sel_ds")
            ruta = base / "dataset" / nombre_sel
            img_bgr = cv2.imread(str(ruta))
            reg_df = cargar_o_crear_registro(base / "dataset")
            sub = reg_df[reg_df["fotografia"] == nombre_sel]
            if not sub.empty:
                esperados = {str(r["puesto"]): str(r["estado_esperado"]) for _, r in sub.iterrows()}
        elif fuente == "Pruebas adicionales (18 fotos)":
            imgs = sorted([p for p in (base / "pruebas_usuario").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
            nombres = [p.name for p in imgs]
            nombre_sel = st.selectbox("Selecciona imagen de prueba", nombres, key="ej1_sel_pru")
            img_bgr = cv2.imread(str(base / "pruebas_usuario" / nombre_sel))
        else:
            up = st.file_uploader("Sube una fotografía del laboratorio", type=["png", "jpg", "jpeg"], key="ej1_upload")
            if up is not None:
                arr = np.frombuffer(up.read(), dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                nombre_sel = up.name

        if img_bgr is not None:
            res_a = procesar_configuracion_a(img_bgr, nombre_sel, esperados)
            res_b = procesar_configuracion_b(img_bgr, nombre_sel, esperados)

            c1, c2, c3 = st.columns(3)
            c1.image(
                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                caption=f"Original ({nombre_sel})",
                alt=f"Fotografía original {nombre_sel} de los cuatro puestos del laboratorio",
                width="stretch",
            )
            c2.image(
                cv2.cvtColor(res_a.imagen_anotada, cv2.COLOR_BGR2RGB),
                caption="Configuración A (Base HSV + ROI fija)",
                alt=f"Detección de Configuración A sobre {nombre_sel}",
                width="stretch",
            )
            c3.image(
                cv2.cvtColor(res_b.imagen_anotada, cv2.COLOR_BGR2RGB),
                caption=f"Configuración B (Homografía={'Sí' if res_b.homografia_aplicada else 'No'} + CLAHE)",
                alt=f"Detección de Configuración B con rectificación sobre {nombre_sel}",
                width="stretch",
            )

            st.markdown("**Estados detectados por puesto (Configuración B)**")
            g_puestos = st.grid(4, gap="small")
            for p_code in ["P01", "P02", "P03", "P04"]:
                det = res_b.detecciones[p_code]
                with g_puestos.container(border=True):
                    st.markdown(f"**{p_code}** · {_badge_puesto(det.estado)}")
                    st.caption(f"Área: {det.area_px:.0f} px² · Conf.: {det.confianza * 100:.0f}%")

            df_comp = _leer_csv(str(base / "evidencias" / "tabla_comparativa.csv"))
            if df_comp is not None:
                st.markdown("**Comparación global sobre las 12 fotografías (48 estados)**")
                col_t, col_c = st.columns([1.1, 1])
                with col_t:
                    st.dataframe(
                        df_comp,
                        width="stretch",
                        hide_index=True,
                        alt="Tabla comparativa de aciertos de Configuración A y Configuración B sobre 48 casos",
                    )
                with col_c:
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "dataset": {"source": df_comp},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "max": 100, "name": "% aciertos"},
                            "series": [
                                {"type": "bar", "name": "Precisión (%)", "encode": {"x": df_comp.columns[0], "y": df_comp.columns[-1]}}
                            ],
                        },
                        height=230,
                        alt="Comparación porcentual de exactitud entre Configuración A y Configuración B",
                    )


def _render_navegador_ej2(est: dict) -> None:
    if not est["encendido"]:
        _render_standby(
            "ej2",
            "Navegador 2 · VISION TFLITE LAB (TensorFlow + LiteRT)",
            "Clasificación de tarjetas en Keras, TFLite Float32 y TFLite INT8 (puerto 8502).",
            "El servidor Streamlit del Ejercicio 2 está apagado. Enciéndelo para cargar su aplicación interactiva completa dentro de este navegador.",
        )
        return

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Navegador 2 · VISION TFLITE LAB", icon=":material/memory:", anchor=False)
                st.caption("Aplicación web en vivo · http://127.0.0.1:8502")
            st.link_button(
                "Abrir en pestaña independiente",
                "http://127.0.0.1:8502",
                icon=":material/open_in_new:",
            )

        st.iframe(
            "http://127.0.0.1:8502/?embed=true",
            height=780,
            alt="Navegador web en vivo del proyecto VISION TFLITE LAB en el puerto 8502",
        )


def _render_navegador_ej3(est: dict) -> None:
    if not est["encendido"]:
        _render_standby(
            "ej3",
            "Navegador 3 · TINYML MOTION LAB (Arduino Nano 33 BLE Sense Rev2)",
            "Simulador de acelerómetro a 50 Hz (100 lecturas / 2 s), inferencia TFLite INT8 y compilación cruzada.",
            "El módulo TinyML está apagado para cuidar la CPU. Enciéndelo para probar ventanas simuladas en vivo, ver la señal triaxial X/Y/Z e inspeccionar las métricas.",
        )
        return

    base = ROOT_DIR / "ejercicio3_tinyml_arduino" / "TINYML_MOTION_LAB"
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))

    from generador_datos import CLASES, simular_ventana

    interpreter, meta = _cargar_modelo_ej3()
    df_imu = _leer_csv(str(base / "dataset" / "senales_acelerometro.csv"))

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Navegador 3 · TINYML MOTION LAB", icon=":material/sensors:", anchor=False)
                st.caption("Modelo INT8 (8.56 KiB) · Arduino Nano 33 BLE Sense Rev2 (BMI270) · Datos simulados 50 Hz")
            st.button(
                "Abrir ventana Tkinter",
                key="open_tk_ej3",
                on_click=lanzar_ventana_escritorio,
                args=("ej3",),
                icon=":material/open_in_new:",
            )

        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.2, 1.2, 1], vertical_alignment="bottom")
        clase_sel = c_ctrl1.selectbox("Clase a simular o inspeccionar", CLASES, key="ej3_clase_sel")
        sesion_sel = c_ctrl2.selectbox("Sesión del dataset", [3, 2, 1], key="ej3_ses_sel")
        if c_ctrl3.button("Simular nueva ventana (50 Hz · 2 s)", key="ej3_btn_sim", type="primary", width="stretch", icon=":material/play_arrow:"):
            rng = np.random.default_rng()
            st.session_state["ej3_sim_ventana"] = {
                "clase": clase_sel,
                "matriz": simular_ventana(clase_sel, int(sesion_sel), rng),
            }

        # Selecciona ventana simulada nueva o una ventana real del CSV
        sim_guardada = st.session_state.get("ej3_sim_ventana")
        if sim_guardada is not None and sim_guardada["clase"] == clase_sel:
            win = sim_guardada["matriz"]
            origen_txt = f"Nueva ventana simulada ({clase_sel})"
        elif df_imu is not None:
            sub = df_imu[(df_imu["sesion"] == sesion_sel) & (df_imu["etiqueta"] == clase_sel)]
            wid = int(sub["id_ventana"].iloc[0])
            win = sub[sub["id_ventana"] == wid].sort_values("tiempo")[["eje_x", "eje_y", "eje_z"]].to_numpy(dtype=np.float32)
            origen_txt = f"Dataset CSV · Sesión {sesion_sel} · Ventana #{wid}"
        else:
            win = np.zeros((100, 3), dtype=np.float32)
            origen_txt = "Sin datos"

        # Inferencia INT8 en vivo
        t0 = time.perf_counter()
        x_in = win.reshape(1, 100, 1, 3)
        q_in = np.clip(np.round(x_in / meta["in_scale"] + meta["in_zp"]), -128, 127).astype(np.int8)
        interpreter.set_tensor(meta["in_idx"], q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(meta["out_idx"])[0]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        probs = (q_out.astype(np.float32) - meta["out_zp"]) * meta["out_scale"]
        if float(probs.sum()) > 0:
            probs = probs / float(probs.sum())
        pred_cls = CLASES[int(np.argmax(probs))]

        df_sig = pd.DataFrame(
            {
                "tiempo_s": np.round(np.arange(100) * 0.02, 2),
                "Eje X": win[:, 0],
                "Eje Y": win[:, 1],
                "Eje Z": win[:, 2],
            }
        )

        col_graf, col_res = st.columns([1.45, 1])
        with col_graf:
            st.markdown(f"**Señal triaxial simulada ({origen_txt})**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"data": ["Eje X", "Eje Y", "Eje Z"], "textStyle": {"color": "#cbd5e1"}},
                    "dataset": {"source": df_sig},
                    "xAxis": {"type": "category", "name": "t (s)"},
                    "yAxis": {"type": "value", "min": -2.1, "max": 2.1, "name": "g"},
                    "series": [
                        {"type": "line", "name": "Eje X", "showSymbol": False, "encode": {"x": "tiempo_s", "y": "Eje X"}},
                        {"type": "line", "name": "Eje Y", "showSymbol": False, "encode": {"x": "tiempo_s", "y": "Eje Y"}},
                        {"type": "line", "name": "Eje Z", "showSymbol": False, "encode": {"x": "tiempo_s", "y": "Eje Z"}},
                    ],
                },
                height=310,
                alt=f"Señal triaxial simulada X, Y, Z a 50 Hz para {clase_sel}",
            )

        with col_res:
            st.markdown("**Resultado de inferencia INT8**")
            st.success(f"Movimiento detectado: **{pred_cls}**", icon=":material/check_circle:")
            st.caption(f"Latencia medida en PC: {lat_ms:.3f} ms (no corresponde al microcontrolador)")
            for idx, c_nom in enumerate(CLASES):
                pct = float(probs[idx])
                st.progress(max(0.0, min(1.0, pct)), text=f"{c_nom}: {pct * 100:.1f}%")

            comp_json = base / "resultados" / "compilacion_resumen.json"
            if comp_json.exists():
                cp = json.loads(comp_json.read_text(encoding="utf-8"))
                m1, m2 = st.columns(2)
                m1.metric("Flash Arduino", f"{cp['flash_pct']}%", f"{cp['flash_usada_bytes']} B", border=True)
                m2.metric("RAM Arduino", f"{cp['ram_pct']}%", f"{cp['ram_usada_bytes']} B", border=True)

        with st.expander("Evidencias experimentales, matriz de confusión y PDF", icon=":material/analytics:"):
            ec1, ec2 = st.columns(2)
            mc = base / "resultados" / "matriz_confusion.png"
            comp_png = base / "evidencias" / "compilacion.png"
            if mc.exists():
                ec1.image(str(mc), caption="Matriz de confusión (Sesión 3)", alt="Matriz de confusión 3x3 con 100% de exactitud en Sesión 3", width="stretch")
            if comp_png.exists():
                ec2.image(str(comp_png), caption="Compilación arduino-cli", alt="Captura de compilación cruzada exitosa para Arduino Nano 33 BLE Sense Rev2", width="stretch")
            pdf_p = base / "informe" / "informe_final.pdf"
            if pdf_p.exists():
                st.download_button(
                    "Descargar informe_final.pdf (Ejercicio 3)",
                    data=pdf_p.read_bytes(),
                    file_name="informe_final_ejercicio3.pdf",
                    mime="application/pdf",
                    icon=":material/download:",
                )


def _render_navegador_ej4(est: dict) -> None:
    if not est["encendido"]:
        _render_standby(
            "ej4",
            "Navegador 4 · EDGE FOG LAB (MQTT + Fog SQLite)",
            "Integración distribuida de nodos Edge 01/02, Broker MQTT y tablero consolidado (puerto 8503).",
            "Los cinco procesos de EDGE FOG LAB están apagados para ahorrar CPU. Enciéndelo cuando desees usar su navegador web en vivo.",
        )
        return

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Navegador 4 · EDGE FOG LAB", icon=":material/lan:", anchor=False)
                st.caption("Aplicación web en vivo · http://127.0.0.1:8503")
            st.link_button(
                "Abrir en pestaña independiente",
                "http://127.0.0.1:8503",
                icon=":material/open_in_new:",
            )

        st.iframe(
            "http://127.0.0.1:8503/?embed=true",
            height=800,
            alt="Navegador web en vivo de EDGE FOG LAB en el puerto 8503",
        )


def main() -> None:
    _inicializar_estado()

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title("Centro unificado de proyectos · Semana 16", icon=":material/hub:", anchor=False)
            st.caption(
                "Los 4 proyectos inician apagados para cuidar la CPU. Enciende o apaga cada uno de forma independiente."
            )
        with st.container(horizontal=True, width="content"):
            st.button("Actualizar CPU", icon=":material/refresh:", key="btn_refresh_cpu")
            tel_pre = obtener_telemetria_cpu()
            st.button(
                "Apagar todos",
                on_click=_apagar_todo_callback,
                type="primary" if tel_pre["activos"] > 0 else "secondary",
                icon=":material/power_settings_new:",
            )

    estados = {k: estado_ejercicio(k) for k in ["ej1", "ej2", "ej3", "ej4"]}

    # Fila de KPIs en cuadrícula uniforme
    with st.grid(4, gap="medium"):
        st.metric("Proyectos encendidos", f"{tel_pre['activos']} / 4", border=True, height="stretch")
        st.metric("Uso de CPU", f"{tel_pre['cpu_pct']:.1f}%", border=True, height="stretch")
        st.metric("Uso de memoria RAM", f"{tel_pre['ram_pct']:.1f}%", border=True, height="stretch")
        modo = "Ahorro máximo (reposo)" if tel_pre["activos"] == 0 else f"En ejecución ({tel_pre['activos']})"
        st.metric("Estado energético", modo, border=True, height="stretch")

    st.subheader("Los 4 proyectos y su control individual", icon=":material/tune:", anchor=False)
    _render_panel_control(estados)

    st.subheader("Navegador dedicado por proyecto", icon=":material/web:", anchor=False)
    opciones = {
        "ej1": ":material/visibility: 1 · OpenCV",
        "ej2": ":material/memory: 2 · LiteRT",
        "ej3": ":material/sensors: 3 · TinyML",
        "ej4": ":material/lan: 4 · Edge–Fog",
    }
    seleccion = st.segmented_control(
        "Selecciona el navegador del ejercicio",
        options=list(opciones.keys()),
        format_func=lambda k: opciones[k],
        key="nav_ejercicio",
        required=True,
        width="stretch",
        label_visibility="collapsed",
    )

    if seleccion == "ej1":
        _render_navegador_ej1(estados["ej1"])
    elif seleccion == "ej2":
        _render_navegador_ej2(estados["ej2"])
    elif seleccion == "ej3":
        _render_navegador_ej3(estados["ej3"])
    else:
        _render_navegador_ej4(estados["ej4"])


if __name__ == "__main__":
    main()
