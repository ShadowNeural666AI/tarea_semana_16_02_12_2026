"""Dashboard central Streamlit para EDGE FOG LAB."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.gestor_sistema import (
    detener_sistema,
    disparar_generacion_eventos,
    estado_procesos,
    exportar_resultados_csv,
    iniciar_sistema,
    reenviar_ultimo_evento,
)
from comunicacion.simulador_red import (
    interrumpir_red,
    obtener_estado_red,
    obtener_historial_cortes,
    restablecer_red,
)
from edge_01_vision.detector_opencv import ULTIMO_FRAME_PATH
from fog_node.almacenamiento import (
    contar_colas_pendientes,
    leer_registros_emisor,
    obtener_duplicados,
    obtener_estado_nodos,
    obtener_estado_puestos,
    obtener_eventos_recibidos,
    obtener_historial_movimientos,
    obtener_resumen_metricas,
    obtener_ultimo_movimiento,
)


st.set_page_config(
    page_title="EDGE FOG LAB",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _badge_estado_puesto(estado: str) -> str:
    est = estado.upper()
    if est == "LIBRE":
        return ":green-badge[:material/check_circle: LIBRE]"
    if est == "OCUPADO":
        return ":red-badge[:material/person: OCUPADO]"
    if est == "MANTENIMIENTO":
        return ":orange-badge[:material/build: MANTENIMIENTO]"
    return ":gray-badge[:material/signal_wifi_off: SIN SEÑAL]"


def _badge_movimiento(resultado: str) -> str:
    res = resultado.upper()
    if "OSCIL" in res:
        return f":violet-badge[:material/vibration: {resultado}]"
    if "INCLIN" in res:
        return f":orange-badge[:material/screen_rotation: {resultado}]"
    return f":blue-badge[:material/horizontal_rule: {resultado}]"


def _construir_grafo_arquitectura(procs: dict, red: dict, colas: dict) -> dict:
    enlace_ok = bool(red["conectado"])
    col_e1 = "#22c55e" if procs["edge01_activo"] else "#64748b"
    col_e2 = "#22c55e" if procs["edge02_activo"] else "#64748b"
    col_brk = "#38bdf8" if procs["broker_activo"] else "#ef4444"
    col_fog = "#8b5cf6" if procs["fog_activo"] else "#64748b"
    col_link = "#22c55e" if enlace_ok else "#ef4444"

    nodes = [
        {
            "name": f"EDGE-01\nOpenCV ({colas['EDGE-01']} pend)",
            "x": 90,
            "y": 75,
            "symbolSize": 46,
            "itemStyle": {"color": col_e1, "borderColor": "#e2e8f0", "borderWidth": 1.5},
        },
        {
            "name": f"EDGE-02\nTinyML ({colas['EDGE-02']} pend)",
            "x": 90,
            "y": 215,
            "symbolSize": 46,
            "itemStyle": {"color": col_e2, "borderColor": "#e2e8f0", "borderWidth": 1.5},
        },
        {
            "name": "MQTT Broker\nMosquitto / aMQTT",
            "x": 290,
            "y": 145,
            "symbolSize": 52,
            "itemStyle": {"color": col_brk, "borderColor": "#e2e8f0", "borderWidth": 1.5},
        },
        {
            "name": "NODO FOG-01\nSQLite + Deduplicación",
            "x": 490,
            "y": 145,
            "symbolSize": 52,
            "itemStyle": {"color": col_fog, "borderColor": "#e2e8f0", "borderWidth": 1.5},
        },
        {
            "name": "DASHBOARD\nStreamlit UI",
            "x": 670,
            "y": 145,
            "symbolSize": 44,
            "itemStyle": {"color": "#38bdf8", "borderColor": "#e2e8f0", "borderWidth": 1.5},
        },
    ]
    links = [
        {
            "source": nodes[0]["name"],
            "target": nodes[2]["name"],
            "lineStyle": {"color": col_link, "width": 3, "type": "solid" if enlace_ok else "dashed"},
        },
        {
            "source": nodes[1]["name"],
            "target": nodes[2]["name"],
            "lineStyle": {"color": col_link, "width": 3, "type": "solid" if enlace_ok else "dashed"},
        },
        {
            "source": nodes[2]["name"],
            "target": nodes[3]["name"],
            "lineStyle": {"color": col_link, "width": 3, "type": "solid" if enlace_ok else "dashed"},
        },
        {
            "source": nodes[3]["name"],
            "target": nodes[2]["name"],
            "lineStyle": {"color": "#a855f7", "width": 2, "curveness": 0.25, "type": "dotted"},
        },
        {
            "source": nodes[3]["name"],
            "target": nodes[4]["name"],
            "lineStyle": {"color": "#38bdf8", "width": 2.5},
        },
    ]
    return {
        "tooltip": {"trigger": "item"},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": False,
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": [4, 10],
                "label": {"show": True, "position": "bottom", "color": "#e2e8f0", "fontSize": 11},
                "data": nodes,
                "links": links,
            }
        ],
    }


def _render_panel_superior() -> None:
    procs = estado_procesos()
    red = obtener_estado_red()
    ahora_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with st.container(border=True):
        c_title, c_badges, c_clock = st.columns([2.2, 2.5, 1.1], vertical_alignment="center")
        with c_title:
            st.title("EDGE FOG LAB")
            st.caption(
                "Sistema Inteligente de Monitoreo de Laboratorio · Simulación multi-proceso sin hardware físico"
            )
        with c_badges:
            if procs["fog_activo"] and procs["edge01_activo"] and procs["edge02_activo"] and red["conectado"]:
                st.markdown(":green-badge[:material/verified: SISTEMA OPERATIVO]")
            elif not red["conectado"]:
                st.markdown(
                    f":red-badge[:material/wifi_off: ENLACE INTERRUMPIDO ({red['segundos_restantes']}s)]"
                )
            elif procs["fog_activo"] or procs["edge01_activo"] or procs["edge02_activo"]:
                st.markdown(":orange-badge[:material/pending: OPERACIÓN PARCIAL]")
            else:
                st.markdown(":gray-badge[:material/power_settings_new: SISTEMA DETENIDO]")

            st.markdown(
                f"{':green-badge[MQTT]' if procs['broker_activo'] else ':red-badge[MQTT]'} "
                f"{':green-badge[FOG-01]' if procs['fog_activo'] else ':gray-badge[FOG-01]'} "
                f"{':green-badge[EDGE-01]' if procs['edge01_activo'] else ':gray-badge[EDGE-01]'} "
                f"{':green-badge[EDGE-02]' if procs['edge02_activo'] else ':gray-badge[EDGE-02]'} "
                f"{':green-badge[ENLACE UP]' if red['conectado'] else ':red-badge[ENLACE DOWN]'}"
            )
        with c_clock:
            st.metric("Fecha y hora", ahora_str.split(" ")[1], delta=ahora_str.split(" ")[0], delta_arrow="off")


# Barra de controles funcionales
with st.container(border=True):
    b1, b2, b3, b4, b5, b6, b7 = st.columns(7, gap="small")
    with b1:
        if st.button("Iniciar sistema", key="btn_iniciar", icon=":material/play_arrow:", type="primary", width="stretch"):
            info = iniciar_sistema()
            msg = f"Sistema iniciado ({info['broker_tipo']}). PIDs activos: {len(info['pids'])}."
            st.session_state["feedback_accion"] = ("success", msg)
            st.toast(msg, icon=":material/check_circle:")
    with b2:
        if st.button("Detener sistema", key="btn_detener", icon=":material/stop:", width="stretch"):
            det = detener_sistema()
            msg = f"Procesos detenidos: {', '.join(det)}" if det else "No había procesos activos que detener."
            st.session_state["feedback_accion"] = ("info", msg)
            st.toast(msg)
    with b3:
        if st.button("Generar eventos", key="btn_generar", icon=":material/bolt:", width="stretch"):
            ok, msg = disparar_generacion_eventos()
            st.session_state["feedback_accion"] = ("success" if ok else "warning", msg)
            st.toast(msg)
    with b4:
        if st.button("Interrumpir 30s", key="btn_interrumpir", icon=":material/wifi_off:", width="stretch"):
            red_res = interrumpir_red(duracion_s=30.0, motivo="Interrupción simulada de 30s desde tablero")
            msg = f"Enlace Edge–Fog interrumpido durante 30 s (ID: {red_res['corte_id']})."
            st.session_state["feedback_accion"] = ("warning", msg)
            st.toast(msg)
    with b5:
        if st.button("Restablecer red", key="btn_restablecer", icon=":material/wifi:", width="stretch"):
            restablecer_red("Conexión restablecida manualmente desde tablero")
            msg = "Enlace Edge–Fog restablecido. Los nodos Edge drenarán las colas pendientes en orden FIFO."
            st.session_state["feedback_accion"] = ("success", msg)
            st.toast(msg)
    with b6:
        if st.button("Reenviar evento", key="btn_reenviar", icon=":material/replay:", width="stretch"):
            ok, msg = reenviar_ultimo_evento()
            st.session_state["feedback_accion"] = ("success" if ok else "warning", msg)
            st.toast(msg)
    with b7:
        if st.button("Exportar registros", key="btn_exportar", icon=":material/download:", width="stretch"):
            rutas = exportar_resultados_csv()
            msg = (
                f"Registros exportados en resultados/: eventos_generados.csv, "
                f"eventos_recibidos.csv, metricas_red.csv y resumen_pruebas.txt."
            )
            st.session_state["feedback_accion"] = ("success", msg)
            st.toast("CSV y resumen exportados correctamente.")

    if "feedback_accion" in st.session_state:
        nivel, texto = st.session_state["feedback_accion"]
        if nivel == "success":
            st.success(texto, icon=":material/check_circle:")
        elif nivel == "warning":
            st.warning(texto, icon=":material/warning:")
        else:
            st.info(texto, icon=":material/info:")


@st.fragment(run_every="2s")
def panel_telemetria_en_vivo() -> None:
    """Actualiza estado de nodos, puestos, TinyML, gráficas XYZ y métricas cada 2 segundos."""
    _render_panel_superior()

    procs = estado_procesos()
    red = obtener_estado_red()
    nodos_db = obtener_estado_nodos()
    colas = contar_colas_pendientes()
    puestos = obtener_estado_puestos()
    ultimo_mov = obtener_ultimo_movimiento()
    resumen = obtener_resumen_metricas()
    eventos = obtener_eventos_recibidos(limite=150)
    duplicados = obtener_duplicados(limite=100)
    cortes = obtener_historial_cortes()
    registros_emisor = leer_registros_emisor()

    col_izq, col_centro = st.columns([1.05, 1.95], gap="medium")

    # ================= PANEL IZQUIERDO =================
    with col_izq:
        with st.container(border=True):
            st.subheader("Arquitectura y comunicación", anchor=False)
            st.echarts_chart(
                _construir_grafo_arquitectura(procs, red, colas),
                height=260,
                key="arch_graph",
                alt="Diagrama de topología entre Edge 01, Edge 02, broker MQTT, nodo Fog y tablero",
            )
            st.caption(
                "Tópicos: `laboratorio/edge01/vision` · `laboratorio/edge02/tinyml` · "
                "`laboratorio/fog/confirmaciones` · `laboratorio/sistema/estado`"
            )

        with st.container(border=True):
            st.subheader("Estado de nodos", anchor=False)
            e1_info = nodos_db.get("EDGE-01", {})
            e2_info = nodos_db.get("EDGE-02", {})
            fog_info = nodos_db.get("FOG-01", {})

            st.markdown(
                f"**EDGE-01 (Visión OpenCV)** · "
                f"{':green-badge[ACTIVO]' if procs['edge01_activo'] else ':gray-badge[INACTIVO]'}  \n"
                f"Cola persistente: `{colas['EDGE-01']}` eventos · Modo: `{e1_info.get('modo', 'OPENCV_IMAGENES_PRUEBA')}`"
            )
            st.markdown(
                f"**EDGE-02 (TinyML Movimiento)** · "
                f"{':green-badge[ACTIVO]' if procs['edge02_activo'] else ':gray-badge[INACTIVO]'}  \n"
                f"Cola persistente: `{colas['EDGE-02']}` eventos · Modo: `{e2_info.get('modo', 'TFLITE_INT8')}`"
            )
            st.markdown(
                f"**FOG-01 (Servidor Central SQLite)** · "
                f"{':green-badge[ACTIVO]' if procs['fog_activo'] else ':gray-badge[INACTIVO]'}  \n"
                f"Únicos: `{resumen['uuid_unicos']}` · Duplicados bloqueados: `{resumen['total_duplicados']}`"
            )

        with st.container(border=True):
            st.subheader("Cámara simulada (EDGE-01)", anchor=False)
            if ULTIMO_FRAME_PATH.exists():
                st.image(
                    str(ULTIMO_FRAME_PATH),
                    alt="Última captura simulada procesada por OpenCV en EDGE-01",
                    width="stretch",
                )
            else:
                st.caption("Sin captura procesada todavía. Inicie el sistema o presione Generar eventos.")

    # ================= PANEL CENTRAL =================
    with col_centro:
        with st.container(border=True):
            st.subheader("Estado actual de puestos de laboratorio", anchor=False)
            cols_p = st.columns(4, gap="small")
            for idx, p in enumerate(puestos):
                with cols_p[idx]:
                    with st.container(border=True):
                        st.markdown(f"**{p['puesto']}**")
                        st.markdown(_badge_estado_puesto(p["estado"]))
                        st.caption(f"Conf: {float(p['confianza']):.2f} · {p['ultima_actualizacion'][-8:]}")

        with st.container(border=True):
            st.subheader("Último movimiento detectado (EDGE-02)", anchor=False)
            if ultimo_mov:
                c_m1, c_m2, c_m3, c_m4 = st.columns([1.5, 1.0, 1.0, 1.0])
                with c_m1:
                    st.markdown(_badge_movimiento(ultimo_mov["resultado"]))
                    st.caption(
                        f"Clasificador: `{ultimo_mov['modo_clasificador']}` · {ultimo_mov['fecha_hora']}"
                    )
                with c_m2:
                    st.metric("Eje X medio", f"{ultimo_mov['ax_media']:+.3f} g")
                with c_m3:
                    st.metric("Eje Y medio", f"{ultimo_mov['ay_media']:+.3f} g")
                with c_m4:
                    st.metric("Eje Z medio", f"{ultimo_mov['az_media']:+.3f} g")
            else:
                st.caption("Aún no se han recibido eventos TinyML en el nodo Fog.")

        with st.container(border=True):
            st.subheader("Señal triaxial simulada X, Y, Z (ventana más reciente)", anchor=False)
            if ultimo_mov and ultimo_mov.get("serie_xyz"):
                df_xyz = pd.DataFrame(ultimo_mov["serie_xyz"])
                df_xyz["t"] = df_xyz["t"].astype(str)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"data": ["Eje X (g)", "Eje Y (g)", "Eje Z (g)"], "textStyle": {"color": "#e2e8f0"}},
                        "grid": {"left": "8%", "right": "4%", "top": "16%", "bottom": "14%"},
                        "dataset": {"source": df_xyz},
                        "xAxis": {"type": "category", "name": "Tiempo (s)", "axisLabel": {"color": "#94a3b8"}},
                        "yAxis": {"type": "value", "name": "g", "min": -2.0, "max": 2.0, "axisLabel": {"color": "#94a3b8"}},
                        "series": [
                            {"name": "Eje X (g)", "type": "line", "smooth": True, "showSymbol": False, "encode": {"x": "t", "y": "x"}, "itemStyle": {"color": "#38bdf8"}},
                            {"name": "Eje Y (g)", "type": "line", "smooth": True, "showSymbol": False, "encode": {"x": "t", "y": "y"}, "itemStyle": {"color": "#8b5cf6"}},
                            {"name": "Eje Z (g)", "type": "line", "smooth": True, "showSymbol": False, "encode": {"x": "t", "y": "z"}, "itemStyle": {"color": "#22c55e"}},
                        ],
                    },
                    height=310,
                    key="xyz_chart",
                    alt="Gráfica dinámica de aceleración simulada en ejes X, Y y Z",
                )
            else:
                st.caption("Esperando ventana triaxial de EDGE-02 para graficar X, Y y Z.")

    # ================= PANEL INFERIOR =================
    with st.container(border=True):
        st.subheader("Métricas de red, deduplicación y recuperación", anchor=False)
        with st.grid(4, gap="small"):
            st.metric("Eventos generados", resumen["total_generados"], border=True, height="stretch")
            st.metric("Eventos recibidos (únicos)", resumen["total_recibidos"], border=True, height="stretch")
            st.metric("Eventos duplicados", resumen["total_duplicados"], border=True, height="stretch")
            st.metric("Recepción efectiva", f"{resumen['porcentaje_recepcion']:.1f}%", border=True, height="stretch")
            st.metric("Latencia promedio", f"{resumen['latencia_promedio_ms']:.2f} ms", border=True, height="stretch")
            st.metric(
                "Latencia mín / máx",
                f"{resumen['latencia_min_ms']:.2f} / {resumen['latencia_max_ms']:.2f} ms",
                border=True,
                height="stretch",
            )
            st.metric("Tiempo de recuperación", f"{resumen['tiempo_recuperacion_s']:.3f} s", border=True, height="stretch")
            st.metric("Cola pendiente Edge", resumen["pendientes_total"], border=True, height="stretch")

    with st.container(border=True):
        tab_hist, tab_lat, tab_aud = st.tabs(
            [
                "Historial cronológico de eventos",
                "Latencia emisor → ACK",
                "Auditoría de duplicados e interrupciones",
            ]
        )
        with tab_hist:
            if eventos:
                df_ev = pd.DataFrame(eventos)[
                    ["seq", "id", "origen", "fecha_hora", "tipo", "puesto", "resultado", "recibido_en"]
                ]
                df_ev["puesto"] = df_ev["puesto"].fillna("—")
                st.dataframe(
                    df_ev,
                    hide_index=True,
                    width="stretch",
                    alt="Historial cronológico de eventos únicos almacenados en el nodo Fog",
                )
            else:
                st.caption("No hay eventos almacenados en SQLite todavía.")

        with tab_lat:
            lat_rows = [
                {
                    "evento": r["evento_id"][-8:],
                    "origen": r["origen"],
                    "latencia_ms": round(float(r["latencia_ack_ms"]), 3),
                }
                for r in registros_emisor[-40:]
                if r.get("latencia_ack_ms") is not None
            ]
            if lat_rows:
                df_lat = pd.DataFrame(lat_rows)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": df_lat},
                        "xAxis": {"type": "category", "axisLabel": {"color": "#94a3b8"}},
                        "yAxis": {"type": "value", "name": "ms", "axisLabel": {"color": "#94a3b8"}},
                        "series": [
                            {
                                "name": "Latencia ACK (ms)",
                                "type": "bar",
                                "encode": {"x": "evento", "y": "latencia_ms"},
                                "itemStyle": {"color": "#8b5cf6"},
                            }
                        ],
                    },
                    height=260,
                    key="latencia_chart",
                    alt="Gráfica de latencia medida desde emisor hasta ACK por evento",
                )
            else:
                st.caption("Sin mediciones de latencia ACK registradas todavía.")

        with tab_aud:
            c_a1, c_a2 = st.columns(2)
            with c_a1:
                st.markdown("**Intentos duplicados interceptados**")
                if duplicados:
                    st.dataframe(
                        pd.DataFrame(duplicados)[["evento_id", "origen", "resultado", "detectado_en", "motivo"]],
                        hide_index=True,
                        width="stretch",
                        alt="Tabla de eventos duplicados detectados por UUID en Fog",
                    )
                else:
                    st.caption("Sin eventos duplicados detectados.")
            with c_a2:
                st.markdown("**Historial de interrupciones de enlace**")
                if cortes:
                    st.dataframe(
                        pd.DataFrame(cortes)[
                            ["corte_id", "inicio_iso", "fin_corte_iso", "eventos_pendientes_drenados", "tiempo_recuperacion_s"]
                        ],
                        hide_index=True,
                        width="stretch",
                        alt="Tabla de cortes de red simulados y tiempos de recuperación",
                    )
                else:
                    st.caption("Sin cortes de red registrados.")


panel_telemetria_en_vivo()
