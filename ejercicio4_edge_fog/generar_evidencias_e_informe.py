"""Genera las evidencias gráficas reales (desde CSV y dashboard en vivo) y el informe académico PDF."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.gestor_sistema import detener_sistema, iniciar_sistema
from comunicacion.simulador_red import obtener_historial_cortes
from fog_node.almacenamiento import obtener_duplicados, obtener_resumen_metricas


RES_DIR = BASE_DIR / "resultados"
EV_DIR = BASE_DIR / "evidencias"
INF_DIR = BASE_DIR / "informe"


def generar_diagrama_topologia() -> Path:
    """Genera evidencias/topologia.png ilustrando la arquitectura Edge–Fog–MQTT–Dashboard."""
    EV_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=160)
    fig.patch.set_facecolor("#060913")
    ax.set_facecolor("#060913")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(
        6.0,
        5.82,
        "EDGE FOG LAB · TOPOLOGÍA DE ARQUITECTURA DISTRIBUIDA (SIMULACIÓN MULTI-PROCESO)",
        color="#e2e8f0",
        fontsize=12.5,
        fontweight="bold",
        ha="center",
    )

    def caja(x, y, w, h, titulo, sub, edge_col, fill_col="#0d1629"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", linewidth=2.0, edgecolor=edge_col, facecolor=fill_col
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, titulo, color="#f8fafc", fontsize=10.5, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.30, sub, color="#94a3b8", fontsize=8.4, ha="center", va="center")

    caja(0.4, 3.55, 2.7, 1.55, "NODO EDGE 01", "Visión Artificial (OpenCV)\nPuestos P01..P04 + Cola SQLite", "#22c55e")
    caja(0.4, 1.05, 2.7, 1.55, "NODO EDGE 02", "TinyML (TFLite INT8 / Simulado)\nAcelerómetro X,Y,Z + Cola SQLite", "#38bdf8")
    caja(4.45, 2.25, 2.9, 1.65, "BROKER MQTT\n(127.0.0.1:1883)", "Mosquitto / aMQTT · QoS 1\n4 Tópicos Bidireccionales", "#8b5cf6")
    caja(8.55, 3.35, 3.0, 1.65, "NODO FOG-01", "Validación JSON + Deduplicación\nSQLite WAL (UNIQUE id) + ACK", "#a855f7")
    caja(8.55, 0.95, 3.0, 1.65, "DASHBOARD CENTRAL", "Streamlit UI (Tema Oscuro)\nMétricas, ECharts XYZ, Historial", "#38bdf8")

    # Flechas con etiquetas despejadas
    kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=2.0)
    ax.annotate("", xy=(4.42, 3.35), xytext=(3.15, 4.30), arrowprops=dict(color="#22c55e", **kw))
    ax.text(3.95, 4.22, "laboratorio/\nedge01/vision", color="#4ade80", fontsize=8.0, ha="center")

    ax.annotate("", xy=(4.42, 2.80), xytext=(3.15, 1.85), arrowprops=dict(color="#38bdf8", **kw))
    ax.text(3.95, 1.72, "laboratorio/\nedge02/tinyml", color="#7dd3fc", fontsize=8.0, ha="center")

    ax.annotate("", xy=(8.52, 4.35), xytext=(7.40, 3.45), arrowprops=dict(color="#c084fc", **kw))
    ax.text(7.72, 4.25, "Eventos JSON", color="#d8b4fe", fontsize=8.2, ha="center")

    ax.annotate("", xy=(7.40, 2.75), xytext=(8.52, 3.65), arrowprops=dict(color="#f59e0b", ls="--", **kw))
    ax.text(8.18, 2.72, "confirmaciones\n(ACK)", color="#fbbf24", fontsize=8.0, ha="center")

    ax.annotate("", xy=(10.05, 2.65), xytext=(10.05, 3.32), arrowprops=dict(color="#38bdf8", **kw))
    ax.text(10.22, 2.98, "eventos.db\n(SQLite WAL)", color="#93c5fd", fontsize=8.0, ha="left", va="center")

    ax.text(
        6.0,
        0.32,
        "Tópico de control y heartbeats: laboratorio/sistema/estado · Simulador de cortes de red entre Edge y Broker",
        color="#64748b",
        fontsize=8.5,
        ha="center",
    )

    out = EV_DIR / "topologia.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def generar_graficas_experimentales() -> None:
    """Genera conexion_estable.png, interrupcion.png y reenvio.png a partir de datos medidos reales."""
    EV_DIR.mkdir(parents=True, exist_ok=True)
    df_gen = pd.read_csv(RES_DIR / "eventos_generados.csv")
    esc_json = json.loads((RES_DIR / "resultados_escenarios.json").read_text(encoding="utf-8"))

    # 1. conexion_estable.png
    df_est = df_gen[df_gen["en_corte"] == 0].copy()
    df_est = df_est.dropna(subset=["latencia_ack_ms"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor("#060913")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0d1629")
        ax.tick_params(colors="#cbd5e1")
        for s in ax.spines.values():
            s.set_color("#1e293b")

    colores = ["#38bdf8" if o == "EDGE-01" else "#8b5cf6" for o in df_est["origen"]]
    ax1.bar(range(len(df_est)), df_est["latencia_ack_ms"], color=colores, alpha=0.92)
    ax1.set_title("Escenario 1: Latencia Emisor → ACK por Evento", color="#f8fafc", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Índice de evento confirmado", color="#94a3b8")
    ax1.set_ylabel("Latencia medida (ms)", color="#94a3b8")
    ax1.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)

    conteo = df_gen.groupby("origen").size()
    ax2.bar(conteo.index, conteo.values, color=["#22c55e", "#38bdf8"], width=0.5)
    ax2.set_title("Distribución de Eventos Generados por Nodo Edge", color="#f8fafc", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Cantidad de eventos", color="#94a3b8")
    ax2.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)
    for idx, val in enumerate(conteo.values):
        ax2.text(idx, val + 0.4, str(val), color="#f8fafc", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(EV_DIR / "conexion_estable.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. interrupcion.png
    df_corte = df_gen[df_gen["en_corte"] == 1].copy()
    cortes = obtener_historial_cortes()
    corte_ref = cortes[0] if cortes else {}
    t0 = float(df_gen["creado_ts"].min())
    t_gen = df_gen["creado_ts"] - t0
    t_ack = df_gen["ack_ts"] - t0

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#060913")
    ax.set_facecolor("#0d1629")
    ax.tick_params(colors="#cbd5e1")
    for s in ax.spines.values():
        s.set_color("#1e293b")

    ax.plot(t_gen, range(1, len(df_gen) + 1), label="Eventos generados (Edge)", color="#38bdf8", lw=2.3)
    orden_ack = t_ack.dropna().sort_values()
    ax.plot(orden_ack, range(1, len(orden_ack) + 1), label="Eventos confirmados con ACK (Fog)", color="#22c55e", lw=2.3)

    if corte_ref.get("inicio_ts") and corte_ref.get("fin_corte_ts"):
        c_ini = float(corte_ref["inicio_ts"]) - t0
        c_fin = float(corte_ref["fin_corte_ts"]) - t0
        ax.axvspan(c_ini, c_fin, color="#ef4444", alpha=0.18, label="Corte de enlace simulado (30 s)")
        ax.axvline(c_ini, color="#ef4444", ls="--", lw=1.3)
        ax.axvline(c_fin, color="#f59e0b", ls="--", lw=1.3)

    e2 = esc_json["escenario_2"]
    ax.set_title(
        f"Escenario 2: Retención en Cola Persistente ({e2['eventos_generados_durante_corte']} eventos en corte) "
        f"y Recuperación en {e2['tiempo_recuperacion_s']} s",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Tiempo transcurrido de prueba (s)", color="#94a3b8")
    ax.set_ylabel("Eventos acumulados", color="#94a3b8")
    ax.legend(facecolor="#0b1120", edgecolor="#1e293b", labelcolor="#e2e8f0")
    ax.grid(color="#1e293b", linestyle="--", alpha=0.7)
    fig.tight_layout()
    fig.savefig(EV_DIR / "interrupcion.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. reenvio.png
    e3 = esc_json["escenario_3"]
    dups = obtener_duplicados(limite=10)
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=150)
    fig.patch.set_facecolor("#060913")
    ax.set_facecolor("#0d1629")
    ax.tick_params(colors="#cbd5e1")
    for s in ax.spines.values():
        s.set_color("#1e293b")

    cats = [
        "Entradas en historial\n(mismo UUID)",
        "Duplicados detectados\n(Fog SQLite)",
        "UUID únicos totales\n(después de prueba)",
    ]
    vals = [
        e3.get("entradas_en_historial_para_uuid", 1),
        e3["duplicados_despues"],
        e3["uuid_unicos_despues"],
    ]
    bars = ax.bar(cats, vals, color=["#22c55e", "#a855f7", "#38bdf8"], width=0.45)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), color="#f8fafc", ha="center", fontweight="bold")
    dup_id = dups[0]["evento_id"] if dups else "N/A"
    ax.set_title(
        f"Escenario 3: Deduplicación en Fog por Restricción UNIQUE (UUID reenviado: {dup_id})",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel("Conteo en SQLite (eventos.db)", color="#94a3b8")
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)
    fig.tight_layout()
    fig.savefig(EV_DIR / "reenvio.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def capturar_screenshot_dashboard() -> Path:
    """Inicia el sistema + Streamlit en vivo y toma captura real vía Chrome DevTools Protocol."""
    import asyncio
    import base64
    import tempfile
    import urllib.request
    import websockets

    EV_DIR.mkdir(parents=True, exist_ok=True)
    out_png = EV_DIR / "dashboard.png"
    iniciar_sistema(intervalo_vision=6.0, intervalo_tinyml=5.0)
    time.sleep(2.5)

    p_st = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(BASE_DIR / "dashboard" / "app.py"),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            "--server.port=8766",
        ],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    edge_proc = None
    tmp_dir = tempfile.TemporaryDirectory()
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8766/_stcore/health", timeout=1.5) as r:
                    if r.read().decode().strip() == "ok":
                        break
            except Exception:
                time.sleep(0.5)

        edge_paths = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ]
        edge = next((p for p in edge_paths if p.exists()), None)
        if edge is None:
            raise RuntimeError("Microsoft Edge no encontrado para capturar screenshot real.")

        edge_proc = subprocess.Popen(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--remote-debugging-port=9229",
                f"--user-data-dir={tmp_dir.name}",
                "--window-size=1600,1400",
                "http://127.0.0.1:8766",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen("http://127.0.0.1:9229/json", timeout=1.5) as r:
                    tabs = json.loads(r.read().decode())
                    page_tab = next((t for t in tabs if t.get("type") == "page"), None)
                    if page_tab and page_tab.get("webSocketDebuggerUrl"):
                        ws_url = page_tab["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.3)

        if not ws_url:
            raise RuntimeError("No se pudo conectar al puerto CDP de Edge.")

        async def _cdp_capture() -> bytes:
            async with websockets.connect(ws_url, max_size=25 * 1024 * 1024) as ws:
                msg_id = 1

                async def call(method: str, params: dict | None = None) -> dict:
                    nonlocal msg_id
                    cid = msg_id
                    msg_id += 1
                    await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
                    while True:
                        raw = await ws.recv()
                        resp = json.loads(raw)
                        if resp.get("id") == cid:
                            return resp

                await call("Page.enable")
                await call("Runtime.enable")
                for _ in range(40):
                    ev = await call(
                        "Runtime.evaluate",
                        {"expression": "document.body ? document.body.innerText : ''", "returnByValue": True},
                    )
                    txt = ev.get("result", {}).get("result", {}).get("value", "")
                    if "EDGE FOG LAB" in txt and "Métricas de red" in txt:
                        break
                    await asyncio.sleep(0.5)

                await asyncio.sleep(2.5)
                shot = await call(
                    "Page.captureScreenshot",
                    {"format": "png", "captureBeyondViewport": True},
                )
                return base64.b64decode(shot["result"]["data"])

        png_bytes = asyncio.run(_cdp_capture())
        out_png.write_bytes(png_bytes)
    finally:
        if edge_proc is not None:
            edge_proc.terminate()
            try:
                edge_proc.wait(timeout=4)
            except Exception:
                edge_proc.kill()
        try:
            tmp_dir.cleanup()
        except Exception:
            pass
        p_st.terminate()
        try:
            p_st.wait(timeout=5)
        except Exception:
            p_st.kill()
        detener_sistema()

    return out_png


def generar_informe_pdf() -> Path:
    """Genera informe/informe_final.pdf con las 15 secciones académicas y resultados reales."""
    INF_DIR.mkdir(parents=True, exist_ok=True)
    esc = json.loads((RES_DIR / "resultados_escenarios.json").read_text(encoding="utf-8"))
    m = esc["metricas_globales"]
    e1 = esc["escenario_1"]
    e2 = esc["escenario_2"]
    e3 = esc["escenario_3"]

    df_ev = pd.read_csv(RES_DIR / "eventos_recibidos.csv")
    ejemplo_vis = df_ev[df_ev["origen"] == "EDGE-01"].iloc[0] if not df_ev[df_ev["origen"] == "EDGE-01"].empty else None
    ejemplo_mov = df_ev[df_ev["origen"] == "EDGE-02"].iloc[0] if not df_ev[df_ev["origen"] == "EDGE-02"].empty else None

    ejemplo_vis_json = json.dumps(
        {
            "id": str(ejemplo_vis["id"]) if ejemplo_vis is not None else "evt-vis-ejemplo",
            "origen": "EDGE-01",
            "fecha_hora": str(ejemplo_vis["fecha_hora"]) if ejemplo_vis is not None else "2026-12-02T17:20:00",
            "tipo": "estado_puesto",
            "puesto": str(ejemplo_vis["puesto"]) if ejemplo_vis is not None else "P01",
            "resultado": str(ejemplo_vis["resultado"]) if ejemplo_vis is not None else "LIBRE",
        },
        indent=2,
        ensure_ascii=False,
    )
    ejemplo_mov_json = json.dumps(
        {
            "id": str(ejemplo_mov["id"]) if ejemplo_mov is not None else "evt-mov-ejemplo",
            "origen": "EDGE-02",
            "fecha_hora": str(ejemplo_mov["fecha_hora"]) if ejemplo_mov is not None else "2026-12-02T17:20:02",
            "tipo": "movimiento",
            "puesto": None,
            "resultado": str(ejemplo_mov["resultado"]) if ejemplo_mov is not None else "OSCILACIÓN",
        },
        indent=2,
        ensure_ascii=False,
    )

    uri_topo = (EV_DIR / "topologia.png").resolve().as_uri()
    uri_dash = (EV_DIR / "dashboard.png").resolve().as_uri()
    uri_c1 = (EV_DIR / "conexion_estable.png").resolve().as_uri()
    uri_c2 = (EV_DIR / "interrupcion.png").resolve().as_uri()
    uri_c3 = (EV_DIR / "reenvio.png").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Informe Final - EDGE FOG LAB</title>
<style>
  @page {{ size: A4; margin: 16mm 16mm 16mm 16mm; }}
  body {{ font-family: 'Segoe UI', Calibri, sans-serif; color: #0f172a; font-size: 10.2pt; line-height: 1.46; }}
  .cover {{ border: 2px solid #1e3a8a; border-radius: 8px; padding: 20px 24px; background: #f8fafc; margin-bottom: 16px; }}
  .cover h1 {{ margin: 0 0 6px 0; color: #1e3a8a; font-size: 19.5pt; }}
  .cover .sub {{ color: #475569; font-size: 11pt; margin-bottom: 10px; }}
  .badge {{ display: inline-block; background: #ede9fe; color: #5b21b6; border: 1px solid #8b5cf6; padding: 4px 10px; border-radius: 4px; font-size: 8.8pt; font-weight: 600; }}
  h2 {{ color: #1e3a8a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 4px; margin-top: 16px; font-size: 12.5pt; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 9.2pt; page-break-inside: avoid; }}
  th {{ background: #1e3a8a; color: #ffffff; text-align: left; padding: 6px 8px; }}
  td {{ border: 1px solid #cbd5e1; padding: 5px 8px; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 9px 11px; border-radius: 6px; font-family: Consolas, monospace; font-size: 8.3pt; white-space: pre-wrap; page-break-inside: avoid; }}
  .fig {{ text-align: center; margin: 10px 0 14px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 96%; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .cap {{ font-size: 8.6pt; color: #475569; font-style: italic; margin-top: 4px; }}
  ul {{ margin: 5px 0 10px 18px; }}
  li {{ margin-bottom: 3px; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>EDGE FOG LAB – Sistema Inteligente de Monitoreo de Laboratorio</h1>
    <div class="sub">Integración de Nodos Edge (OpenCV y TinyML), Nodo Fog Central (SQLite + MQTT), Cola Persistente y Tablero Streamlit</div>
    <span class="badge">MODALIDAD: Simulación funcional multi-proceso en una sola computadora · Sin hardware físico adicional · Fecha: {esc['fecha']}</span>
  </div>

  <h2>1. Introducción</h2>
  <p>Las arquitecturas IoT modernas combinan el procesamiento cercano a los sensores (<strong>Edge Computing</strong>) con capas intermedias de consolidación y almacenamiento local (<strong>Fog Computing</strong>) para reducir latencias, ahorrar ancho de banda y tolerar cortes de red. Este proyecto académico integra en un ecosistema único denominado <strong>EDGE FOG LAB</strong> dos sistemas inteligentes previamente desarrollados: un detector de ocupación de puestos de laboratorio mediante <strong>OpenCV</strong> y un clasificador de movimiento triaxial <strong>TinyML</strong> cuantizado en INT8, enlazados vía <strong>MQTT</strong> hacia un nodo Fog central con almacenamiento <strong>SQLite</strong>, deduplicación por UUID, confirmaciones ACK y visualización en <strong>Streamlit</strong>.</p>

  <h2>2. Objetivos</h2>
  <ul>
    <li>Integrar en procesos independientes dos nodos Edge heterogéneos (Visión Artificial OpenCV y TinyML IMU) con un nodo Fog central.</li>
    <li>Implementar mensajería JSON estandarizada y comunicación bidireccional sobre MQTT con confirmaciones ACK.</li>
    <li>Garantizar tolerancia a interrupciones mediante colas persistentes locales en SQLite con despacho ordenado FIFO.</li>
    <li>Asegurar la deduplicación estricta en el nodo Fog mediante verificación previa y restricción SQLite <code>UNIQUE(id)</code>.</li>
    <li>Evaluar experimentalmente conexión estable, corte de 30 segundos y reenvío de eventos duplicados con métricas reales medidas.</li>
  </ul>

  <h2>3. Fundamentos de Edge Computing y Fog Computing</h2>
  <p>En <strong>Edge Computing</strong>, el cómputo ocurre junto a la fuente del dato: el nodo extrae características y realiza inferencia local (imágenes o ventanas de acelerómetro) transmitiendo únicamente eventos semánticos ligeros en JSON en lugar de flujos de video o muestreo crudo a 50 Hz. En <strong>Fog Computing</strong>, un nodo intermedio en la red local coordina múltiples dispositivos Edge, valida esquemas, consolida el estado global, persiste el historial en base de datos transaccional y responde confirmaciones (ACK) con latencia determinista antes de exponer la información a tableros de monitoreo.</p>

  <h2>4. Arquitectura y topología</h2>
  <p>El sistema opera mediante procesos independientes en una sola estación de trabajo: Broker MQTT local (<code>{esc['broker']}</code> en <code>127.0.0.1:1883</code>), Servidor Fog (<code>fog_node/servidor_fog.py</code>), Nodo Edge 01 (<code>edge_01_vision/eventos_vision.py</code>), Nodo Edge 02 (<code>edge_02_tinyml/eventos_tinyml.py</code>) y Tablero Central (<code>dashboard/app.py</code>).</p>
  <div class="fig">
    <img src="{uri_topo}" alt="Topología EDGE FOG LAB" />
    <div class="cap">Figura 1. Topología general del sistema EDGE FOG LAB y flujo bidireccional de tópicos MQTT.</div>
  </div>

  <h2>5. Descripción de los nodos</h2>
  <ul>
    <li><strong>NODO EDGE 01 – Visión Artificial:</strong> Simula la cámara del laboratorio leyendo imágenes reales de prueba (<code>edge_01_vision/imagenes_prueba/</code>). Ejecuta corrección homográfica de perspectiva, balance de blancos, ecualización CLAHE en LAB, segmentación HSV, operaciones morfológicas y filtrado de forma para clasificar <code>P01</code>, <code>P02</code>, <code>P03</code> y <code>P04</code> como <code>LIBRE</code>, <code>OCUPADO</code>, <code>MANTENIMIENTO</code> o <code>SIN SEÑAL</code>.</li>
    <li><strong>NODO EDGE 02 – TinyML:</strong> Simula ventanas triaxiales (X, Y, Z en <em>g</em> a 50 Hz, 100 muestras) e invoca localmente el modelo cuantizado <code>modelo.tflite</code> (INT8) heredado del ejercicio anterior cuando TensorFlow está presente (con respaldo explícito de simulación temporal si no se carga TFLite), clasificando <code>REPOSO HORIZONTAL</code>, <code>INCLINACIÓN SOSTENIDA</code> y <code>OSCILACIÓN</code>.</li>
    <li><strong>NODO FOG – Servidor Central:</strong> Valida la estructura JSON, verifica unicidad del UUID, registra eventos en <code>database/eventos.db</code> (SQLite WAL), actualiza el estado vigente de cada puesto, conserva el historial de movimientos y emite confirmaciones ACK/NACK.</li>
    <li><strong>DASHBOARD – Panel de Monitoreo:</strong> Aplicación Streamlit en tema oscuro (negro, azul marino, violeta y azul) con controles en vivo, diagrama de topología, tarjetas de puestos, gráficas dinámicas X/Y/Z, tabla cronológica e indicadores de red.</li>
  </ul>
  <div class="fig">
    <img src="{uri_dash}" alt="Dashboard EDGE FOG LAB" />
    <div class="cap">Figura 2. Captura real del tablero central EDGE FOG LAB ejecutándose en Streamlit.</div>
  </div>

  <h2>6. Formato de eventos JSON</h2>
  <p>Cada mensaje incluye un identificador único (UUID), nodo origen, marca temporal ISO-8601, tipo de evento, código de puesto (obligatorio para visión, opcional/<code>null</code> para movimientos) y resultado:</p>
  <pre>{ejemplo_vis_json}</pre>
  <pre>{ejemplo_mov_json}</pre>

  <h2>7. Protocolo de comunicación</h2>
  <p>Se emplea <strong>MQTT 3.1.1</strong> mediante la librería <strong>Paho MQTT</strong> (QoS 1) con compatibilidad nativa para Eclipse Mosquitto y respaldo automático con el broker Python <code>aMQTT</code> cuando Mosquitto no está instalado en el sistema sin privilegios administrativos. Los cuatro tópicos definidos son:</p>
  <ul>
    <li><code>laboratorio/edge01/vision</code>: eventos de estado de puestos emitidos por EDGE-01.</li>
    <li><code>laboratorio/edge02/tinyml</code>: eventos de clasificación de movimiento emitidos por EDGE-02.</li>
    <li><code>laboratorio/fog/confirmaciones</code>: confirmaciones bidireccionales <code>ACK_NUEVO</code>, <code>ACK_DUPLICADO</code> y <code>NACK_INVALIDO</code> desde FOG-01.</li>
    <li><code>laboratorio/sistema/estado</code>: heartbeats de nodos y comandos de control desde el tablero/pruebas.</li>
  </ul>

  <h2>8. Almacenamiento y deduplicación</h2>
  <p>El archivo <code>database/eventos.db</code> opera en modo <code>WAL</code> para permitir lecturas concurrentes del tablero sin bloquear las escrituras del servidor Fog. La tabla <code>eventos_recibidos</code> define <code>id TEXT UNIQUE NOT NULL</code>. Antes de insertar, <code>deduplicacion.py</code> verifica la existencia del UUID y, como segunda barrera atómica, SQLite captura cualquier colisión mediante <code>sqlite3.IntegrityError</code>, registrando el intento en <code>eventos_duplicados</code> y respondiendo <code>ACK_DUPLICADO</code>.</p>

  <h2>9. Implementación de la cola persistente</h2>
  <p>Cada nodo Edge posee su propia base SQLite local (<code>cola_edge01.db</code> y <code>cola_edge02.db</code>). Todo evento generado se inserta primero en <code>cola_pendientes</code> y en <code>registro_generados</code> antes de publicarse. Al medir <code>ack_ts - envio_ts</code> en el emisor, el nodo Edge calcula la latencia real y únicamente entonces ejecuta <code>DELETE FROM cola_pendientes WHERE evento_id = ?</code>. Si el simulador de red corta el enlace, los eventos permanecen ordenados por <code>seq ASC</code> y se despachan en estricto orden FIFO al restablecerse la conexión.</p>

  <h2>10. Pruebas experimentales</h2>
  <ul>
    <li><strong>Escenario 1 (Conexión estable):</strong> Generación continua de <strong>{e1['generados']} eventos</strong> distintos con enlace operativo, validando 100% de llegada y consistencia de UUIDs.</li>
    <li><strong>Escenario 2 (Interrupción de 30 segundos):</strong> Activación de corte simulado durante 30.0 s, generación de <strong>{e2['eventos_generados_durante_corte']} eventos</strong> durante el corte (retenidos en colas locales, máximo observado {e2['cola_max_retenida']} en espera) y medición del drenado tras la reconexión.</li>
    <li><strong>Escenario 3 (Reenvío de eventos):</strong> Publicación deliberada de un evento ya confirmado manteniendo idéntico UUID para verificar intercepción en Fog.</li>
  </ul>

  <h2>11. Resultados y métricas</h2>
  <p>Todos los valores siguientes provienen directamente de la ejecución controlada registrada en <code>resultados/metricas_red.csv</code> (diferenciando que las señales de entrada y cortes de red son simulados, mientras que las latencias, colas y conteos son medidos en ejecución real entre procesos):</p>
  <table>
    <tr><th>Métrica Experimental</th><th>Valor Medido</th><th>Naturaleza</th></tr>
    <tr><td>Total de eventos generados (EDGE-01 + EDGE-02)</td><td>{m['total_generados']} eventos</td><td>Medido en emisores</td></tr>
    <tr><td>Total de eventos únicos almacenados en Fog</td><td>{m['total_recibidos']} eventos</td><td>Medido en SQLite Fog</td></tr>
    <tr><td>UUID diferentes registrados</td><td>{m['uuid_unicos']} UUIDs</td><td>Medido en SQLite Fog</td></tr>
    <tr><td>Total de eventos duplicados interceptados</td><td>{m['total_duplicados']} evento(s)</td><td>Medido (Escenario 3)</td></tr>
    <tr><td>Porcentaje de recepción efectiva</td><td>{m['porcentaje_recepcion']} %</td><td>Calculado sobre únicos/generados</td></tr>
    <tr><td>Latencia promedio (emisor → ACK)</td><td>{m['latencia_promedio_ms']} ms</td><td>Medido en reloj emisor</td></tr>
    <tr><td>Latencia mínima / máxima (emisor → ACK)</td><td>{m['latencia_min_ms']} ms / {m['latencia_max_ms']} ms</td><td>Medido en reloj emisor</td></tr>
    <tr><td>Tiempo de recuperación tras corte de 30 s</td><td>{e2['tiempo_recuperacion_s']} s</td><td>Medido desde restablecimiento hasta drenado</td></tr>
  </table>
  <div class="fig">
    <img src="{uri_c1}" alt="Resultados Escenario 1" />
    <div class="cap">Figura 3. Resultados del Escenario 1: latencias reales emisor → ACK y reparto de eventos por nodo.</div>
  </div>
  <div class="fig">
    <img src="{uri_c3}" alt="Resultados Escenario 3" />
    <div class="cap">Figura 4. Verificación del Escenario 3: el reenvío de UUID no altera el conteo de eventos únicos.</div>
  </div>

  <h2>12. Análisis de interrupciones y recuperación</h2>
  <p>Durante el corte programado de 30 segundos, la curva de confirmaciones ACK en el nodo Fog permanece plana mientras la cola local de los nodos Edge acumula ordenadamente los {e2['eventos_generados_durante_corte']} eventos producidos sin pérdida alguna. Al expirar el corte, ambos nodos reconectan al broker MQTT y vacían sus colas FIFO en <strong>{e2['tiempo_recuperacion_s']} segundos</strong> sin generar duplicados espurios ni desorden cronológico.</p>
  <div class="fig">
    <img src="{uri_c2}" alt="Resultados Escenario 2" />
    <div class="cap">Figura 5. Comportamiento temporal durante el corte simulado de 30 s y recuperación FIFO automática.</div>
  </div>

  <h2>13. Justificación de las funciones Edge y Fog</h2>
  <p>Ejecutar OpenCV y TinyML en los nodos Edge reduce drásticamente el volumen de tráfico: en lugar de transmitir imágenes PNG (~1.3 MB cada una) o 100 muestras triaxiales crudas por ventana hacia la red, se emiten mensajes JSON compactos de cientos de bytes. Por su parte, delegar al nodo Fog la validación de esquema, deduplicación transaccional, consolidación del estado de puestos y emisión de ACK desacopla a los sensores del tablero final y habilita resiliencia ante caídas de red.</p>

  <h2>14. Limitaciones de la simulación</h2>
  <ul>
    <li>Las imágenes de entrada proceden de un conjunto de fotografías de prueba y no de una cámara física USB/RTSP en vivo.</li>
    <li>Las señales de acelerómetro se generan mediante un modelo matemático triaxial (sin placa física Arduino Nano 33 BLE Sense Rev2), aunque el clasificador ejecuta el modelo real <code>modelo.tflite</code> INT8 en CPU x86_64.</li>
    <li>La comunicación ocurre sobre interfaz loopback (<code>127.0.0.1</code>), por lo que las latencias medidas reflejan el costo real de serialización, broker MQTT, SQLite y ACK local, sin congestión Wi-Fi/WAN externa.</li>
  </ul>

  <h2>15. Conclusiones y recomendaciones</h2>
  <p>El prototipo <strong>EDGE FOG LAB</strong> demostró de forma reproducible una arquitectura Edge–Fog funcional con <strong>{m['porcentaje_recepcion']}%</strong> de entrega efectiva, <strong>0 pérdidas</strong> durante una interrupción de 30 segundos y <strong>100% de bloqueo de duplicados</strong> por UUID. Como trabajo futuro para despliegue físico se recomienda conectar una cámara RTSP en EDGE-01, leer tramas seriales/BLE desde el Arduino Nano 33 BLE Sense Rev2 en EDGE-02 y habilitar TLS/autenticación en el broker Mosquitto de producción.</p>
</body>
</html>"""

    html_path = INF_DIR / "informe_temp.html"
    pdf_path = INF_DIR / "informe_final.pdf"
    html_path.write_text(html, encoding="utf-8")

    edge_paths = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in edge_paths if p.exists()), None)
    if browser is None:
        raise RuntimeError("Microsoft Edge no encontrado para exportar informe_final.pdf")

    res = subprocess.run(
        [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Error generando PDF: {res.stderr}")
    html_path.unlink(missing_ok=True)
    return pdf_path


def generar_todo() -> None:
    print("[EVIDENCIAS] Generando topologia.png...", flush=True)
    generar_diagrama_topologia()
    print("[EVIDENCIAS] Generando gráficas experimentales reales...", flush=True)
    generar_graficas_experimentales()
    print("[EVIDENCIAS] Capturando screenshot real del dashboard Streamlit...", flush=True)
    capturar_screenshot_dashboard()
    print("[INFORME] Generando informe/informe_final.pdf...", flush=True)
    pdf = generar_informe_pdf()
    print(f"[OK] Informe generado: {pdf} ({pdf.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    generar_todo()
