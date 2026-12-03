"""Orquestador de procesos independientes, comandos de control y exportación de resultados CSV."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from comunicacion.mqtt_client import (
    MQTT_HOST,
    MQTT_PORT,
    TOPICO_ESTADO,
    ClienteMQTT,
    lanzar_broker_proceso,
    verificar_broker_activo,
)
from comunicacion.simulador_red import (
    interrumpir_red,
    obtener_estado_red,
    obtener_historial_cortes,
    restablecer_red,
    solicitar_generacion_local,
)
from fog_node.almacenamiento import (
    leer_registros_emisor,
    marcar_nodos_detenidos,
    obtener_duplicados,
    obtener_estado_nodos,
    obtener_eventos_recibidos,
    obtener_resumen_metricas,
)


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS_DIR = BASE_DIR / "resultados"
PID_FILE = BASE_DIR / "database" / "procesos_activos.json"


def _elegir_python_tinyml() -> str:
    """Usa .venv si existe con TensorFlow para ejecutar modelo.tflite real en EDGE-02."""
    venv_py = BASE_DIR.parent.parent / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _pid_vivo(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _leer_pids() -> dict[str, int]:
    if not PID_FILE.exists():
        return {}
    try:
        data = json.loads(PID_FILE.read_text(encoding="utf-8"))
        return {k: int(v) for k, v in data.items() if _pid_vivo(int(v))}
    except Exception:
        return {}


def _guardar_pids(pids: dict[str, int]) -> None:
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(json.dumps(pids, indent=2), encoding="utf-8")


def estado_procesos() -> dict[str, Any]:
    """Devuelve el estado real de los procesos independientes (Broker, Fog, Edge01, Edge02)."""
    pids = _leer_pids()
    _guardar_pids(pids)
    nodos_db = obtener_estado_nodos()
    broker_ok = verificar_broker_activo()
    return {
        "broker_activo": broker_ok,
        "broker_pid": pids.get("broker"),
        "fog_activo": ("fog" in pids) or bool(nodos_db.get("FOG-01", {}).get("activo")),
        "fog_pid": pids.get("fog"),
        "edge01_activo": ("edge01" in pids) or bool(nodos_db.get("EDGE-01", {}).get("activo")),
        "edge01_pid": pids.get("edge01"),
        "edge02_activo": ("edge02" in pids) or bool(nodos_db.get("EDGE-02", {}).get("activo")),
        "edge02_pid": pids.get("edge02"),
        "pids": pids,
    }


def iniciar_sistema(intervalo_vision: float = 5.0, intervalo_tinyml: float = 4.0) -> dict[str, Any]:
    """Lanza Broker MQTT, Fog, Edge 01 y Edge 02 como procesos independientes."""
    pids = _leer_pids()
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    broker_proc, broker_tipo = lanzar_broker_proceso(MQTT_HOST, MQTT_PORT)
    if broker_proc is not None:
        pids["broker"] = broker_proc.pid

    if "fog" not in pids:
        fog_proc = subprocess.Popen(
            [sys.executable, "-m", "fog_node.servidor_fog"],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        pids["fog"] = fog_proc.pid
        time.sleep(0.7)

    if "edge01" not in pids:
        e1_proc = subprocess.Popen(
            [sys.executable, "-m", "edge_01_vision.eventos_vision", "--intervalo", str(intervalo_vision)],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        pids["edge01"] = e1_proc.pid

    if "edge02" not in pids:
        py_tiny = _elegir_python_tinyml()
        e2_proc = subprocess.Popen(
            [py_tiny, "-m", "edge_02_tinyml.eventos_tinyml", "--intervalo", str(intervalo_tinyml)],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        pids["edge02"] = e2_proc.pid

    _guardar_pids(pids)
    return {"pids": pids, "broker_tipo": broker_tipo}


def detener_sistema() -> list[str]:
    """Detiene de forma ordenada todos los procesos hijos lanzados por el sistema."""
    pids = _leer_pids()
    detenidos = []
    for nombre in ("edge01", "edge02", "fog", "broker"):
        pid = pids.get(nombre)
        if not pid:
            continue
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        detenidos.append(nombre)
    _guardar_pids({})
    marcar_nodos_detenidos()
    return detenidos


def enviar_comando_mqtt(accion: str, extra: Optional[dict[str, Any]] = None) -> bool:
    """Publica un comando de control en el tópico laboratorio/sistema/estado."""
    if not verificar_broker_activo():
        return False
    cli = ClienteMQTT(client_id="CTRL-DASH", host=MQTT_HOST, port=MQTT_PORT)
    if not cli.conectar(timeout=3.0):
        return False
    payload: dict[str, Any] = {
        "tipo": "comando",
        "accion": accion,
        "fecha_hora": datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    ok = cli.publicar_json(TOPICO_ESTADO, payload, qos=1, wait=True)
    cli.desconectar()
    return ok


def disparar_generacion_eventos() -> tuple[bool, str]:
    """Solicita a Edge 01 y Edge 02 generar eventos (incluso durante cortes de red)."""
    procs = estado_procesos()
    if not (procs["edge01_activo"] or procs["edge02_activo"]):
        return False, "Los nodos EDGE-01 y EDGE-02 están detenidos. Presione 'Iniciar sistema' primero."

    solicitar_generacion_local()
    red = obtener_estado_red()
    if red["conectado"] and procs["broker_activo"]:
        enviar_comando_mqtt("generar_todos")
        return True, "Generación inmediata enviada a EDGE-01 y EDGE-02."
    return True, "Generación local activada en corte de red: los eventos se guardarán en las colas persistentes."


def reenviar_ultimo_evento() -> tuple[bool, str]:
    """Selecciona el último evento ya recibido en Fog y lo reenvía con el mismo UUID."""
    procs = estado_procesos()
    if not procs["broker_activo"] or not procs["fog_activo"]:
        return False, "El broker MQTT o el nodo FOG-01 están detenidos. Presione 'Iniciar sistema' primero."

    recibidos = obtener_eventos_recibidos(limite=10)
    if not recibidos:
        return False, "No existen eventos recibidos aún para reenviar."

    estado_red = obtener_estado_red()
    if not estado_red["conectado"]:
        return False, "El enlace Edge–Fog está interrumpido; restablezca la conexión primero."

    ultimo = recibidos[0]
    evento_original = json.loads(ultimo["datos_json"])
    from comunicacion.mqtt_client import TOPICO_TINYML, TOPICO_VISION

    topico = TOPICO_VISION if evento_original["origen"] == "EDGE-01" else TOPICO_TINYML
    dups_antes = len(obtener_duplicados(limite=1000))

    cli = ClienteMQTT(client_id="REENVIO-TEST", host=MQTT_HOST, port=MQTT_PORT)
    if not cli.conectar(timeout=3.0):
        return False, "No se pudo conectar al broker MQTT para reenviar el evento."
    ok = cli.publicar_json(topico, evento_original, qos=1, wait=True)
    cli.desconectar()
    if not ok:
        return False, "Falló la publicación MQTT del reenvío."

    # Esperar brevemente confirmación en SQLite para dar feedback exacto
    limite = time.time() + 1.8
    while time.time() < limite:
        if len(obtener_duplicados(limite=1000)) > dups_antes:
            return (
                True,
                f"Reenviado id={evento_original['id']} ({evento_original['origen']}) → FOG-01 interceptó el duplicado.",
            )
        time.sleep(0.15)
    return True, f"Reenviado evento existente id={evento_original['id']} ({evento_original['origen']})."


def exportar_resultados_csv(resumen_extra: str = "") -> dict[str, Path]:
    """Exporta los CSV reales de eventos generados, recibidos, métricas y resumen."""
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    generados = leer_registros_emisor()
    gen_path = RESULTADOS_DIR / "eventos_generados.csv"
    campos_gen = [
        "evento_id",
        "origen",
        "fecha_hora",
        "tipo",
        "puesto",
        "resultado",
        "es_simulado",
        "creado_ts",
        "primer_envio_ts",
        "ack_ts",
        "latencia_ack_ms",
        "estado_envio",
        "en_corte",
    ]
    with open(gen_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=campos_gen)
        writer.writeheader()
        for row in generados:
            writer.writerow({k: row.get(k) for k in campos_gen})

    recibidos = list(reversed(obtener_eventos_recibidos(limite=5000)))
    rec_path = RESULTADOS_DIR / "eventos_recibidos.csv"
    campos_rec = [
        "seq",
        "id",
        "origen",
        "fecha_hora",
        "tipo",
        "puesto",
        "resultado",
        "recibido_en",
        "recibido_ts",
        "es_simulado",
    ]
    with open(rec_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=campos_rec)
        writer.writeheader()
        for row in recibidos:
            writer.writerow({k: row.get(k) for k in campos_rec})

    resumen = obtener_resumen_metricas()
    duplicados = obtener_duplicados(limite=1000)
    cortes = obtener_historial_cortes()
    met_path = RESULTADOS_DIR / "metricas_red.csv"
    filas_met = [
        {"metrica": "total_eventos_generados", "valor": resumen["total_generados"], "unidad": "eventos", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "total_eventos_recibidos_unicos", "valor": resumen["total_recibidos"], "unidad": "eventos", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "total_mensajes_recibidos_fog", "valor": resumen["total_mensajes_recibidos_fog"], "unidad": "mensajes", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "uuid_diferentes_registrados", "valor": resumen["uuid_unicos"], "unidad": "uuids", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "total_eventos_duplicados", "valor": resumen["total_duplicados"], "unidad": "eventos", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "porcentaje_recepcion", "valor": resumen["porcentaje_recepcion"], "unidad": "%", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "latencia_promedio_ms", "valor": resumen["latencia_promedio_ms"], "unidad": "ms", "tipo_dato": "MEDIDO_EMISOR_ACK"},
        {"metrica": "latencia_minima_ms", "valor": resumen["latencia_min_ms"], "unidad": "ms", "tipo_dato": "MEDIDO_EMISOR_ACK"},
        {"metrica": "latencia_maxima_ms", "valor": resumen["latencia_max_ms"], "unidad": "ms", "tipo_dato": "MEDIDO_EMISOR_ACK"},
        {"metrica": "tiempo_recuperacion_ultimo_corte_s", "valor": resumen["tiempo_recuperacion_s"], "unidad": "s", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "tiempo_recuperacion_promedio_s", "valor": resumen["tiempo_recuperacion_promedio_s"], "unidad": "s", "tipo_dato": "MEDIDO_SIMULACION"},
        {"metrica": "cortes_registrados", "valor": resumen["total_cortes"], "unidad": "eventos_corte", "tipo_dato": "SIMULADO_RED"},
        {"metrica": "pendientes_actuales_edge", "valor": resumen["pendientes_total"], "unidad": "eventos", "tipo_dato": "MEDIDO_SIMULACION"},
    ]
    with open(met_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["metrica", "valor", "unidad", "tipo_dato"])
        writer.writeheader()
        writer.writerows(filas_met)

    txt_path = RESULTADOS_DIR / "resumen_pruebas.txt"
    lineas = [
        "======================================================================",
        "EDGE FOG LAB - RESUMEN DE METRICAS Y PRUEBAS EXPERIMENTALES",
        f"Fecha de exportacion: {datetime.now().isoformat(timespec='seconds')}",
        "Modalidad: Simulacion multi-proceso en una sola computadora (sin hardware fisico)",
        "======================================================================",
        f"Total eventos generados (Edge 01 + Edge 02) : {resumen['total_generados']}",
        f"Total eventos recibidos unicos en Fog      : {resumen['total_recibidos']}",
        f"Total mensajes recibidos en Fog (inc. dup) : {resumen['total_mensajes_recibidos_fog']}",
        f"UUID diferentes registrados en SQLite      : {resumen['uuid_unicos']}",
        f"Total eventos duplicados interceptados     : {resumen['total_duplicados']}",
        f"Porcentaje de recepcion efectiva           : {resumen['porcentaje_recepcion']} %",
        f"Latencia promedio emisor -> ACK            : {resumen['latencia_promedio_ms']} ms",
        f"Latencia minima emisor -> ACK              : {resumen['latencia_min_ms']} ms",
        f"Latencia maxima emisor -> ACK              : {resumen['latencia_max_ms']} ms",
        f"Tiempo recuperacion ultimo corte           : {resumen['tiempo_recuperacion_s']} s",
        f"Eventos pendientes actuales en colas Edge  : {resumen['pendientes_total']}",
        f"Duplicados registrados en auditoria        : {len(duplicados)}",
        f"Cortes de red registrados                  : {len(cortes)}",
    ]
    if cortes:
        lineas.append("\nDetalle de cortes de red:")
        for c in cortes:
            lineas.append(
                f"  - {c['corte_id']}: inicio={c['inicio_iso']} fin={c.get('fin_corte_iso')} "
                f"drenados={c.get('eventos_pendientes_drenados')} rec={c.get('tiempo_recuperacion_s')} s"
            )
    if resumen_extra:
        lineas.append("\n" + resumen_extra.strip())
    txt_path.write_text("\n".join(lineas) + "\n", encoding="utf-8")

    return {
        "eventos_generados": gen_path,
        "eventos_recibidos": rec_path,
        "metricas_red": met_path,
        "resumen_pruebas": txt_path,
    }
