"""Gestor de ciclo de vida de los 4 ejercicios para ahorro de CPU.

- Todos los ejercicios inician APAGADOS (0% CPU).
- Los ejercicios web (Ej. 2 y Ej. 4) levantan sus servidores dedicados al encenderse
  y terminan todo su árbol de procesos al apagarse.
- Los ejercicios Python/Tkinter (Ej. 1 y Ej. 3) habilitan su navegador web interactivo
  al instante al encenderse y permiten abrir opcionalmente su ventana Tkinter de escritorio.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil


ROOT_DIR = Path(__file__).resolve().parent
PYTHON_EXE = Path(sys.executable)
PIDS_FILE = Path(tempfile.gettempdir()) / "semana16_unified_hub_pids.json"

EJERCICIOS: dict[str, dict[str, Any]] = {
    "ej1": {
        "codigo": "EJ1",
        "titulo": "Ej. 1 · OpenCV",
        "nombre_app": "INSPECTOR LAB",
        "tipo": "embedded_python",
        "descripcion": "Inspección visual de puestos P01–P04 (Config A vs Config B con homografía).",
        "workdir": ROOT_DIR / "ejercicio1_opencv",
        "cmd_desktop": [str(PYTHON_EXE), "main.py"],
        "puerto": None,
        "url": None,
    },
    "ej2": {
        "codigo": "EJ2",
        "titulo": "Ej. 2 · LiteRT",
        "nombre_app": "VISION TFLITE LAB",
        "tipo": "web",
        "descripcion": "Clasificador TensorFlow y LiteRT float32/INT8 en Streamlit (puerto 8502).",
        "workdir": ROOT_DIR / "ejercicio2_tflite",
        "cmd": [
            str(PYTHON_EXE),
            "-m",
            "streamlit",
            "run",
            "main.py",
            "--server.port",
            "8502",
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        "puerto": 8502,
        "url": "http://127.0.0.1:8502",
    },
    "ej3": {
        "codigo": "EJ3",
        "titulo": "Ej. 3 · TinyML",
        "nombre_app": "TINYML MOTION LAB",
        "tipo": "embedded_python",
        "descripcion": "Simulador IMU 50 Hz, inferencia INT8 y compilación Arduino Nano 33 BLE Rev2.",
        "workdir": ROOT_DIR / "ejercicio3_tinyml_arduino" / "TINYML_MOTION_LAB",
        "cmd_desktop": [str(PYTHON_EXE), "main.py"],
        "puerto": None,
        "url": None,
    },
    "ej4": {
        "codigo": "EJ4",
        "titulo": "Ej. 4 · Edge–Fog",
        "nombre_app": "EDGE FOG LAB",
        "tipo": "web",
        "descripcion": "Broker MQTT, Nodo Fog SQLite, Edge 01/02 y tablero Streamlit (puerto 8503).",
        "workdir": ROOT_DIR / "ejercicio4_edge_fog",
        "cmd": [
            str(PYTHON_EXE),
            "-c",
            (
                "import subprocess, sys; "
                "from comunicacion.gestor_sistema import iniciar_sistema, detener_sistema; "
                "iniciar_sistema(); "
                "p = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'dashboard/app.py', "
                "'--server.port', '8503', '--server.address', '127.0.0.1', '--server.headless', 'true', "
                "'--browser.gatherUsageStats', 'false']); "
                "p.wait(); detener_sistema()"
            ),
        ],
        "puerto": 8503,
        "url": "http://127.0.0.1:8503",
    },
}


def _leer_registro() -> dict[str, Any]:
    if not PIDS_FILE.exists():
        return {}
    try:
        return json.loads(PIDS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _guardar_registro(reg: dict[str, Any]) -> None:
    PIDS_FILE.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def _proceso_vivo(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _puerto_activo(puerto: int | None) -> bool:
    if puerto is None:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", puerto)) == 0


def _esperar_http(url: str, timeout_s: float = 20.0) -> bool:
    salud = f"{url}/_stcore/health"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(salud, timeout=0.6) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def estado_ejercicio(clave: str) -> dict[str, Any]:
    cfg = EJERCICIOS[clave]
    reg = _leer_registro()
    pid = reg.get(f"pid_{clave}")
    vivo = _proceso_vivo(pid)
    if cfg["tipo"] == "web":
        puerto_ok = _puerto_activo(cfg["puerto"])
        encendido = vivo or puerto_ok
        if not encendido and f"pid_{clave}" in reg:
            reg.pop(f"pid_{clave}", None)
            _guardar_registro(reg)
        return {
            "encendido": encendido,
            "pid": pid if vivo else None,
            "desktop_pid": None,
            "puerto_ok": puerto_ok,
            "url": cfg["url"],
        }
    else:
        modulo_on = bool(reg.get(f"on_{clave}", False))
        if not vivo and f"pid_{clave}" in reg:
            reg.pop(f"pid_{clave}", None)
            _guardar_registro(reg)
        return {
            "encendido": modulo_on or vivo,
            "pid": pid if vivo else None,
            "desktop_pid": pid if vivo else None,
            "puerto_ok": False,
            "url": None,
        }


def encender_ejercicio(clave: str) -> dict[str, Any]:
    cfg = EJERCICIOS[clave]
    reg = _leer_registro()

    if cfg["tipo"] == "embedded_python":
        reg[f"on_{clave}"] = True
        _guardar_registro(reg)
        return estado_ejercicio(clave)

    est = estado_ejercicio(clave)
    if est["encendido"]:
        return est

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cfg["cmd"],
        cwd=str(cfg["workdir"]),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    reg[f"pid_{clave}"] = proc.pid
    _guardar_registro(reg)
    if cfg["url"]:
        _esperar_http(cfg["url"], timeout_s=20.0)
    return estado_ejercicio(clave)


def lanzar_ventana_escritorio(clave: str) -> int | None:
    """Abre opcionalmente la ventana Tkinter para Ej. 1 o Ej. 3."""
    cfg = EJERCICIOS[clave]
    if "cmd_desktop" not in cfg:
        return None
    reg = _leer_registro()
    pid_actual = reg.get(f"pid_{clave}")
    if _proceso_vivo(pid_actual):
        return pid_actual
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        cfg["cmd_desktop"],
        cwd=str(cfg["workdir"]),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    reg[f"on_{clave}"] = True
    reg[f"pid_{clave}"] = proc.pid
    _guardar_registro(reg)
    return proc.pid


def _matar_arbol_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            psutil.Process(pid).terminate()
        except psutil.Error:
            pass


def _matar_por_puerto(puerto: int) -> None:
    for conn in psutil.net_connections(kind="inet"):
        if conn.laddr and conn.laddr.port == puerto and conn.pid:
            _matar_arbol_pid(conn.pid)


def apagar_ejercicio(clave: str) -> dict[str, Any]:
    cfg = EJERCICIOS[clave]
    reg = _leer_registro()
    pid = reg.pop(f"pid_{clave}", None)
    reg[f"on_{clave}"] = False
    _guardar_registro(reg)

    if clave == "ej4":
        try:
            subprocess.run(
                [str(PYTHON_EXE), "main.py", "--modo", "detener"],
                cwd=str(cfg["workdir"]),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
            )
        except Exception:
            pass

    if pid and _proceso_vivo(pid):
        _matar_arbol_pid(pid)

    if cfg["puerto"] and _puerto_activo(cfg["puerto"]):
        _matar_por_puerto(cfg["puerto"])

    return estado_ejercicio(clave)


def apagar_todos() -> None:
    for clave in list(EJERCICIOS.keys()):
        apagar_ejercicio(clave)


def obtener_telemetria_cpu() -> dict[str, Any]:
    activos = sum(1 for k in EJERCICIOS if estado_ejercicio(k)["encendido"])
    return {
        "cpu_pct": psutil.cpu_percent(interval=0.1),
        "ram_pct": psutil.virtual_memory().percent,
        "activos": activos,
    }
