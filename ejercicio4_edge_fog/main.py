"""Punto de entrada principal de EDGE FOG LAB.

Permite lanzar la simulación multi-proceso completa (Broker MQTT, Nodo Fog,
Nodo Edge 01, Nodo Edge 02 y Dashboard Streamlit) o ejecutar las pruebas
experimentales automatizadas de los tres escenarios.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.gestor_sistema import (
    detener_sistema,
    iniciar_sistema,
)


def _elegir_puerto_disponible(puerto_inicial: int) -> int:
    for puerto in range(puerto_inicial, puerto_inicial + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", puerto)) != 0:
                return puerto
    return puerto_inicial


def main() -> None:
    parser = argparse.ArgumentParser(description="EDGE FOG LAB - Sistema Inteligente de Monitoreo de Laboratorio")
    parser.add_argument(
        "--modo",
        choices=["completo", "nodos", "dashboard", "experimentos", "detener"],
        default="completo",
        help="Modo de ejecución del sistema.",
    )
    parser.add_argument("--puerto-ui", type=int, default=8501, help="Puerto HTTP para Streamlit.")
    args = parser.parse_args()

    if args.modo == "detener":
        det = detener_sistema()
        print(f"[MAIN] Procesos detenidos: {det}")
        return

    if args.modo == "experimentos":
        from experimentos import ejecutar_suite_experimental

        ejecutar_suite_experimental()
        return

    if args.modo == "nodos":
        info = iniciar_sistema()
        print(f"[MAIN] Nodos iniciados ({info['broker_tipo']}): {info['pids']}")
        print("[MAIN] Presione Ctrl+C para detener todos los procesos.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            detener_sistema()
        return

    if args.modo in ("completo", "dashboard"):
        puerto_ui = _elegir_puerto_disponible(args.puerto_ui)
        if args.modo == "completo":
            info = iniciar_sistema()
            print(f"[MAIN] Arquitectura Edge–Fog iniciada ({info['broker_tipo']}): {info['pids']}")

        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(BASE_DIR / "dashboard" / "app.py"),
            "--server.port",
            str(puerto_ui),
            "--server.headless",
            "false",
        ]
        print(f"[MAIN] Lanzando tablero Streamlit en http://localhost:{puerto_ui}")
        try:
            subprocess.run(cmd, cwd=str(BASE_DIR))
        except KeyboardInterrupt:
            pass
        finally:
            if args.modo == "completo":
                detener_sistema()


if __name__ == "__main__":
    main()
