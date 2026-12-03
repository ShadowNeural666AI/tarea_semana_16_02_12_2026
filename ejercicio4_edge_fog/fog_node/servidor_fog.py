"""Servidor central del Nodo Fog: recepción MQTT, validación, deduplicación, SQLite y ACK."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.mqtt_client import (
    MQTT_HOST,
    MQTT_PORT,
    TOPICO_ESTADO,
    TOPICO_TINYML,
    TOPICO_VISION,
    ClienteMQTT,
)
from fog_node.almacenamiento import (
    actualizar_heartbeat_nodo,
    inicializar_db,
    registrar_evento_fog,
)
from fog_node.confirmaciones import enviar_ack
from fog_node.deduplicacion import validar_evento_json


class ServidorFog:
    """Proceso independiente que centraliza los eventos de los nodos Edge en SQLite."""

    def __init__(self, host: str = MQTT_HOST, port: int = MQTT_PORT) -> None:
        self.host = host
        self.port = port
        self._detener = threading.Event()
        self.cliente = ClienteMQTT(client_id="FOG-01", host=host, port=port)
        self._procesados = 0
        self._duplicados = 0
        self._invalidos = 0

    def _manejar_evento_edge(self, topico: str, datos: dict[str, Any]) -> None:
        valido, detalle = validar_evento_json(datos)
        evt_id = str(datos.get("id", "sin-id"))
        origen = str(datos.get("origen", "DESCONOCIDO"))

        if not valido:
            self._invalidos += 1
            enviar_ack(
                self.cliente,
                evento_id=evt_id,
                origen_destino=origen,
                estado="NACK_INVALIDO",
                duplicado=False,
                detalle=detalle,
            )
            print(f"[FOG-01] NACK_INVALIDO ({topico}) id={evt_id}: {detalle}", flush=True)
            return

        nuevo, duplicado, msg = registrar_evento_fog(datos)
        if duplicado:
            self._duplicados += 1
            enviar_ack(
                self.cliente,
                evento_id=evt_id,
                origen_destino=origen,
                estado="ACK_DUPLICADO",
                duplicado=True,
                detalle=msg,
            )
            print(f"[FOG-01] DUPLICADO interceptado id={evt_id} origen={origen}", flush=True)
        elif nuevo:
            self._procesados += 1
            enviar_ack(
                self.cliente,
                evento_id=evt_id,
                origen_destino=origen,
                estado="ACK_NUEVO",
                duplicado=False,
                detalle=msg,
            )
            print(
                f"[FOG-01] Almacenado id={evt_id} origen={origen} tipo={datos['tipo']} "
                f"puesto={datos.get('puesto')} resultado={datos['resultado']}",
                flush=True,
            )

    def _manejar_estado_sistema(self, topico: str, datos: dict[str, Any]) -> None:
        if datos.get("tipo") == "heartbeat" and datos.get("nodo"):
            actualizar_heartbeat_nodo(
                nodo=str(datos["nodo"]),
                estado=str(datos.get("estado", "ACTIVO")),
                modo=str(datos.get("modo", "")),
                cola_pendiente=int(datos.get("cola_pendiente", 0)),
                detalles=datos.get("detalles") if isinstance(datos.get("detalles"), dict) else {},
            )

    def ejecutar(self) -> None:
        inicializar_db()
        self.cliente.suscribir(TOPICO_VISION, self._manejar_evento_edge, qos=1)
        self.cliente.suscribir(TOPICO_TINYML, self._manejar_evento_edge, qos=1)
        self.cliente.suscribir(TOPICO_ESTADO, self._manejar_estado_sistema, qos=1)

        while not self._detener.is_set():
            if self.cliente.conectar(timeout=5.0):
                break
            print("[FOG-01] Esperando broker MQTT en 127.0.0.1:1883...", flush=True)
            time.sleep(1.0)

        print("[FOG-01] Servidor Fog operativo y escuchando tópicos Edge.", flush=True)

        while not self._detener.is_set():
            detalles = {
                "procesados": self._procesados,
                "duplicados": self._duplicados,
                "invalidos": self._invalidos,
                "mqtt_conectado": self.cliente.esta_conectado(),
            }
            actualizar_heartbeat_nodo(
                nodo="FOG-01",
                estado="ACTIVO" if self.cliente.esta_conectado() else "DESCONECTADO",
                modo="SQLITE_WAL+MQTT",
                cola_pendiente=0,
                detalles=detalles,
            )
            self.cliente.publicar_json(
                TOPICO_ESTADO,
                {
                    "tipo": "heartbeat",
                    "nodo": "FOG-01",
                    "estado": "ACTIVO" if self.cliente.esta_conectado() else "DESCONECTADO",
                    "modo": "SQLITE_WAL+MQTT",
                    "cola_pendiente": 0,
                    "fecha_hora": datetime.now().isoformat(timespec="seconds"),
                    "detalles": detalles,
                },
                qos=0,
            )
            self._detener.wait(2.0)

        self.cliente.desconectar()
        print("[FOG-01] Servidor Fog detenido.", flush=True)

    def detener(self) -> None:
        self._detener.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor central Nodo Fog - EDGE FOG LAB")
    parser.add_argument("--host", default=MQTT_HOST)
    parser.add_argument("--port", type=int, default=MQTT_PORT)
    args = parser.parse_args()

    servidor = ServidorFog(host=args.host, port=args.port)

    def _sig_handler(signum, frame) -> None:
        servidor.detener()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    servidor.ejecutar()


if __name__ == "__main__":
    main()
