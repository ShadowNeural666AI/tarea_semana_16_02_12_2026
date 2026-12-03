"""Cliente MQTT (Paho MQTT) y gestor de broker local (Mosquitto / aMQTT)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import paho.mqtt.client as mqtt


BASE_DIR = Path(__file__).resolve().parent.parent

MQTT_HOST = "127.0.0.1"
MQTT_PORT = 1883

TOPICO_VISION = "laboratorio/edge01/vision"
TOPICO_TINYML = "laboratorio/edge02/tinyml"
TOPICO_ACK = "laboratorio/fog/confirmaciones"
TOPICO_ESTADO = "laboratorio/sistema/estado"

TOPICOS_SISTEMA = [
    TOPICO_VISION,
    TOPICO_TINYML,
    TOPICO_ACK,
    TOPICO_ESTADO,
]


def verificar_broker_activo(host: str = MQTT_HOST, port: int = MQTT_PORT, timeout: float = 0.6) -> bool:
    """Comprueba mediante socket TCP si el broker MQTT está escuchando en host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def buscar_mosquitto() -> Optional[Path]:
    """Localiza el ejecutable oficial de Eclipse Mosquitto si está instalado en el equipo."""
    en_path = shutil.which("mosquitto")
    if en_path:
        return Path(en_path)

    candidatos = [
        Path(r"C:\Program Files\mosquitto\mosquitto.exe"),
        Path(r"C:\Program Files (x86)\mosquitto\mosquitto.exe"),
        Path(r"C:\mosquitto\mosquitto.exe"),
    ]
    for ruta in candidatos:
        if ruta.exists():
            return ruta
    return None


def lanzar_broker_proceso(host: str = MQTT_HOST, port: int = MQTT_PORT) -> tuple[Optional[subprocess.Popen], str]:
    """Inicia un broker MQTT independiente si no hay uno activo en host:port.

    Prioriza Mosquitto nativo cuando está instalado; en caso contrario usa
    el broker embebido Python aMQTT compatible con MQTT 3.1.1 y Paho MQTT.
    """
    if verificar_broker_activo(host, port):
        tipo = "Mosquitto/Broker externo activo" if buscar_mosquitto() else "Broker MQTT activo en 127.0.0.1:1883"
        return None, tipo

    mosquitto_exe = buscar_mosquitto()
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    if mosquitto_exe is not None:
        conf_path = BASE_DIR / "database" / "mosquitto_local.conf"
        conf_path.parent.mkdir(parents=True, exist_ok=True)
        conf_path.write_text(
            f"listener {port} {host}\nallow_anonymous true\n",
            encoding="utf-8",
        )
        proc = subprocess.Popen(
            [str(mosquitto_exe), "-c", str(conf_path)],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        tipo = f"Mosquitto ({mosquitto_exe})"
    else:
        proc = subprocess.Popen(
            [sys.executable, "-m", "comunicacion.mqtt_client", "--broker", "--host", host, "--port", str(port)],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        tipo = "aMQTT (Broker MQTT 3.1.1 local compatible con Paho MQTT)"

    limite = time.time() + 8.0
    while time.time() < limite:
        if verificar_broker_activo(host, port, timeout=0.3):
            return proc, tipo
        if proc.poll() is not None:
            raise RuntimeError(f"El broker MQTT ({tipo}) terminó inesperadamente con código {proc.returncode}.")
        time.sleep(0.15)

    raise TimeoutError(f"El broker MQTT ({tipo}) no respondió en {host}:{port} tras 8 segundos.")


class ClienteMQTT:
    """Wrapper seguro para Paho MQTT v2 con suscripciones JSON y reconexión automática."""

    def __init__(
        self,
        client_id: str,
        host: str = MQTT_HOST,
        port: int = MQTT_PORT,
        keepalive: int = 30,
    ) -> None:
        self.client_id = client_id
        self.host = host
        self.port = port
        self.keepalive = keepalive

        self._conectado = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: dict[str, list[Callable[[str, dict[str, Any]], None]]] = {}
        self._suscripciones_qos: dict[str, int] = {}

        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"{client_id}-{int(time.time() * 1000) % 100000}",
            protocol=mqtt.MQTTv311,
            clean_session=True,
        )
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code == 0 or not getattr(reason_code, "is_failure", False):
            self._conectado.set()
            with self._lock:
                items = list(self._suscripciones_qos.items())
            for topico, qos in items:
                client.subscribe(topico, qos=qos)
        else:
            self._conectado.clear()

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None) -> None:
        self._conectado.clear()

    def _on_message(self, client, userdata, msg) -> None:
        try:
            texto = msg.payload.decode("utf-8", errors="replace")
            datos = json.loads(texto)
            if not isinstance(datos, dict):
                return
        except Exception:
            return

        with self._lock:
            callbacks = []
            for filtro, cbs in self._callbacks.items():
                if mqtt.topic_matches_sub(filtro, msg.topic):
                    callbacks.extend(cbs)

        for cb in callbacks:
            try:
                cb(msg.topic, datos)
            except Exception:
                pass

    def conectar(self, timeout: float = 5.0) -> bool:
        """Conecta al broker e inicia el hilo de red de Paho MQTT."""
        if self._conectado.is_set():
            return True
        self._client.connect_async(self.host, self.port, keepalive=self.keepalive)
        self._client.loop_start()
        return self._conectado.wait(timeout=timeout)

    def desconectar(self) -> None:
        """Detiene el hilo de red y cierra la conexión MQTT."""
        self._conectado.clear()
        try:
            self._client.disconnect()
        except Exception:
            pass
        try:
            self._client.loop_stop()
        except Exception:
            pass

    def esta_conectado(self) -> bool:
        """Indica si la sesión MQTT está conectada al broker."""
        return self._conectado.is_set()

    def suscribir(
        self,
        topico: str,
        callback: Callable[[str, dict[str, Any]], None],
        qos: int = 1,
    ) -> None:
        """Registra un callback para recibir mensajes JSON en el tópico indicado."""
        with self._lock:
            self._callbacks.setdefault(topico, []).append(callback)
            self._suscripciones_qos[topico] = qos
        if self._conectado.is_set():
            self._client.subscribe(topico, qos=qos)

    def publicar_json(
        self,
        topico: str,
        payload: dict[str, Any],
        qos: int = 1,
        retain: bool = False,
        wait: bool = False,
    ) -> bool:
        """Publica un diccionario serializado en JSON con el QoS especificado."""
        if not self._conectado.is_set():
            return False
        raw = json.dumps(payload, ensure_ascii=False)
        info = self._client.publish(topico, payload=raw, qos=qos, retain=retain)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            return False
        if wait:
            try:
                info.wait_for_publish(timeout=2.5)
            except Exception:
                return False
        return True


async def _correr_broker_amqtt(host: str, port: int) -> None:
    from amqtt.broker import Broker

    logging.getLogger("amqtt").setLevel(logging.WARNING)
    config = {
        "listeners": {
            "default": {
                "type": "tcp",
                "bind": f"{host}:{port}",
                "max_connections": 64,
            }
        },
        "sys_interval": 0,
        "auth": {
            "allow-anonymous": True,
            "plugins": ["auth_anonymous"],
        },
        "topic-check": {
            "enabled": False,
        },
    }
    broker = Broker(config)
    await broker.start()
    try:
        while True:
            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        pass
    finally:
        await broker.shutdown()


def ejecutar_broker_amqtt(host: str = MQTT_HOST, port: int = MQTT_PORT) -> None:
    """Punto de entrada bloqueante para ejecutar el broker aMQTT en proceso independiente."""
    try:
        asyncio.run(_correr_broker_amqtt(host, port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Servicio de broker MQTT local para EDGE FOG LAB")
    parser.add_argument("--broker", action="store_true", help="Inicia el broker MQTT local (aMQTT)")
    parser.add_argument("--host", default=MQTT_HOST)
    parser.add_argument("--port", type=int, default=MQTT_PORT)
    args = parser.parse_args()
    if args.broker:
        ejecutar_broker_amqtt(args.host, args.port)
