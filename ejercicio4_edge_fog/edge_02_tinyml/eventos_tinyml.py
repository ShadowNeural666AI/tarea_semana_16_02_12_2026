"""Nodo Edge 02 (TinyML): simulación triaxial, inferencia local, cola persistente y MQTT."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.cola_persistente import ColaPersistente
from comunicacion.mqtt_client import (
    MQTT_HOST,
    MQTT_PORT,
    TOPICO_ACK,
    TOPICO_ESTADO,
    TOPICO_TINYML,
    ClienteMQTT,
)
from comunicacion.simulador_red import (
    consumir_generacion_local,
    obtener_estado_red,
    registrar_recuperacion_corte,
)
from edge_02_tinyml.simulador_movimiento import (
    CLASES,
    ClasificadorMovimientoEdge,
    generar_ventana_acelerometro,
)


class NodoEdgeTinyML:
    """Proceso independiente para EDGE-02 (Acelerómetro simulado + TinyML + Cola Persistente)."""

    def __init__(self, host: str = MQTT_HOST, port: int = MQTT_PORT, intervalo_s: float = 4.0) -> None:
        self.origen = "EDGE-02"
        self.host = host
        self.port = port
        self.intervalo_s = intervalo_s
        self.cola = ColaPersistente(self.origen)
        self.cliente = ClienteMQTT(client_id=self.origen, host=host, port=port)
        self.clasificador = ClasificadorMovimientoEdge()
        self._rng = np.random.default_rng()
        self._detener = threading.Event()
        self._evento_inmediato = threading.Event()
        self._lock = threading.Lock()
        self._indice_clase = 0
        self._corte_activo_id: Optional[str] = None
        self._drenando_corte_id: Optional[str] = None
        self._drenados_en_corte = 0
        self._ultimo_trigger_local_ts = time.time()

    def _manejar_ack(self, topico: str, datos: dict[str, Any]) -> None:
        if datos.get("origen_destino") not in (self.origen, None):
            return
        evt_id = str(datos.get("id", ""))
        estado = str(datos.get("estado", ""))
        duplicado = bool(datos.get("duplicado", False))
        if estado in ("ACK_NUEVO", "ACK_DUPLICADO"):
            lat_ms = self.cola.confirmar_ack(evt_id, ack_ts=time.time(), duplicado=duplicado)
            with self._lock:
                if self._drenando_corte_id and self.cola.contar_pendientes() == 0:
                    rec_s = registrar_recuperacion_corte(self._drenando_corte_id, self._drenados_en_corte)
                    print(
                        f"[EDGE-02] Cola drenada tras corte ({self._drenando_corte_id}) en {rec_s} s.",
                        flush=True,
                    )
                    self._drenando_corte_id = None
                    self._drenados_en_corte = 0
            print(
                f"[EDGE-02] ACK recibido ({estado}) id={evt_id} latencia={lat_ms} ms pendientes={self.cola.contar_pendientes()}",
                flush=True,
            )

    def _manejar_estado(self, topico: str, datos: dict[str, Any]) -> None:
        if datos.get("tipo") != "comando":
            return
        accion = str(datos.get("accion", ""))
        if accion in ("generar_todos", "generar_tinyml"):
            self._evento_inmediato.set()
        elif accion == "reenviar_evento" and datos.get("evento"):
            evt = datos["evento"]
            if evt.get("origen") == self.origen:
                self._reenviar_evento_existente(evt)

    def _reenviar_evento_existente(self, evento: dict[str, Any]) -> None:
        estado_red = obtener_estado_red()
        if not estado_red["conectado"] or not self.cliente.esta_conectado():
            print(f"[EDGE-02] No se pudo reenviar id={evento.get('id')} porque el enlace está interrumpido.", flush=True)
            return
        self.cliente.publicar_json(TOPICO_TINYML, evento, qos=1)
        print(f"[EDGE-02] Reenvío intencional para prueba de duplicado id={evento.get('id')}", flush=True)

    def generar_evento_movimiento(self, clase_forzada: Optional[str] = None) -> dict[str, Any]:
        """Simula una ventana X, Y, Z, clasifica localmente y guarda el evento en cola persistente."""
        if clase_forzada is None:
            clase_forzada = CLASES[self._indice_clase % len(CLASES)]
            self._indice_clase += 1

        ventana, clase_real_sim = generar_ventana_acelerometro(clase_objetivo=clase_forzada, rng=self._rng)
        inf = self.clasificador.clasificar_ventana(ventana)
        estado_red = obtener_estado_red()
        en_corte = not estado_red["conectado"]

        evt = {
            "id": f"evt-mov-{uuid.uuid4().hex[:10]}",
            "origen": self.origen,
            "fecha_hora": datetime.now().isoformat(timespec="seconds"),
            "tipo": "movimiento",
            "puesto": None,
            "resultado": inf["resultado"],
            "metadatos": {
                "confianza": inf["confianza"],
                "probabilidades": inf["probabilidades"],
                "ax_media": inf["ax_media"],
                "ay_media": inf["ay_media"],
                "az_media": inf["az_media"],
                "serie_xyz": inf["serie_xyz"],
                "modo_clasificador": inf["modo_clasificador"],
                "modelo_archivo": inf["modelo_archivo"],
                "clase_simulada": clase_real_sim,
                "simulado": True,
                "hardware_fisico": False,
            },
        }
        self.cola.encolar_evento(evt, TOPICO_TINYML, en_corte=en_corte)
        return evt

    def _procesar_cola_pendiente(self) -> None:
        estado_red = obtener_estado_red()
        conectado_red = estado_red["conectado"]

        if not conectado_red:
            if estado_red.get("corte_id"):
                with self._lock:
                    self._corte_activo_id = estado_red["corte_id"]
            if self.cliente.esta_conectado():
                self.cliente.desconectar()
            return

        if not self.cliente.esta_conectado():
            self.cliente.conectar(timeout=3.0)

        if not self.cliente.esta_conectado():
            return

        with self._lock:
            if self._corte_activo_id is not None:
                pendientes_pre = self.cola.contar_pendientes()
                if pendientes_pre > 0:
                    self._drenando_corte_id = self._corte_activo_id
                    self._drenados_en_corte = pendientes_pre
                self._corte_activo_id = None

        pendientes = self.cola.obtener_pendientes(limite=50)
        ahora = time.time()
        for item in pendientes:
            ultimo = item.get("ultimo_envio_ts")
            if ultimo is not None and (ahora - float(ultimo)) < 3.0:
                continue
            ts_envio = time.time()
            self.cola.marcar_enviado(item["evento_id"], envio_ts=ts_envio)
            ok = self.cliente.publicar_json(item["topico"], item["payload"], qos=1)
            if not ok:
                break
            time.sleep(0.02)

    def _publicar_heartbeat(self) -> None:
        estado_red = obtener_estado_red()
        pend = self.cola.contar_pendientes()
        if estado_red["conectado"] and self.cliente.esta_conectado():
            self.cliente.publicar_json(
                TOPICO_ESTADO,
                {
                    "tipo": "heartbeat",
                    "nodo": self.origen,
                    "estado": "ACTIVO",
                    "modo": self.clasificador.modo,
                    "cola_pendiente": pend,
                    "fecha_hora": datetime.now().isoformat(timespec="seconds"),
                    "detalles": {
                        "modelo": self.clasificador.modelo_path.name if self.clasificador.modelo_path else "N/A",
                        "enlace_simulado": "CONECTADO",
                    },
                },
                qos=0,
            )

    def ejecutar(self) -> None:
        self.cliente.suscribir(TOPICO_ACK, self._manejar_ack, qos=1)
        self.cliente.suscribir(TOPICO_ESTADO, self._manejar_estado, qos=1)
        self.cliente.conectar(timeout=5.0)
        print(f"[EDGE-02] Nodo TinyML operativo (modo={self.clasificador.modo}).", flush=True)

        proximo_ciclo = time.time()
        proximo_hb = time.time()

        while not self._detener.is_set():
            nuevo_trig = consumir_generacion_local(self.origen, self._ultimo_trigger_local_ts)
            if nuevo_trig is not None:
                self._ultimo_trigger_local_ts = nuevo_trig
                self._evento_inmediato.set()

            ahora = time.time()
            if self._evento_inmediato.is_set() or ahora >= proximo_ciclo:
                self._evento_inmediato.clear()
                evt = self.generar_evento_movimiento()
                print(
                    f"[EDGE-02] Clasificado: {evt['resultado']} ({evt['metadatos']['confianza']}) "
                    f"Pendientes: {self.cola.contar_pendientes()}",
                    flush=True,
                )
                proximo_ciclo = time.time() + self.intervalo_s

            self._procesar_cola_pendiente()

            if time.time() >= proximo_hb:
                self._publicar_heartbeat()
                proximo_hb = time.time() + 2.0

            self._detener.wait(0.25)

        self.cliente.desconectar()
        print("[EDGE-02] Nodo TinyML detenido.", flush=True)

    def detener(self) -> None:
        self._detener.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodo Edge 02 - TinyML Movimiento")
    parser.add_argument("--host", default=MQTT_HOST)
    parser.add_argument("--port", type=int, default=MQTT_PORT)
    parser.add_argument("--intervalo", type=float, default=4.0)
    args = parser.parse_args()

    nodo = NodoEdgeTinyML(host=args.host, port=args.port, intervalo_s=args.intervalo)

    def _sig_handler(signum, frame) -> None:
        nodo.detener()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    nodo.ejecutar()


if __name__ == "__main__":
    main()
