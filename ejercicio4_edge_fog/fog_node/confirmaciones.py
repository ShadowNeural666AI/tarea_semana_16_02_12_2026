"""Construcción y envío de confirmaciones ACK/NACK desde el nodo Fog."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from comunicacion.mqtt_client import ClienteMQTT, TOPICO_ACK


def construir_ack(
    evento_id: str,
    origen_destino: str,
    estado: str,
    duplicado: bool = False,
    detalle: str = "",
) -> dict[str, Any]:
    """Construye el mensaje JSON de confirmación que responde el nodo Fog."""
    ahora = time.time()
    return {
        "id": evento_id,
        "origen": "FOG-01",
        "origen_destino": origen_destino,
        "estado": estado,
        "duplicado": duplicado,
        "detalle": detalle,
        "fecha_hora": datetime.fromtimestamp(ahora).isoformat(timespec="milliseconds"),
        "fog_ts": ahora,
    }


def enviar_ack(
    cliente_mqtt: ClienteMQTT,
    evento_id: str,
    origen_destino: str,
    estado: str,
    duplicado: bool = False,
    detalle: str = "",
) -> bool:
    """Publica la confirmación ACK sobre el tópico laboratorio/fog/confirmaciones."""
    payload = construir_ack(
        evento_id=evento_id,
        origen_destino=origen_destino,
        estado=estado,
        duplicado=duplicado,
        detalle=detalle,
    )
    return cliente_mqtt.publicar_json(TOPICO_ACK, payload, qos=1)
