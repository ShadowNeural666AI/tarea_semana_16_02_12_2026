"""Validación de estructura JSON y lógica de deduplicación por UUID para el nodo Fog."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any, Tuple


PUESTOS_VALIDOS = {"P01", "P02", "P03", "P04"}
TIPOS_VALIDOS = {"estado_puesto", "movimiento"}

ESTADOS_VISION_VALIDOS = {"LIBRE", "OCUPADO", "MANTENIMIENTO", "SIN SEÑAL", "SIN SENAL"}
ESTADOS_TINYML_VALIDOS = {
    "REPOSO HORIZONTAL",
    "INCLINACIÓN SOSTENIDA",
    "INCLINACION SOSTENIDA",
    "OSCILACIÓN",
    "OSCILACION",
}


def validar_evento_json(evento: Any) -> Tuple[bool, str]:
    """Valida los campos obligatorios y reglas de esquema del evento JSON."""
    if not isinstance(evento, dict):
        return False, "El mensaje no es un objeto JSON válido."

    campos_obligatorios = ("id", "origen", "fecha_hora", "tipo", "resultado")
    for campo in campos_obligatorios:
        val = evento.get(campo)
        if not isinstance(val, str) or not val.strip():
            return False, f"Campo obligatorio faltante o vacío: '{campo}'."

    try:
        datetime.fromisoformat(evento["fecha_hora"].replace("Z", "+00:00"))
    except ValueError:
        return False, f"Formato de 'fecha_hora' inválido: '{evento['fecha_hora']}'."

    tipo = evento["tipo"].strip()
    if tipo not in TIPOS_VALIDOS:
        return False, f"Tipo de evento no soportado: '{tipo}'."

    resultado = evento["resultado"].strip().upper()
    puesto = evento.get("puesto")

    if tipo == "estado_puesto":
        if not isinstance(puesto, str) or puesto.strip() not in PUESTOS_VALIDOS:
            return False, f"El código de 'puesto' es obligatorio para eventos visuales (P01..P04); recibido: {puesto!r}."
        if resultado not in ESTADOS_VISION_VALIDOS:
            return False, f"Resultado visual inválido: '{resultado}'."
    else:
        if puesto is not None and not isinstance(puesto, str):
            return False, "El campo opcional 'puesto' en movimientos debe ser string o null."
        if resultado not in ESTADOS_TINYML_VALIDOS:
            return False, f"Resultado TinyML inválido: '{resultado}'."

    return True, "OK"


def verificar_uuid_existente(conn: sqlite3.Connection, evento_id: str) -> bool:
    """Consulta si un UUID ya fue registrado previamente en eventos_recibidos."""
    row = conn.execute("SELECT 1 FROM eventos_recibidos WHERE id = ? LIMIT 1", (evento_id,)).fetchone()
    return row is not None
