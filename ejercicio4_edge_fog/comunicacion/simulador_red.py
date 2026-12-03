"""Simulador de estado de red y cortes de comunicación Edge–Fog."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional


BASE_DIR = Path(__file__).resolve().parent.parent
RED_DB_PATH = BASE_DIR / "database" / "red_estado.db"


def _iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time())
    return dt.isoformat(timespec="seconds")


@contextmanager
def _conectar() -> Iterator[sqlite3.Connection]:
    RED_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(RED_DB_PATH), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS estado_enlace (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                conectado INTEGER NOT NULL,
                motivo TEXT NOT NULL,
                corte_id TEXT,
                inicio_corte_ts REAL,
                fin_programado_ts REAL,
                restablecido_ts REAL,
                latencia_extra_ms REAL NOT NULL DEFAULT 0.0,
                actualizado_iso TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS historial_cortes (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                corte_id TEXT UNIQUE NOT NULL,
                inicio_ts REAL NOT NULL,
                inicio_iso TEXT NOT NULL,
                fin_corte_ts REAL,
                fin_corte_iso TEXT,
                recuperacion_completada_ts REAL,
                tiempo_recuperacion_s REAL,
                eventos_pendientes_drenados INTEGER NOT NULL DEFAULT 0,
                motivo TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS solicitudes_locales (
                origen TEXT PRIMARY KEY,
                ultimo_trigger_ts REAL NOT NULL DEFAULT 0.0
            );
            """
        )
        row = conn.execute("SELECT id FROM estado_enlace WHERE id = 1").fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO estado_enlace (
                    id, conectado, motivo, corte_id, inicio_corte_ts,
                    fin_programado_ts, restablecido_ts, latencia_extra_ms, actualizado_iso
                ) VALUES (1, 1, 'Enlace operativo', NULL, NULL, NULL, NULL, 0.0, ?)
                """,
                (_iso(),),
            )
        yield conn
    finally:
        conn.close()


def obtener_estado_red() -> dict[str, Any]:
    """Devuelve el estado actual del enlace; restablece automáticamente si expiró la duración."""
    ahora = time.time()
    with _conectar() as conn:
        row = conn.execute("SELECT * FROM estado_enlace WHERE id = 1").fetchone()
        conectado = bool(row["conectado"])
        fin_prog = row["fin_programado_ts"]

        if not conectado and fin_prog is not None and ahora >= float(fin_prog):
            corte_id = row["corte_id"]
            conn.execute(
                """
                UPDATE estado_enlace
                SET conectado = 1,
                    motivo = 'Conexión restablecida automáticamente tras corte programado',
                    fin_programado_ts = NULL,
                    restablecido_ts = ?,
                    actualizado_iso = ?
                WHERE id = 1
                """,
                (ahora, _iso(ahora)),
            )
            if corte_id:
                conn.execute(
                    """
                    UPDATE historial_cortes
                    SET fin_corte_ts = COALESCE(fin_corte_ts, ?),
                        fin_corte_iso = COALESCE(fin_corte_iso, ?)
                    WHERE corte_id = ?
                    """,
                    (ahora, _iso(ahora), corte_id),
                )
            row = conn.execute("SELECT * FROM estado_enlace WHERE id = 1").fetchone()

        restante_s = 0.0
        if not bool(row["conectado"]) and row["fin_programado_ts"] is not None:
            restante_s = max(0.0, float(row["fin_programado_ts"]) - ahora)

        return {
            "conectado": bool(row["conectado"]),
            "motivo": row["motivo"],
            "corte_id": row["corte_id"],
            "inicio_corte_ts": row["inicio_corte_ts"],
            "fin_programado_ts": row["fin_programado_ts"],
            "restablecido_ts": row["restablecido_ts"],
            "latencia_extra_ms": float(row["latencia_extra_ms"]),
            "segundos_restantes": round(restante_s, 1),
            "actualizado_iso": row["actualizado_iso"],
        }


def interrumpir_red(duracion_s: Optional[float] = 30.0, motivo: str = "Interrupción simulada de 30 segundos") -> dict[str, Any]:
    """Simula una pérdida de enlace Edge–Fog durante duracion_s segundos (o indefinida si es None)."""
    ahora = time.time()
    corte_id = f"corte-{uuid.uuid4().hex[:8]}"
    fin_prog = (ahora + float(duracion_s)) if duracion_s is not None else None
    with _conectar() as conn:
        conn.execute(
            """
            UPDATE estado_enlace
            SET conectado = 0,
                motivo = ?,
                corte_id = ?,
                inicio_corte_ts = ?,
                fin_programado_ts = ?,
                restablecido_ts = NULL,
                actualizado_iso = ?
            WHERE id = 1
            """,
            (motivo, corte_id, ahora, fin_prog, _iso(ahora)),
        )
        conn.execute(
            """
            INSERT INTO historial_cortes (corte_id, inicio_ts, inicio_iso, motivo)
            VALUES (?, ?, ?, ?)
            """,
            (corte_id, ahora, _iso(ahora), motivo),
        )
    return obtener_estado_red()


def restablecer_red(motivo: str = "Conexión restablecida manualmente") -> dict[str, Any]:
    """Restaura inmediatamente la comunicación simulada entre Edge y Fog."""
    ahora = time.time()
    with _conectar() as conn:
        row = conn.execute("SELECT corte_id, conectado FROM estado_enlace WHERE id = 1").fetchone()
        corte_id = row["corte_id"]
        if not bool(row["conectado"]):
            conn.execute(
                """
                UPDATE estado_enlace
                SET conectado = 1,
                    motivo = ?,
                    fin_programado_ts = NULL,
                    restablecido_ts = ?,
                    actualizado_iso = ?
                WHERE id = 1
                """,
                (motivo, ahora, _iso(ahora)),
            )
            if corte_id:
                conn.execute(
                    """
                    UPDATE historial_cortes
                    SET fin_corte_ts = COALESCE(fin_corte_ts, ?),
                        fin_corte_iso = COALESCE(fin_corte_iso, ?)
                    WHERE corte_id = ?
                    """,
                    (ahora, _iso(ahora), corte_id),
                )
    return obtener_estado_red()


def registrar_recuperacion_corte(corte_id: str, eventos_drenados: int) -> Optional[float]:
    """Registra el tiempo exacto de recuperación desde el restablecimiento hasta drenar la cola."""
    ahora = time.time()
    with _conectar() as conn:
        row = conn.execute(
            "SELECT fin_corte_ts, recuperacion_completada_ts FROM historial_cortes WHERE corte_id = ?",
            (corte_id,),
        ).fetchone()
        if row is None or row["fin_corte_ts"] is None:
            return None
        tiempo_rec = max(0.0, ahora - float(row["fin_corte_ts"]))
        # Conserva el tiempo máximo entre los nodos Edge si ambos drenaron cola
        prev_rec = row["tiempo_recuperacion_s"] if "tiempo_recuperacion_s" in row.keys() else None
        tiempo_final = max(tiempo_rec, float(prev_rec)) if prev_rec is not None else tiempo_rec
        conn.execute(
            """
            UPDATE historial_cortes
            SET recuperacion_completada_ts = ?,
                tiempo_recuperacion_s = ?,
                eventos_pendientes_drenados = eventos_pendientes_drenados + ?
            WHERE corte_id = ?
            """,
            (ahora, round(tiempo_final, 4), int(eventos_drenados), corte_id),
        )
        return round(tiempo_final, 4)


def obtener_historial_cortes() -> list[dict[str, Any]]:
    """Devuelve el historial de cortes y tiempos de recuperación medidos."""
    with _conectar() as conn:
        rows = conn.execute("SELECT * FROM historial_cortes ORDER BY seq DESC").fetchall()
        return [dict(r) for r in rows]


def solicitar_generacion_local() -> float:
    """Registra una solicitud local para EDGE-01 y EDGE-02 (funciona incluso durante cortes de red)."""
    ahora = time.time()
    with _conectar() as conn:
        for origen in ("EDGE-01", "EDGE-02"):
            conn.execute(
                """
                INSERT INTO solicitudes_locales (origen, ultimo_trigger_ts)
                VALUES (?, ?)
                ON CONFLICT(origen) DO UPDATE SET ultimo_trigger_ts = excluded.ultimo_trigger_ts
                """,
                (origen, ahora),
            )
    return ahora


def consumir_generacion_local(origen: str, ultimo_visto_ts: float) -> Optional[float]:
    """Devuelve el nuevo timestamp de trigger si hay una solicitud pendiente para el nodo Edge."""
    with _conectar() as conn:
        row = conn.execute(
            "SELECT ultimo_trigger_ts FROM solicitudes_locales WHERE origen = ?",
            (origen,),
        ).fetchone()
        if row is not None and float(row["ultimo_trigger_ts"]) > ultimo_visto_ts:
            return float(row["ultimo_trigger_ts"])
        return None
