"""Cola persistente local en SQLite para tolerancia a interrupciones en nodos Edge."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional


BASE_DIR = Path(__file__).resolve().parent.parent


class ColaPersistente:
    """Almacena eventos localmente en SQLite y solo elimina pendientes tras recibir ACK."""

    def __init__(self, origen: str, db_path: Optional[Path] = None) -> None:
        self.origen = origen
        slug = origen.lower().replace("-", "").replace(" ", "_")
        self.db_path = db_path or (BASE_DIR / "database" / f"cola_{slug}.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inicializar_db()

    @contextmanager
    def _conectar(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
        finally:
            conn.close()

    def _inicializar_db(self) -> None:
        with self._lock, self._conectar() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cola_pendientes (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    evento_id TEXT UNIQUE NOT NULL,
                    topico TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    creado_ts REAL NOT NULL,
                    creado_iso TEXT NOT NULL,
                    primer_envio_ts REAL,
                    ultimo_envio_ts REAL,
                    intentos INTEGER NOT NULL DEFAULT 0,
                    en_corte INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS registro_generados (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    evento_id TEXT UNIQUE NOT NULL,
                    origen TEXT NOT NULL,
                    fecha_hora TEXT NOT NULL,
                    tipo TEXT NOT NULL,
                    puesto TEXT,
                    resultado TEXT NOT NULL,
                    es_simulado INTEGER NOT NULL DEFAULT 1,
                    creado_ts REAL NOT NULL,
                    primer_envio_ts REAL,
                    ack_ts REAL,
                    latencia_ack_ms REAL,
                    estado_envio TEXT NOT NULL DEFAULT 'PENDIENTE',
                    en_corte INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def encolar_evento(self, evento: dict[str, Any], topico: str, en_corte: bool = False) -> None:
        """Guarda el evento en la cola persistente local antes de intentar transmitirlo."""
        ahora = time.time()
        ahora_iso = datetime.fromtimestamp(ahora).isoformat(timespec="milliseconds")
        payload_str = json.dumps(evento, ensure_ascii=False)
        es_sim = 1 if evento.get("metadatos", {}).get("simulado", True) else 0

        with self._lock, self._conectar() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO cola_pendientes (
                        evento_id, topico, payload_json, creado_ts, creado_iso, en_corte
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (evento["id"], topico, payload_str, ahora, ahora_iso, int(en_corte)),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO registro_generados (
                        evento_id, origen, fecha_hora, tipo, puesto, resultado,
                        es_simulado, creado_ts, estado_envio, en_corte, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDIENTE', ?, ?)
                    """,
                    (
                        evento["id"],
                        evento["origen"],
                        evento["fecha_hora"],
                        evento["tipo"],
                        evento.get("puesto"),
                        evento["resultado"],
                        es_sim,
                        ahora,
                        int(en_corte),
                        payload_str,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def obtener_pendientes(self, limite: int = 100) -> list[dict[str, Any]]:
        """Retorna eventos pendientes en estricto orden FIFO (seq ASC)."""
        with self._lock, self._conectar() as conn:
            rows = conn.execute(
                "SELECT * FROM cola_pendientes ORDER BY seq ASC LIMIT ?",
                (int(limite),),
            ).fetchall()
            salida = []
            for r in rows:
                item = dict(r)
                item["payload"] = json.loads(item["payload_json"])
                salida.append(item)
            return salida

    def marcar_enviado(self, evento_id: str, envio_ts: Optional[float] = None) -> None:
        """Registra la marca de tiempo de envío en el emisor para medir latencia hasta ACK."""
        ts = envio_ts if envio_ts is not None else time.time()
        with self._lock, self._conectar() as conn:
            conn.execute(
                """
                UPDATE cola_pendientes
                SET primer_envio_ts = COALESCE(primer_envio_ts, ?),
                    ultimo_envio_ts = ?,
                    intentos = intentos + 1
                WHERE evento_id = ?
                """,
                (ts, ts, evento_id),
            )
            conn.execute(
                """
                UPDATE registro_generados
                SET primer_envio_ts = COALESCE(primer_envio_ts, ?),
                    estado_envio = CASE
                        WHEN estado_envio = 'PENDIENTE' THEN 'ENVIADO'
                        ELSE estado_envio
                    END
                WHERE evento_id = ?
                """,
                (ts, evento_id),
            )

    def confirmar_ack(
        self,
        evento_id: str,
        ack_ts: Optional[float] = None,
        duplicado: bool = False,
    ) -> Optional[float]:
        """Calcula latencia emisor->ACK y elimina el evento de cola_pendientes."""
        ts = ack_ts if ack_ts is not None else time.time()
        estado = "CONFIRMADO_DUPLICADO" if duplicado else "CONFIRMADO"
        with self._lock, self._conectar() as conn:
            row_pend = conn.execute(
                "SELECT ultimo_envio_ts, primer_envio_ts FROM cola_pendientes WHERE evento_id = ?",
                (evento_id,),
            ).fetchone()
            row_reg = conn.execute(
                "SELECT primer_envio_ts FROM registro_generados WHERE evento_id = ?",
                (evento_id,),
            ).fetchone()

            ref_ts = None
            if row_pend is not None:
                ref_ts = row_pend["ultimo_envio_ts"] or row_pend["primer_envio_ts"]
            if ref_ts is None and row_reg is not None:
                ref_ts = row_reg["primer_envio_ts"]

            latencia_ms = round(max(0.0, (ts - float(ref_ts)) * 1000.0), 3) if ref_ts is not None else None

            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute("DELETE FROM cola_pendientes WHERE evento_id = ?", (evento_id,))
                conn.execute(
                    """
                    UPDATE registro_generados
                    SET ack_ts = COALESCE(ack_ts, ?),
                        latencia_ack_ms = COALESCE(latencia_ack_ms, ?),
                        estado_envio = ?
                    WHERE evento_id = ?
                    """,
                    (ts, latencia_ms, estado, evento_id),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

            return latencia_ms

    def contar_pendientes(self) -> int:
        """Devuelve el número de eventos actualmente en espera de confirmación ACK."""
        with self._lock, self._conectar() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM cola_pendientes").fetchone()
            return int(row["c"]) if row else 0

    def listar_generados(self) -> list[dict[str, Any]]:
        """Devuelve todos los eventos generados localmente por este nodo Edge."""
        with self._lock, self._conectar() as conn:
            rows = conn.execute("SELECT * FROM registro_generados ORDER BY seq ASC").fetchall()
            return [dict(r) for r in rows]
