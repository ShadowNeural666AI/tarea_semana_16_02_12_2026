"""Almacenamiento SQLite del nodo Fog, consolidación de estados y consulta de métricas."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from comunicacion.simulador_red import obtener_historial_cortes
from fog_node.deduplicacion import verificar_uuid_existente


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "eventos.db"
COLA_EDGE01_DB = BASE_DIR / "database" / "cola_edge01.db"
COLA_EDGE02_DB = BASE_DIR / "database" / "cola_edge02.db"

_DB_LOCK = threading.Lock()


def _iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()).isoformat(timespec="milliseconds")


@contextmanager
def conectar_db(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Abre conexión SQLite en modo WAL y la cierra determinísticamente al salir del bloque."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
    finally:
        conn.close()


def inicializar_db(db_path: Path = DB_PATH) -> None:
    """Crea las tablas del nodo Fog con restricción UNIQUE sobre el UUID de evento."""
    with _DB_LOCK, conectar_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eventos_recibidos (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT UNIQUE NOT NULL,
                origen TEXT NOT NULL,
                fecha_hora TEXT NOT NULL,
                tipo TEXT NOT NULL,
                puesto TEXT,
                resultado TEXT NOT NULL,
                datos_json TEXT NOT NULL,
                recibido_en TEXT NOT NULL,
                recibido_ts REAL NOT NULL,
                es_simulado INTEGER NOT NULL DEFAULT 1
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS estado_puestos (
                puesto TEXT PRIMARY KEY,
                estado TEXT NOT NULL,
                ultima_actualizacion TEXT NOT NULL,
                evento_id TEXT NOT NULL,
                confianza REAL NOT NULL DEFAULT 0.0,
                origen TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS historial_movimientos (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                evento_id TEXT UNIQUE NOT NULL,
                fecha_hora TEXT NOT NULL,
                resultado TEXT NOT NULL,
                confianza REAL NOT NULL DEFAULT 0.0,
                ax_media REAL NOT NULL DEFAULT 0.0,
                ay_media REAL NOT NULL DEFAULT 0.0,
                az_media REAL NOT NULL DEFAULT 1.0,
                serie_xyz_json TEXT NOT NULL,
                modo_clasificador TEXT NOT NULL,
                recibido_en TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eventos_duplicados (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                evento_id TEXT NOT NULL,
                origen TEXT NOT NULL,
                tipo TEXT NOT NULL,
                resultado TEXT NOT NULL,
                intento_ts REAL NOT NULL,
                detectado_en TEXT NOT NULL,
                motivo TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS estado_nodos (
                nodo TEXT PRIMARY KEY,
                estado TEXT NOT NULL,
                ultimo_heartbeat_ts REAL NOT NULL,
                ultimo_heartbeat_iso TEXT NOT NULL,
                modo TEXT,
                cola_pendiente INTEGER NOT NULL DEFAULT 0,
                detalles_json TEXT
            );
            """
        )

        for puesto in ("P01", "P02", "P03", "P04"):
            conn.execute(
                """
                INSERT OR IGNORE INTO estado_puestos (
                    puesto, estado, ultima_actualizacion, evento_id, confianza, origen
                ) VALUES (?, 'SIN SEÑAL', ?, 'init', 0.0, 'SISTEMA')
                """,
                (puesto, _iso()),
            )


def registrar_evento_fog(evento: dict[str, Any], db_path: Path = DB_PATH) -> tuple[bool, bool, str]:
    """Almacena un evento validado garantizando deduplicación mediante UNIQUE(id).

    Retorna: (almacenado_nuevo, es_duplicado, detalle)
    """
    inicializar_db(db_path)
    ahora = time.time()
    ahora_iso = _iso(ahora)
    evento_id = str(evento["id"]).strip()
    origen = str(evento["origen"]).strip()
    fecha_hora = str(evento["fecha_hora"]).strip()
    tipo = str(evento["tipo"]).strip()
    puesto = evento.get("puesto")
    resultado = str(evento["resultado"]).strip().upper()
    meta = evento.get("metadatos") if isinstance(evento.get("metadatos"), dict) else {}
    es_simulado = 1 if meta.get("simulado", True) else 0
    datos_json = json.dumps(evento, ensure_ascii=False)

    with _DB_LOCK, conectar_db(db_path) as conn:
        if verificar_uuid_existente(conn, evento_id):
            conn.execute(
                """
                INSERT INTO eventos_duplicados (
                    evento_id, origen, tipo, resultado, intento_ts, detectado_en, motivo
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (evento_id, origen, tipo, resultado, ahora, ahora_iso, "UUID ya registrado en Fog"),
            )
            return False, True, "Evento duplicado detectado por UUID"

        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT INTO eventos_recibidos (
                    id, origen, fecha_hora, tipo, puesto, resultado,
                    datos_json, recibido_en, recibido_ts, es_simulado
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evento_id,
                    origen,
                    fecha_hora,
                    tipo,
                    puesto,
                    resultado,
                    datos_json,
                    ahora_iso,
                    ahora,
                    es_simulado,
                ),
            )

            if tipo == "estado_puesto" and puesto in ("P01", "P02", "P03", "P04"):
                confianza = float(meta.get("confianza", 1.0))
                conn.execute(
                    """
                    INSERT INTO estado_puestos (
                        puesto, estado, ultima_actualizacion, evento_id, confianza, origen
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(puesto) DO UPDATE SET
                        estado = excluded.estado,
                        ultima_actualizacion = excluded.ultima_actualizacion,
                        evento_id = excluded.evento_id,
                        confianza = excluded.confianza,
                        origen = excluded.origen
                    """,
                    (puesto, resultado, fecha_hora, evento_id, confianza, origen),
                )
            elif tipo == "movimiento":
                confianza = float(meta.get("confianza", 0.0))
                ax_m = float(meta.get("ax_media", 0.0))
                ay_m = float(meta.get("ay_media", 0.0))
                az_m = float(meta.get("az_media", 1.0))
                serie_xyz = meta.get("serie_xyz", [])
                modo = str(meta.get("modo_clasificador", "SIMULACION_TEMPORAL"))
                conn.execute(
                    """
                    INSERT INTO historial_movimientos (
                        evento_id, fecha_hora, resultado, confianza,
                        ax_media, ay_media, az_media, serie_xyz_json, modo_clasificador, recibido_en
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evento_id,
                        fecha_hora,
                        resultado,
                        confianza,
                        ax_m,
                        ay_m,
                        az_m,
                        json.dumps(serie_xyz),
                        modo,
                        ahora_iso,
                    ),
                )

            conn.execute("COMMIT;")
            return True, False, "Evento almacenado correctamente"
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK;")
            conn.execute(
                """
                INSERT INTO eventos_duplicados (
                    evento_id, origen, tipo, resultado, intento_ts, detectado_en, motivo
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (evento_id, origen, tipo, resultado, ahora, ahora_iso, "Restricción UNIQUE(id) activada"),
            )
            return False, True, "Evento duplicado interceptado por restricción UNIQUE"
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def actualizar_heartbeat_nodo(
    nodo: str,
    estado: str,
    modo: str = "",
    cola_pendiente: int = 0,
    detalles: Optional[dict[str, Any]] = None,
    db_path: Path = DB_PATH,
) -> None:
    """Registra el estado más reciente reportado por cada nodo."""
    inicializar_db(db_path)
    ahora = time.time()
    with _DB_LOCK, conectar_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO estado_nodos (
                nodo, estado, ultimo_heartbeat_ts, ultimo_heartbeat_iso,
                modo, cola_pendiente, detalles_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(nodo) DO UPDATE SET
                estado = excluded.estado,
                ultimo_heartbeat_ts = excluded.ultimo_heartbeat_ts,
                ultimo_heartbeat_iso = excluded.ultimo_heartbeat_iso,
                modo = excluded.modo,
                cola_pendiente = excluded.cola_pendiente,
                detalles_json = excluded.detalles_json
            """,
            (
                nodo,
                estado,
                ahora,
                _iso(ahora),
                modo,
                int(cola_pendiente),
                json.dumps(detalles or {}, ensure_ascii=False),
            ),
        )


def obtener_estado_puestos(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Devuelve el estado más reciente consolidado para P01, P02, P03 y P04."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        rows = conn.execute("SELECT * FROM estado_puestos ORDER BY puesto ASC").fetchall()
        return [dict(r) for r in rows]


def obtener_ultimo_movimiento(db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    """Devuelve el último movimiento clasificado por TinyML y almacenado en Fog."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        row = conn.execute("SELECT * FROM historial_movimientos ORDER BY seq DESC LIMIT 1").fetchone()
        if row is None:
            return None
        item = dict(row)
        item["serie_xyz"] = json.loads(item["serie_xyz_json"])
        return item


def obtener_historial_movimientos(limite: int = 20, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Devuelve los últimos registros de movimientos detectados."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM historial_movimientos ORDER BY seq DESC LIMIT ?",
            (int(limite),),
        ).fetchall()
        salida = []
        for r in rows:
            item = dict(r)
            item["serie_xyz"] = json.loads(item["serie_xyz_json"])
            salida.append(item)
        return salida


def obtener_eventos_recibidos(limite: int = 200, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Devuelve el historial cronológico descendente de eventos únicos almacenados en Fog."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM eventos_recibidos ORDER BY seq DESC LIMIT ?",
            (int(limite),),
        ).fetchall()
        return [dict(r) for r in rows]


def obtener_duplicados(limite: int = 100, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Devuelve los intentos duplicados interceptados por el nodo Fog."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM eventos_duplicados ORDER BY seq DESC LIMIT ?",
            (int(limite),),
        ).fetchall()
        return [dict(r) for r in rows]


def obtener_estado_nodos(db_path: Path = DB_PATH) -> dict[str, dict[str, Any]]:
    """Devuelve un diccionario con el último estado de cada nodo."""
    inicializar_db(db_path)
    ahora = time.time()
    with conectar_db(db_path) as conn:
        rows = conn.execute("SELECT * FROM estado_nodos").fetchall()
        salida = {}
        for r in rows:
            item = dict(r)
            item["activo"] = (item.get("estado") != "DETENIDO") and ((ahora - float(item["ultimo_heartbeat_ts"])) < 12.0)
            salida[item["nodo"]] = item
        return salida


def marcar_nodos_detenidos(db_path: Path = DB_PATH) -> None:
    """Marca inmediatamente los nodos como DETENIDO al parar el sistema."""
    inicializar_db(db_path)
    with _DB_LOCK, conectar_db(db_path) as conn:
        conn.execute("UPDATE estado_nodos SET estado = 'DETENIDO', ultimo_heartbeat_ts = 0.0")


def leer_registros_emisor() -> list[dict[str, Any]]:
    """Lee todos los eventos generados desde las colas persistentes de EDGE-01 y EDGE-02."""
    registros: list[dict[str, Any]] = []
    for db_cola in (COLA_EDGE01_DB, COLA_EDGE02_DB):
        if not db_cola.exists():
            continue
        try:
            with conectar_db(db_cola) as conn:
                rows = conn.execute(
                    """
                    SELECT evento_id, origen, fecha_hora, tipo, puesto, resultado,
                           es_simulado, creado_ts, primer_envio_ts, ack_ts,
                           latencia_ack_ms, estado_envio, en_corte
                    FROM registro_generados
                    ORDER BY creado_ts ASC
                    """
                ).fetchall()
                registros.extend(dict(r) for r in rows)
        except sqlite3.Error:
            continue
    registros.sort(key=lambda x: x.get("creado_ts", 0.0))
    return registros


def contar_colas_pendientes() -> dict[str, int]:
    """Devuelve el tamaño actual de la cola pendiente en EDGE-01 y EDGE-02."""
    conteo = {"EDGE-01": 0, "EDGE-02": 0}
    for nombre, db_cola in (("EDGE-01", COLA_EDGE01_DB), ("EDGE-02", COLA_EDGE02_DB)):
        if not db_cola.exists():
            continue
        try:
            with conectar_db(db_cola) as conn:
                row = conn.execute("SELECT COUNT(*) AS c FROM cola_pendientes").fetchone()
                conteo[nombre] = int(row["c"]) if row else 0
        except sqlite3.Error:
            pass
    return conteo


def obtener_resumen_metricas(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Calcula todas las métricas experimentales reales de generación, recepción, latencia y recuperación."""
    inicializar_db(db_path)
    with conectar_db(db_path) as conn:
        uuid_unicos = int(conn.execute("SELECT COUNT(DISTINCT id) AS c FROM eventos_recibidos").fetchone()["c"])
        total_recibidos_unicos = int(conn.execute("SELECT COUNT(*) AS c FROM eventos_recibidos").fetchone()["c"])
        total_duplicados = int(conn.execute("SELECT COUNT(*) AS c FROM eventos_duplicados").fetchone()["c"])

    generados = leer_registros_emisor()
    total_generados = len(generados)
    latencias = [float(r["latencia_ack_ms"]) for r in generados if r.get("latencia_ack_ms") is not None]

    # Total recibidos en Fog incluye eventos únicos + intentos duplicados recibidos
    total_mensajes_recibidos_fog = total_recibidos_unicos + total_duplicados
    pct_recepcion = (100.0 * uuid_unicos / total_generados) if total_generados > 0 else 0.0
    pct_recepcion = min(100.0, round(pct_recepcion, 2))

    cortes = obtener_historial_cortes()
    recuperaciones = [float(c["tiempo_recuperacion_s"]) for c in cortes if c.get("tiempo_recuperacion_s") is not None]

    colas = contar_colas_pendientes()
    return {
        "total_generados": total_generados,
        "total_recibidos": total_recibidos_unicos,
        "total_mensajes_recibidos_fog": total_mensajes_recibidos_fog,
        "uuid_unicos": uuid_unicos,
        "total_duplicados": total_duplicados,
        "porcentaje_recepcion": pct_recepcion,
        "latencia_promedio_ms": round(sum(latencias) / len(latencias), 3) if latencias else 0.0,
        "latencia_min_ms": round(min(latencias), 3) if latencias else 0.0,
        "latencia_max_ms": round(max(latencias), 3) if latencias else 0.0,
        "muestras_latencia": len(latencias),
        "tiempo_recuperacion_s": round(recuperaciones[0], 3) if recuperaciones else 0.0,
        "tiempo_recuperacion_promedio_s": round(sum(recuperaciones) / len(recuperaciones), 3) if recuperaciones else 0.0,
        "total_cortes": len(cortes),
        "pendientes_edge01": colas["EDGE-01"],
        "pendientes_edge02": colas["EDGE-02"],
        "pendientes_total": colas["EDGE-01"] + colas["EDGE-02"],
    }


def limpiar_base_datos_pruebas() -> None:
    """Reinicia las tablas de eventos y colas antes de una corrida experimental limpia."""
    for ruta in (
        DB_PATH,
        COLA_EDGE01_DB,
        COLA_EDGE02_DB,
        BASE_DIR / "database" / "red_estado.db",
    ):
        for sufijo in ("", "-wal", "-shm"):
            p = Path(f"{ruta}{sufijo}")
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
    inicializar_db(DB_PATH)
