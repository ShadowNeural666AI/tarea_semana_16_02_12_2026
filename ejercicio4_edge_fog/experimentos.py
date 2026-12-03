"""Suite de pruebas experimentales automatizadas (Escenarios 1, 2 y 3) para EDGE FOG LAB.

Ejecuta los procesos independientes reales (Broker MQTT, Nodo Fog, Edge 01 y Edge 02),
mide latencias reales emisor -> ACK, valida la interrupción de 30 segundos y la
deduplicación por UUID, y exporta los resultados CSV y evidencias gráficas.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from comunicacion.gestor_sistema import (
    detener_sistema,
    disparar_generacion_eventos,
    exportar_resultados_csv,
    iniciar_sistema,
    reenviar_ultimo_evento,
)
from comunicacion.simulador_red import (
    interrumpir_red,
    obtener_estado_red,
    obtener_historial_cortes,
)
from fog_node.almacenamiento import (
    contar_colas_pendientes,
    leer_registros_emisor,
    limpiar_base_datos_pruebas,
    obtener_duplicados,
    obtener_eventos_recibidos,
    obtener_resumen_metricas,
)


RES_DIR = BASE_DIR / "resultados"


def _esperar_drenado(timeout_s: float = 20.0) -> bool:
    limite = time.time() + timeout_s
    while time.time() < limite:
        colas = contar_colas_pendientes()
        res = obtener_resumen_metricas()
        if colas["EDGE-01"] == 0 and colas["EDGE-02"] == 0 and res["total_recibidos"] >= res["total_generados"] and res["total_generados"] > 0:
            return True
        time.sleep(0.3)
    return False


def ejecutar_suite_experimental() -> dict:
    """Ejecuta los 3 escenarios experimentales reales y guarda resultados detallados."""
    detener_sistema()
    time.sleep(0.5)
    limpiar_base_datos_pruebas()
    RES_DIR.mkdir(parents=True, exist_ok=True)

    print("[EXP] Iniciando procesos independientes (Broker, Fog, Edge-01, Edge-02)...", flush=True)
    info_inicio = iniciar_sistema(intervalo_vision=2.5, intervalo_tinyml=2.0)
    print(f"[EXP] Broker utilizado: {info_inicio['broker_tipo']}", flush=True)

    # Esperar estabilización inicial de conexiones MQTT
    time.sleep(3.5)

    try:
        # ------------------------------------------------------------------
        # ESCENARIO 1: CONEXIÓN ESTABLE (>= 20 eventos distintos)
        # ------------------------------------------------------------------
        print("\n[EXP] === ESCENARIO 1: CONEXIÓN ESTABLE ===", flush=True)
        for _ in range(4):
            disparar_generacion_eventos()
            time.sleep(1.8)

        limite_e1 = time.time() + 25.0
        while time.time() < limite_e1:
            res_tmp = obtener_resumen_metricas()
            if res_tmp["total_generados"] >= 22 and res_tmp["pendientes_total"] == 0:
                break
            time.sleep(0.5)

        _esperar_drenado(timeout_s=15.0)
        m_e1 = obtener_resumen_metricas()
        escenario_1 = {
            "generados": m_e1["total_generados"],
            "recibidos_unicos": m_e1["total_recibidos"],
            "uuid_unicos": m_e1["uuid_unicos"],
            "duplicados": m_e1["total_duplicados"],
            "porcentaje_recepcion": m_e1["porcentaje_recepcion"],
            "latencia_promedio_ms": m_e1["latencia_promedio_ms"],
            "latencia_min_ms": m_e1["latencia_min_ms"],
            "latencia_max_ms": m_e1["latencia_max_ms"],
        }
        print(f"[EXP] Resultado Escenario 1: {escenario_1}", flush=True)
        assert escenario_1["generados"] >= 20, "Escenario 1 debe generar al menos 20 eventos"
        assert escenario_1["uuid_unicos"] == escenario_1["recibidos_unicos"], "UUIDs deben ser únicos"

        # ------------------------------------------------------------------
        # ESCENARIO 2: INTERRUPCIÓN DE 30 SEGUNDOS (>= 5 eventos durante corte)
        # ------------------------------------------------------------------
        print("\n[EXP] === ESCENARIO 2: INTERRUPCIÓN DE 30 SEGUNDOS ===", flush=True)
        gen_antes_corte = obtener_resumen_metricas()["total_generados"]
        rec_antes_corte = obtener_resumen_metricas()["total_recibidos"]

        red_corte = interrumpir_red(duracion_s=30.0, motivo="Prueba experimental Escenario 2 (corte 30 s)")
        corte_id = red_corte["corte_id"]
        print(f"[EXP] Corte iniciado id={corte_id} durante 30.0 s...", flush=True)

        # Generar eventos durante los 30s de corte y observar retención en cola persistente
        cola_max_durante_corte = 0
        for paso in range(6):
            time.sleep(3.5)
            disparar_generacion_eventos()
            time.sleep(0.5)
            colas_now = contar_colas_pendientes()
            cola_max_durante_corte = max(cola_max_durante_corte, colas_now["EDGE-01"] + colas_now["EDGE-02"])
            rec_durante = obtener_resumen_metricas()["total_recibidos"]
            print(
                f"[EXP] Corte t~{(paso+1)*4.0:.1f}s | pendientes_cola={colas_now['EDGE-01'] + colas_now['EDGE-02']} "
                f"| recibidos_fog={rec_durante}",
                flush=True,
            )

        gen_fin_corte = obtener_resumen_metricas()["total_generados"]
        eventos_en_corte = gen_fin_corte - gen_antes_corte

        # Esperar fin automático de los 30s y drenado completo
        while not obtener_estado_red()["conectado"]:
            time.sleep(0.3)
        print("[EXP] Enlace restablecido tras 30 s. Esperando drenado FIFO de colas...", flush=True)
        _esperar_drenado(timeout_s=25.0)
        time.sleep(1.5)

        m_e2 = obtener_resumen_metricas()
        cortes = obtener_historial_cortes()
        corte_info = next((c for c in cortes if c["corte_id"] == corte_id), {})
        escenario_2 = {
            "corte_id": corte_id,
            "duracion_programada_s": 30.0,
            "eventos_generados_durante_corte": eventos_en_corte,
            "cola_max_retenida": cola_max_durante_corte,
            "recibidos_antes_corte": rec_antes_corte,
            "recibidos_despues_recuperacion": m_e2["total_recibidos"],
            "pendientes_tras_recuperacion": m_e2["pendientes_total"],
            "tiempo_recuperacion_s": corte_info.get("tiempo_recuperacion_s", m_e2["tiempo_recuperacion_s"]),
            "duplicados_tras_recuperacion": m_e2["total_duplicados"],
        }
        print(f"[EXP] Resultado Escenario 2: {escenario_2}", flush=True)
        assert eventos_en_corte >= 5, "Escenario 2 debe generar al menos 5 eventos durante la interrupción"
        assert escenario_2["pendientes_tras_recuperacion"] == 0, "Las colas deben vaciarse tras recuperar el enlace"

        # ------------------------------------------------------------------
        # ESCENARIO 3: REENVÍO DE EVENTO YA REGISTRADO
        # ------------------------------------------------------------------
        print("\n[EXP] === ESCENARIO 3: REENVÍO DE EVENTO (DEDUPLICACIÓN) ===", flush=True)
        unicos_antes = obtener_resumen_metricas()["uuid_unicos"]
        dups_antes = obtener_resumen_metricas()["total_duplicados"]

        ok_reenvio, msg_reenvio = reenviar_ultimo_evento()
        assert ok_reenvio, msg_reenvio
        time.sleep(1.5)

        unicos_despues = obtener_resumen_metricas()["uuid_unicos"]
        dups_despues = obtener_resumen_metricas()["total_duplicados"]
        dups_lista = obtener_duplicados(limite=10)
        evt_reenviado_id = dups_lista[0]["evento_id"] if dups_lista else ""
        from fog_node.almacenamiento import conectar_db
        with conectar_db() as conn:
            entradas_mismo_uuid = int(
                conn.execute("SELECT COUNT(*) AS c FROM eventos_recibidos WHERE id = ?", (evt_reenviado_id,)).fetchone()["c"]
            )
        escenario_3 = {
            "mensaje": msg_reenvio,
            "evento_reenviado_id": evt_reenviado_id,
            "entradas_en_historial_para_uuid": entradas_mismo_uuid,
            "uuid_unicos_antes": unicos_antes,
            "uuid_unicos_despues": unicos_despues,
            "duplicados_antes": dups_antes,
            "duplicados_despues": dups_despues,
            "ultimo_duplicado": dups_lista[0] if dups_lista else None,
        }
        print(f"[EXP] Resultado Escenario 3: {escenario_3}", flush=True)
        assert entradas_mismo_uuid == 1, "El historial debe conservar exactamente una entrada para el UUID reenviado"
        assert dups_despues == dups_antes + 1, "El nodo Fog debe registrar exactamente 1 intento duplicado"

        # Exportar resultados finales
        resumen_extra = (
            "--- DETALLE POR ESCENARIO ---\n"
            f"Escenario 1 (Conexion estable): {json.dumps(escenario_1, ensure_ascii=False)}\n"
            f"Escenario 2 (Interrupcion 30s): {json.dumps(escenario_2, ensure_ascii=False)}\n"
            f"Escenario 3 (Reenvio UUID): {json.dumps(escenario_3, ensure_ascii=False)}\n"
        )
        rutas = exportar_resultados_csv(resumen_extra=resumen_extra)
        payload_resumen = {
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "broker": info_inicio["broker_tipo"],
            "escenario_1": escenario_1,
            "escenario_2": escenario_2,
            "escenario_3": escenario_3,
            "metricas_globales": obtener_resumen_metricas(),
            "archivos_csv": {k: str(v) for k, v in rutas.items()},
        }
        (RES_DIR / "resultados_escenarios.json").write_text(
            json.dumps(payload_resumen, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("\n[EXP] Suite experimental completada y exportada con éxito.", flush=True)
        return payload_resumen
    finally:
        # Dejar el sistema listo o detenido limpiamente; en suite CLI detenemos procesos al finalizar
        detener_sistema()


if __name__ == "__main__":
    ejecutar_suite_experimental()
