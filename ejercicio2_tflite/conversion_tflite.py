"""
Conversión e inspección de modelos TensorFlow Lite (Float32 e INT8) con LiteRT.

Genera dos modelos independientes a partir de `modelos/model.keras`:
- MODELO A: `modelos/modelo_float32.tflite` (precisión de 32 bits).
- MODELO B: `modelos/modelo_int8.tflite` (cuantización entera completa de 8 bits,
  calibrada exclusivamente con imágenes de entrenamiento de las sesiones 1 y 2).

Inspecciona ambos archivos con el intérprete oficial de LiteRT (`ai_edge_litert`)
y verifica que puedan abrirse, cuantizar/descuantizar tensores e inferir correctamente.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

from preprocesamiento import (
    CLASES,
    IMG_SIZE,
    MODELOS_DIR,
    RESULTADOS_DIR,
    SESIONES_ENTRENAMIENTO,
    asegurar_directorios,
    cargar_sesion,
)


def _cargar_datos_representativos(max_muestras: int = 120) -> np.ndarray:
    """Carga imágenes de entrenamiento (sesiones 1 y 2 únicamente) para calibración INT8."""
    lotes = []
    for sesion in SESIONES_ENTRENAMIENTO:
        xs, _, _, _ = cargar_sesion(sesion, tamano=IMG_SIZE)
        lotes.append(xs)
    X_rep = np.concatenate(lotes, axis=0).astype(np.float32)
    return X_rep[:max_muestras]


def _normalizar_probabilidades(vec: np.ndarray) -> np.ndarray:
    """Asegura que el vector de salida represente probabilidades válidas que sumen 1."""
    vec = np.asarray(vec, dtype=np.float32)
    if np.all(vec >= 0.0) and abs(float(vec.sum()) - 1.0) <= 0.05:
        s = float(vec.sum())
        return vec / s if s > 0 else np.full_like(vec, 1.0 / len(vec))
    exp_v = np.exp(vec - np.max(vec))
    return exp_v / np.sum(exp_v)


def inspeccionar_modelo_tflite(ruta_tflite: str | Path) -> dict[str, Any]:
    """
    Abre un archivo `.tflite` con LiteRT e inspecciona sus tensores de entrada y salida.

    Registra:
    - Tamaño en bytes y KiB.
    - Tipo de dato de entrada y salida.
    - Forma (shape) de entrada y salida.
    - Escala (scale) y punto cero (zero_point) de cuantización.
    """
    ruta = Path(ruta_tflite)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo TFLite: {ruta}")

    interprete = Interpreter(model_content=ruta.read_bytes())
    interprete.allocate_tensors()

    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]

    q_in = entrada.get("quantization_parameters", {})
    q_out = salida.get("quantization_parameters", {})

    scales_in = [float(s) for s in q_in.get("scales", [])]
    zp_in = [int(z) for z in q_in.get("zero_points", [])]
    scales_out = [float(s) for s in q_out.get("scales", [])]
    zp_out = [int(z) for z in q_out.get("zero_points", [])]

    tamano_bytes = ruta.stat().st_size
    return {
        "archivo": ruta.name,
        "ruta": str(ruta),
        "tamano_bytes": int(tamano_bytes),
        "tamano_kib": round(tamano_bytes / 1024.0, 2),
        "entrada": {
            "nombre": str(entrada["name"]),
            "forma": [int(d) for d in entrada["shape"]],
            "dtype": str(np.dtype(entrada["dtype"]).name),
            "escala": scales_in[0] if scales_in else float(entrada["quantization"][0]),
            "punto_cero": zp_in[0] if zp_in else int(entrada["quantization"][1]),
        },
        "salida": {
            "nombre": str(salida["name"]),
            "forma": [int(d) for d in salida["shape"]],
            "dtype": str(np.dtype(salida["dtype"]).name),
            "escala": scales_out[0] if scales_out else float(salida["quantization"][0]),
            "punto_cero": zp_out[0] if zp_out else int(salida["quantization"][1]),
        },
    }


def inferir_con_interprete(
    interprete: Interpreter, tensor_float32: np.ndarray
) -> np.ndarray:
    """
    Ejecuta inferencia en un intérprete TFLite/LiteRT manejando tanto Float32 como INT8.

    Si la entrada es entera (int8/uint8), aplica cuantización afín:
        q = round(x / scale) + zero_point
    Si la salida es entera, descuantiza:
        y = (q_out - zero_point_out) * scale_out
    """
    entrada_det = interprete.get_input_details()[0]
    salida_det = interprete.get_output_details()[0]

    x = tensor_float32
    if x.ndim == 3:
        x = np.expand_dims(x, axis=0)

    dtype_in = np.dtype(entrada_det["dtype"])
    if np.issubdtype(dtype_in, np.integer):
        scale_in, zp_in = entrada_det["quantization"]
        if scale_in == 0:
            raise ValueError("Escala de cuantización de entrada inválida (0).")
        q_val = np.round(x / scale_in) + zp_in
        info_t = np.iinfo(dtype_in)
        x_preparado = np.clip(q_val, info_t.min, info_t.max).astype(dtype_in)
    else:
        x_preparado = x.astype(dtype_in)

    interprete.set_tensor(entrada_det["index"], x_preparado)
    interprete.invoke()
    salida_raw = interprete.get_tensor(salida_det["index"])[0]

    dtype_out = np.dtype(salida_det["dtype"])
    if np.issubdtype(dtype_out, np.integer):
        scale_out, zp_out = salida_det["quantization"]
        probs = (salida_raw.astype(np.float32) - zp_out) * scale_out
    else:
        probs = salida_raw.astype(np.float32)

    return _normalizar_probabilidades(probs)


def convertir_a_float32(ruta_keras: Path | None = None) -> dict[str, Any]:
    """Convierte el modelo Keras a TensorFlow Lite Float32."""
    asegurar_directorios()
    if ruta_keras is None:
        ruta_keras = MODELOS_DIR / "model.keras"
    if not ruta_keras.exists():
        raise FileNotFoundError(
            f"No existe el modelo Keras en {ruta_keras}. Entrene el modelo primero."
        )

    modelo = tf.keras.models.load_model(ruta_keras)
    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    tflite_bytes = convertidor.convert()

    ruta_salida = MODELOS_DIR / "modelo_float32.tflite"
    ruta_tmp = MODELOS_DIR / "modelo_float32.tflite.tmp"
    ruta_tmp.write_bytes(tflite_bytes)
    os.replace(ruta_tmp, ruta_salida)

    inspeccion = inspeccionar_modelo_tflite(ruta_salida)
    inspeccion["verificacion_inferencia"] = verificar_inferencia_tflite(ruta_salida)
    _actualizar_registro_inspeccion("float32", inspeccion)
    return inspeccion


def convertir_a_int8(
    ruta_keras: Path | None = None,
    max_muestras_calibracion: int = 120,
) -> dict[str, Any]:
    """
    Convierte el modelo Keras a TensorFlow Lite INT8 completo.

    Utiliza un conjunto representativo tomado únicamente de las sesiones 1 y 2
    para calibrar los rangos dinámicos de activación y pesos a 8 bits.
    """
    asegurar_directorios()
    if ruta_keras is None:
        ruta_keras = MODELOS_DIR / "model.keras"
    if not ruta_keras.exists():
        raise FileNotFoundError(
            f"No existe el modelo Keras en {ruta_keras}. Entrene el modelo primero."
        )

    modelo = tf.keras.models.load_model(ruta_keras)
    X_rep = _cargar_datos_representativos(max_muestras=max_muestras_calibracion)

    def dataset_representativo():
        for i in range(len(X_rep)):
            yield [np.expand_dims(X_rep[i], axis=0).astype(np.float32)]

    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    convertidor.optimizations = [tf.lite.Optimize.DEFAULT]
    convertidor.representative_dataset = dataset_representativo
    convertidor.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    convertidor.inference_input_type = tf.int8
    convertidor.inference_output_type = tf.int8

    tflite_bytes = convertidor.convert()
    ruta_salida = MODELOS_DIR / "modelo_int8.tflite"
    ruta_tmp = MODELOS_DIR / "modelo_int8.tflite.tmp"
    ruta_tmp.write_bytes(tflite_bytes)
    os.replace(ruta_tmp, ruta_salida)

    inspeccion = inspeccionar_modelo_tflite(ruta_salida)
    inspeccion["muestras_calibracion"] = int(len(X_rep))
    inspeccion["verificacion_inferencia"] = verificar_inferencia_tflite(ruta_salida)
    _actualizar_registro_inspeccion("int8", inspeccion)
    return inspeccion


def verificar_inferencia_tflite(ruta_tflite: Path) -> dict[str, Any]:
    """Comprueba que el modelo TFLite pueda abrirse e inferir sobre una muestra de validación."""
    interprete = Interpreter(model_content=ruta_tflite.read_bytes())
    interprete.allocate_tensors()

    X_val, y_val, _, _ = cargar_sesion("sesion_03", tamano=IMG_SIZE)
    muestra = X_val[0]
    etiqueta_real = CLASES[int(y_val[0])]

    probs = inferir_con_interprete(interprete, muestra)
    idx_pred = int(np.argmax(probs))
    return {
        "estado": "OK",
        "clase_real_muestra": etiqueta_real,
        "clase_predicha_muestra": CLASES[idx_pred],
        "probabilidades": {CLASES[i]: round(float(probs[i]), 4) for i in range(len(CLASES))},
        "suma_probabilidades": round(float(np.sum(probs)), 4),
    }


def _actualizar_registro_inspeccion(clave: str, info: dict[str, Any]) -> None:
    ruta_json = RESULTADOS_DIR / "inspeccion_tflite.json"
    datos: dict[str, Any] = {}
    if ruta_json.exists():
        try:
            datos = json.loads(ruta_json.read_text(encoding="utf-8"))
        except Exception:
            datos = {}
    datos[clave] = info
    ruta_json.write_text(
        json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def convertir_todos_los_modelos() -> dict[str, Any]:
    """Ejecuta ambas conversiones (Float32 e INT8) y retorna su inspección completa."""
    res_f32 = convertir_a_float32()
    res_int8 = convertir_a_int8()
    return {"float32": res_f32, "int8": res_int8}


if __name__ == "__main__":
    resultados = convertir_todos_los_modelos()
    print("=== INSPECCIÓN DE MODELOS TFLITE ===")
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
