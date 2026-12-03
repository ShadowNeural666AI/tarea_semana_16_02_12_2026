"""Conversión a TensorFlow Lite con cuantización INT8 y exportación de modelo.h."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf

from entrenamiento import CLASES, CSV_PATH, KERAS_PATH, MUESTRAS_POR_VENTANA, cargar_sesion


BASE_DIR = Path(__file__).resolve().parent
TFLITE_PATH = BASE_DIR / "modelo.tflite"
HEADER_PATH = BASE_DIR / "modelo.h"
MAIN_INO_PATH = BASE_DIR / "main.ino"
SKETCH_MIRROR_DIR = BASE_DIR / "sketch_arduino" / "main"
CONV_INFO_PATH = BASE_DIR / "resultados" / "conversion_info.json"

FS_HZ = 50


def _generar_header_c(tflite_bytes: bytes, in_det: dict, out_det: dict, path: Path) -> None:
    in_scale, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_scale, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])

    lineas_hex = []
    for i in range(0, len(tflite_bytes), 12):
        trozo = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i : i + 12])
        lineas_hex.append(f"  {trozo}")
    cuerpo_hex = ",\n".join(lineas_hex)

    contenido = f"""#ifndef MODELO_H_
#define MODELO_H_

#include <stdint.h>

// Modelo TinyML cuantizado INT8 para Arduino Nano 33 BLE Sense Rev2 (Bosch BMI270)
constexpr int kSampleRateHz = {FS_HZ};
constexpr int kWindowSamples = {MUESTRAS_POR_VENTANA};
constexpr int kNumChannels = 3;
constexpr int kNumClasses = {len(CLASES)};

constexpr float kInputScale = {in_scale:.10f}f;
constexpr int kInputZeroPoint = {in_zp};
constexpr float kOutputScale = {out_scale:.10f}f;
constexpr int kOutputZeroPoint = {out_zp};

alignas(16) const unsigned char g_modelo_tinyml[] = {{
{cuerpo_hex}
}};
const unsigned int g_modelo_tinyml_len = {len(tflite_bytes)};

#endif  // MODELO_H_
"""
    path.write_text(contenido, encoding="utf-8")


def convertir() -> dict:
    """Convierte el modelo Keras a TFLite INT8 calibrado y genera modelo.h."""
    df = pd.read_csv(CSV_PATH)
    x_train, y_train, _ = cargar_sesion(df, 1)
    x_test, y_test, _ = cargar_sesion(df, 3)

    model = tf.keras.models.load_model(KERAS_PATH)

    # Conjunto representativo balanceado de la Sesión 1 (60 ventanas: 20 por clase)
    rng = np.random.default_rng(77)
    rep_indices = []
    for c in range(len(CLASES)):
        idx_cls = np.where(y_train == c)[0]
        elegidos = rng.choice(idx_cls, size=min(20, len(idx_cls)), replace=False)
        rep_indices.extend(elegidos.tolist())

    def representative_dataset():
        for idx in rep_indices:
            yield [np.expand_dims(x_train[idx], axis=0).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()
    TFLITE_PATH.write_bytes(tflite_bytes)

    # Verificación funcional del modelo cuantizado sobre muestra de control
    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_scale, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_scale, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])

    aciertos = 0
    for i in range(len(x_test)):
        q_in = np.clip(np.round(x_test[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
        interpreter.set_tensor(in_det["index"], q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_det["index"])[0]
        probs = (q_out.astype(np.float32) - out_zp) * out_scale
        if int(np.argmax(probs)) == int(y_test[i]):
            aciertos += 1

    _generar_header_c(tflite_bytes, in_det, out_det, HEADER_PATH)

    # Sincronizar copia compilable en sketch_arduino/main/ si existe main.ino
    SKETCH_MIRROR_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HEADER_PATH, SKETCH_MIRROR_DIR / "modelo.h")
    if MAIN_INO_PATH.exists():
        shutil.copy2(MAIN_INO_PATH, SKETCH_MIRROR_DIR / "main.ino")

    info = {
        "tamano_tflite_bytes": len(tflite_bytes),
        "tamano_tflite_kib": round(len(tflite_bytes) / 1024.0, 2),
        "muestras_calibracion": len(rep_indices),
        "verificacion_int8_aciertos": aciertos,
        "verificacion_int8_total": int(len(x_test)),
        "verificacion_int8_pct": round(100.0 * aciertos / len(x_test), 2),
        "input_dtype": str(np.dtype(in_det["dtype"]).name),
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_scale": in_scale,
        "input_zero_point": in_zp,
        "output_dtype": str(np.dtype(out_det["dtype"]).name),
        "output_shape": [int(v) for v in out_det["shape"]],
        "output_scale": out_scale,
        "output_zero_point": out_zp,
    }
    CONV_INFO_PATH.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Modelo TFLite INT8 generado: {info['tamano_tflite_bytes']} B ({info['tamano_tflite_kib']} KiB) -> {TFLITE_PATH}")
    print(f"[OK] Encabezado C generado -> {HEADER_PATH}")
    print(f"[OK] Verificación INT8 (Sesión 3): {aciertos}/{len(x_test)} ({info['verificacion_int8_pct']}%)")
    return info


if __name__ == "__main__":
    convertir()
