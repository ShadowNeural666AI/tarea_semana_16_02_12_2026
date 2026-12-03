/*
  TINYML MOTION LAB - Firmware para Arduino Nano 33 BLE Sense Rev2
  Sensor de movimiento: Bosch BMI270 (libreria Arduino_BMI270_BMM150)
  Motor de inferencia: TensorFlow Lite Micro (Chirale_TensorFlowLite)

  Configuracion:
  - Frecuencia de muestreo: 50 Hz (intervalo de 20 ms)
  - Ventana de captura: 2 segundos = 100 lecturas (X, Y, Z)
  - Clases:
      0: REPOSO HORIZONTAL
      1: INCLINACION SOSTENIDA
      2: OSCILACION

  Nota academica:
  Este sketch esta compilado para arduino:mbed_nano:nano33ble. Si no hay placa
  fisica conectada durante la practica, solo se verifica la compilacion cruzada.
*/

#include <Arduino_BMI270_BMM150.h>
#include <Chirale_TensorFlowLite.h>

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "modelo.h"

namespace {
const char* kNombresClases[kNumClasses] = {
    "REPOSO HORIZONTAL",
    "INCLINACION SOSTENIDA",
    "OSCILACION",
};

constexpr int kTensorArenaSize = 20 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

constexpr unsigned long kIntervaloMuestreoMs = 1000UL / kSampleRateHz;  // 20 ms (50 Hz)
int8_t buffer_ventana[kWindowSamples * kNumChannels];
int indice_muestra = 0;
unsigned long ultima_lectura_ms = 0;
unsigned long numero_ventana = 0;
}  // namespace

static inline int8_t cuantizarAInt8(float valor_g) {
  float acotado = valor_g;
  if (acotado < -2.0f) acotado = -2.0f;
  if (acotado > 2.0f) acotado = 2.0f;
  long q = lroundf(acotado / kInputScale) + kInputZeroPoint;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return static_cast<int8_t>(q);
}

void setup() {
  Serial.begin(115200);
  unsigned long inicio = millis();
  while (!Serial && (millis() - inicio < 3000)) {
    ;  // Espera opcional del monitor serial
  }

  Serial.println(F("=== TINYML MOTION LAB | Arduino Nano 33 BLE Sense Rev2 ==="));

  if (!IMU.begin()) {
    Serial.println(F("ERROR: No se pudo inicializar el sensor Bosch BMI270."));
    while (true) {
      delay(500);
    }
  }

  model = tflite::GetModel(g_modelo_tinyml);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println(F("ERROR: Version de esquema TFLite incompatible."));
    while (true) {
      delay(500);
    }
  }

  static tflite::MicroMutableOpResolver<7> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  resolver.AddDequantize();
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println(F("ERROR: AllocateTensors() fallo. Aumente kTensorArenaSize."));
    while (true) {
      delay(500);
    }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  Serial.print(F("Modelo cargado (bytes): "));
  Serial.println(g_modelo_tinyml_len);
  Serial.println(F("Capturando ventanas de 100 muestras a 50 Hz (2 s)..."));
  ultima_lectura_ms = millis();
}

void loop() {
  unsigned long ahora_ms = millis();
  if ((ahora_ms - ultima_lectura_ms) < kIntervaloMuestreoMs) {
    return;
  }

  float ax = 0.0f, ay = 0.0f, az = 0.0f;
  if (!IMU.accelerationAvailable()) {
    return;
  }
  IMU.readAcceleration(ax, ay, az);
  ultima_lectura_ms = ahora_ms;

  const int base = indice_muestra * kNumChannels;
  buffer_ventana[base + 0] = cuantizarAInt8(ax);
  buffer_ventana[base + 1] = cuantizarAInt8(ay);
  buffer_ventana[base + 2] = cuantizarAInt8(az);
  indice_muestra++;

  if (indice_muestra < kWindowSamples) {
    return;
  }
  indice_muestra = 0;
  numero_ventana++;

  for (int i = 0; i < kWindowSamples * kNumChannels; ++i) {
    input_tensor->data.int8[i] = buffer_ventana[i];
  }

  unsigned long t0_us = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long tiempo_us = micros() - t0_us;

  if (status != kTfLiteOk) {
    Serial.println(F("ERROR: Fallo al ejecutar Invoke()."));
    return;
  }

  int mejor_clase = 0;
  float mejor_prob = -1.0f;
  float probs[kNumClasses];
  for (int c = 0; c < kNumClasses; ++c) {
    int8_t q_val = output_tensor->data.int8[c];
    probs[c] = (static_cast<float>(q_val) - static_cast<float>(kOutputZeroPoint)) * kOutputScale;
    if (probs[c] > mejor_prob) {
      mejor_prob = probs[c];
      mejor_clase = c;
    }
  }

  Serial.print(F("[Ventana #"));
  Serial.print(numero_ventana);
  Serial.print(F("] Movimiento: "));
  Serial.print(kNombresClases[mejor_clase]);
  Serial.print(F(" | Probabilidades -> Reposo: "));
  Serial.print(probs[0] * 100.0f, 1);
  Serial.print(F("%, Inclinacion: "));
  Serial.print(probs[1] * 100.0f, 1);
  Serial.print(F("%, Oscilacion: "));
  Serial.print(probs[2] * 100.0f, 1);
  Serial.print(F("% | Inferencia (us): "));
  Serial.println(tiempo_us);
}
