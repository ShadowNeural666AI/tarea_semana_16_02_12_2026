# TINYML MOTION LAB — Clasificador de Movimiento para Arduino Nano 33 BLE Sense Rev2

Proyecto del **Ejercicio 3**: simulación física de acelerómetro triaxial a `50 Hz` (`2 s` / `100` lecturas por ventana), entrenamiento compacto en TensorFlow/Keras, cuantización `INT8` a `modelo.tflite` y `modelo.h`, compilación cruzada con `arduino-cli` (`arduino:mbed_nano:nano33ble` + `Arduino_BMI270_BMM150` + `Chirale_TensorFlowLite`), interfaz gráfica oscura `TINYML MOTION LAB` e informe académico en PDF.

> **Modalidad académica:** Todos los datos de aceleración son simulados y sin hardware físico conectado (se verificó la compilación cruzada para la placa objetivo).

## Estructura

```text
ejercicio3_tinyml_arduino/
├── README.md
├── requirements.txt
└── TINYML_MOTION_LAB/
    ├── main.py                  # Interfaz gráfica Tkinter TINYML MOTION LAB
    ├── generador_datos.py       # Simulador 50 Hz (270 ventanas en 3 sesiones)
    ├── entrenamiento.py         # Entrenamiento Keras (Sesión 1 train / Sesión 2 val)
    ├── conversion_tflite.py     # Conversión INT8 y exportación a modelo.h
    ├── evaluacion.py            # Evaluación Sesión 3, matriz de confusión y latencia PC
    ├── generar_informe.py       # Evidencia de compilación y generación de informe_final.pdf
    ├── modelo.tflite            # Modelo cuantizado INT8 (8,768 bytes)
    ├── modelo.h                 # Arreglo C para TFLite Micro
    ├── main.ino                 # Código fuente Arduino Nano 33 BLE Sense Rev2
    ├── sketch_arduino/main/     # Copia lista para compilar con arduino-cli / Arduino IDE
    ├── dataset/                 # senales_acelerometro.csv
    ├── resultados/              # predicciones.csv, matriz_confusion.png, metricas.txt
    ├── evidencias/              # interfaz.png, compilacion.png, predicciones.png
    └── informe/                 # informe_final.pdf
```

## Ejecución (usando `.venv` raíz)

```powershell
cd ejercicio3_tinyml_arduino\TINYML_MOTION_LAB
..\..\.venv\Scripts\python.exe generador_datos.py
..\..\.venv\Scripts\python.exe entrenamiento.py
..\..\.venv\Scripts\python.exe conversion_tflite.py
..\..\.venv\Scripts\python.exe evaluacion.py
..\..\.venv\Scripts\python.exe generar_informe.py
..\..\.venv\Scripts\python.exe main.py
```
