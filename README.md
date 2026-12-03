# Semana 16 · Visión por Computadora, LiteRT, TinyML y Sistemas Edge–Fog

Repositorio unificado y estructurado con los cuatro proyectos experimentales, sus artefactos, evidencias, informes y skills locales configuradas para Antigravity.

## Estructura general

```text
02_12_2026/
├── .streamlit/config.toml        # Tema oscuro unificado (negro, azul y violeta)
├── .venv/                        # Entorno virtual Python unificado para los 4 ejercicios
├── .agents/skills/               # 14 skills extraídas (modern-web-guidance y agentic-awesome-skills)
├── dashboard_unificado.py        # Hub central con 4 navegadores e interruptores ON/OFF
├── hub_gestor.py                 # Gestor de encendido/apagado de procesos (ahorro de CPU)
├── README.md                     # Documentación principal y guía de ejecución
├── requirements.txt              # Dependencias unificadas del espacio de trabajo
├── ejercicio1_opencv/            # INSPECTOR LAB: OpenCV (Tkinter + experimento por consola)
├── ejercicio2_tflite/            # VISION TFLITE LAB: TensorFlow + LiteRT float32/INT8 (Streamlit)
├── ejercicio3_tinyml_arduino/    # TINYML MOTION LAB: Simulación 50 Hz, INT8, Tkinter y Arduino Rev2
└── ejercicio4_edge_fog/          # EDGE FOG LAB: Nodos Edge + Broker MQTT + Fog SQLite + Streamlit
```

## Centro Unificado de Control (Recomendado)

Todos los ejercicios inician **apagados** para no sobrecargar la CPU y cuentan con un interruptor individual (`Encender` / `Apagar`) y un navegador dedicado por ejercicio:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard_unificado.py --server.port 8501
```

## Ejecución individual usando el entorno unificado (`.venv`)

Desde `c:\Users\Lab301pc04\Downloads\02_12_2026` en PowerShell:

### Ejercicio 1 · OpenCV (`INSPECTOR LAB`)
```powershell
cd ejercicio1_opencv
..\.venv\Scripts\python.exe main.py                  # Interfaz Tkinter
..\.venv\Scripts\python.exe main.py --experimento    # Experimento de 12 fotos y evidencias
```

### Ejercicio 2 · TensorFlow y LiteRT (`VISION TFLITE LAB`)
```powershell
cd ejercicio2_tflite
..\.venv\Scripts\python.exe -m streamlit run main.py --server.port 8502
```

### Ejercicio 3 · TinyML Arduino Nano 33 BLE Sense Rev2 (`TINYML MOTION LAB`)
```powershell
cd ejercicio3_tinyml_arduino\TINYML_MOTION_LAB
..\..\.venv\Scripts\python.exe generador_datos.py
..\..\.venv\Scripts\python.exe entrenamiento.py
..\..\.venv\Scripts\python.exe conversion_tflite.py
..\..\.venv\Scripts\python.exe evaluacion.py
..\..\.venv\Scripts\python.exe generar_informe.py
..\..\.venv\Scripts\python.exe main.py               # Interfaz Tkinter TINYML MOTION LAB
```

### Ejercicio 4 · Sistema Edge y Fog (`EDGE FOG LAB`)
```powershell
cd ejercicio4_edge_fog
..\.venv\Scripts\python.exe main.py --modo completo      # Nodos + Dashboard (http://localhost:8501)
..\.venv\Scripts\python.exe main.py --modo experimentos  # Suite de pruebas (estable, corte 30s, reenvío)
```
