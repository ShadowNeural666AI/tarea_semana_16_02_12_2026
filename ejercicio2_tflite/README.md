# VISION TFLITE LAB — Clasificación y Cuantización con TensorFlow / LiteRT

Proyecto del **Ejercicio 2**: entrenamiento de clasificador visual de tarjetas (`LIBRE`, `OCUPADO`, `MANTENIMIENTO`), conversión a `.tflite` en `float32` e `INT8` calibrado con conjunto representativo, inspección de tensores, comparación de métricas (`KiB`, exactitud, latencia `ms`) e informe PDF.

## Estructura

```text
ejercicio2_tflite/
├── main.py                  # Interfaz web en Streamlit
├── generador_dataset.py     # Generador de recortes por sesiones (sesion_01..04)
├── preprocesamiento.py      # Carga y normalización de entrada
├── entrenamiento.py         # Entrenamiento en TensorFlow/Keras
├── conversion_tflite.py     # Conversión y verificación float32 / INT8 (ai_edge_litert)
├── evaluacion.py            # Métricas, matriz de confusión, gráficas e informe PDF
├── requirements.txt         # Dependencias del módulo
├── dataset/                 # Recortes organizados por sesión y clase
├── modelos/                 # model.keras, modelo_float32.tflite, modelo_int8.tflite
├── resultados/              # CSVs, JSON de inspección, curvas y matriz de confusión
├── evidencias/              # Capturas de dataset, entrenamiento, comparación y clasificación
└── informe/                 # informe_final.pdf
```

## Ejecución (usando `.venv` raíz)

```powershell
cd ejercicio2_tflite
..\.venv\Scripts\python.exe -m streamlit run main.py --server.port 8502
```
