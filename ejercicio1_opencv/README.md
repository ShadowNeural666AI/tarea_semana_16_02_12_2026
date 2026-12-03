# INSPECTOR LAB — Inspección Visual Automatizada de Puestos con OpenCV

Aplicación académica reproducible en Python (**OpenCV 5.0.0**, **NumPy 2.5.4**, **Pandas 3.1.1**, **Tkinter**, **Pillow**) para detectar automáticamente el estado de cuatro puestos de laboratorio (`P01`, `P02`, `P03`, `P04`) mediante tarjetas de color:

- **Verde:** `LIBRE`
- **Rojo:** `OCUPADO`
- **Amarillo:** `MANTENIMIENTO`
- **Sin tarjeta:** `SIN SEÑAL`

## Estructura del Proyecto

```text
SEMANA_16/
├── main.py                  # Punto de entrada (GUI Tkinter o --experimento)
├── requirements.txt         # Dependencias del entorno
├── README.md                # Documentación general
├── dataset/                 # 12 fotografías experimentales + registro_manual.csv (48 casos)
├── evidencias/              # CSVs, tabla comparativa, informe y 3 imágenes rotuladas
├── pruebas_usuario/         # 18 imágenes adicionales + LEEME.txt para pruebas manuales
└── src/
    ├── __init__.py
    ├── config.py            # Constantes, rangos HSV, zonas canónicas y versiones
    ├── dataset_generator.py # Generador reproducible de imágenes de prueba
    ├── detector_base.py     # Estructuras compartidas, estadísticas y anotación visual
    ├── detector_a.py        # Configuración A: HSV + segmentación + Gauss + contornos
    ├── detector_b.py        # Configuración B: Homografía + CLAHE + HSV + morfología + forma
    ├── evaluator.py         # Comparación experimental y exportación de evidencias
    └── gui_app.py           # Interfaz gráfica profesional en Tkinter
```

## Ejecución

```bash
# Abrir interfaz gráfica
python main.py

# Ejecutar experimento completo y exportar evidencias
python main.py --experimento
```
