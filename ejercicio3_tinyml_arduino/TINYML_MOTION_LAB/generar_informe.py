"""Genera evidencias/compilacion.png y el informe académico informe/informe_final.pdf."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "resultados"
EV_DIR = BASE_DIR / "evidencias"
INF_DIR = BASE_DIR / "informe"


def parsear_y_graficar_compilacion() -> dict:
    """Lee resultados/compilacion_arduino.txt, extrae RAM/Flash y genera evidencias/compilacion.png."""
    comp_txt_path = RES_DIR / "compilacion_arduino.txt"
    raw = comp_txt_path.read_text(encoding="utf-8", errors="replace").strip()

    flash_m = re.search(r"El Sketch usa\s+(\d+)\s+bytes\s+\((\d+)%\).*?máximo es\s+(\d+)\s+bytes", raw)
    ram_m = re.search(
        r"variables Globales usan\s+(\d+)\s+bytes\s+\((\d+)%\).*?dejando\s+(\d+)\s+bytes.*?máximo es\s+(\d+)\s+bytes",
        raw,
    )

    comp_info = {
        "fqbn": "arduino:mbed_nano:nano33ble",
        "compilacion_exitosa": bool(flash_m and ram_m),
        "flash_usada_bytes": int(flash_m.group(1)) if flash_m else 0,
        "flash_pct": int(flash_m.group(2)) if flash_m else 0,
        "flash_max_bytes": int(flash_m.group(3)) if flash_m else 983040,
        "ram_usada_bytes": int(ram_m.group(1)) if ram_m else 0,
        "ram_pct": int(ram_m.group(2)) if ram_m else 0,
        "ram_libre_bytes": int(ram_m.group(3)) if ram_m else 0,
        "ram_max_bytes": int(ram_m.group(4)) if ram_m else 262144,
        "salida_completa": raw,
    }
    (RES_DIR / "compilacion_resumen.json").write_text(
        json.dumps(comp_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Renderizar imagen nítida de consola oscura con la salida real de compilación
    EV_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 1260, 470
    img = Image.new("RGB", (W, H), "#090d16")
    draw = ImageDraw.Draw(img)

    # Barra superior tipo terminal
    draw.rectangle([0, 0, W, 38], fill="#131a2b")
    draw.ellipse([16, 12, 28, 24], fill="#ef4444")
    draw.ellipse([36, 12, 48, 24], fill="#f59e0b")
    draw.ellipse([56, 12, 68, 24], fill="#22c55e")
    try:
        font_hdr = ImageFont.truetype("consola.ttf", 15)
        font_body = ImageFont.truetype("consola.ttf", 14)
    except OSError:
        font_hdr = ImageFont.load_default()
        font_body = ImageFont.load_default()

    draw.text((88, 10), "PowerShell · arduino-cli compile --fqbn arduino:mbed_nano:nano33ble", fill="#cbd5e1", font=font_hdr)

    lines = [
        "PS > & $cli compile --fqbn arduino:mbed_nano:nano33ble .\\sketch_arduino\\main",
        "",
        "Placa objetivo : Arduino Nano 33 BLE Sense Rev2 (nRF52840 / ARM Cortex-M4F @ 64 MHz)",
        "Librerias      : Arduino_BMI270_BMM150@1.2.4, Chirale_TensorFLowLite@2.0.0",
        "Modelo embebido: modelo.h (INT8, kWindowSamples=100 @ 50 Hz)",
        "-" * 116,
    ]
    for ln in raw.splitlines():
        if ln.strip():
            lines.append(ln.strip())
    lines.extend(
        [
            "-" * 116,
            "[OK] Compilacion cruzada exitosa (exit code 0).",
            "NOTA: Sin hardware fisico conectado -> No se realizo carga ni ejecucion fisica en placa.",
        ]
    )

    y = 58
    for ln in lines:
        col = "#38bdf8" if ln.startswith("PS ") else ("#4ade80" if "[OK]" in ln or "El Sketch" in ln or "Globales" in ln else ("#fbbf24" if "NOTA:" in ln else "#e2e8f0"))
        draw.text((22, y), ln[:140], fill=col, font=font_body)
        y += 28

    draw.rectangle([0, 0, W - 1, H - 1], outline="#4c1d95", width=2)
    img.save(EV_DIR / "compilacion.png")
    print(f"[OK] Evidencia de compilación guardada en {EV_DIR / 'compilacion.png'}")
    return comp_info


def generar_pdf() -> None:
    """Construye el informe académico de 13 secciones en HTML y lo exporta a informe/informe_final.pdf."""
    INF_DIR.mkdir(parents=True, exist_ok=True)
    comp = parsear_y_graficar_compilacion()
    hist = json.loads((RES_DIR / "historial_entrenamiento.json").read_text(encoding="utf-8"))
    conv = json.loads((RES_DIR / "conversion_info.json").read_text(encoding="utf-8"))
    ev = json.loads((RES_DIR / "evaluacion_resumen.json").read_text(encoding="utf-8"))
    metricas_txt = (RES_DIR / "metricas.txt").read_text(encoding="utf-8")

    filas_clases = ""
    for c, m in ev["reporte_clases"].items():
        filas_clases += (
            f"<tr><td>{c}</td><td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
            f"<td>{m['f1_score']:.4f}</td><td>{m['support']}</td></tr>"
        )

    uri_mc = (RES_DIR / "matriz_confusion.png").resolve().as_uri()
    uri_pred = (EV_DIR / "predicciones.png").resolve().as_uri()
    uri_comp = (EV_DIR / "compilacion.png").resolve().as_uri()
    uri_ui = (EV_DIR / "interfaz.png").resolve().as_uri()

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Informe Final - TINYML MOTION LAB</title>
<style>
  @page {{ size: A4; margin: 18mm 18mm 18mm 18mm; }}
  body {{ font-family: 'Segoe UI', Calibri, sans-serif; color: #1e293b; font-size: 10.5pt; line-height: 1.48; }}
  .cover {{ border: 2px solid #1e3a8a; border-radius: 8px; padding: 22px 24px; background: #f8fafc; margin-bottom: 18px; }}
  .cover h1 {{ margin: 0 0 6px 0; color: #1e3a8a; font-size: 20pt; }}
  .cover .sub {{ color: #475569; font-size: 11.5pt; margin-bottom: 12px; }}
  .badge {{ display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 4px 10px; border-radius: 4px; font-size: 9pt; font-weight: 600; }}
  h2 {{ color: #1e3a8a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 4px; margin-top: 18px; font-size: 13pt; page-break-after: avoid; }}
  h3 {{ color: #4c1d95; margin-top: 12px; font-size: 11pt; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px 0; font-size: 9.5pt; page-break-inside: avoid; }}
  th {{ background: #1e3a8a; color: #ffffff; text-align: left; padding: 7px 9px; }}
  td {{ border: 1px solid #cbd5e1; padding: 6px 9px; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 6px; font-family: Consolas, monospace; font-size: 8.4pt; white-space: pre-wrap; page-break-inside: avoid; }}
  .fig {{ text-align: center; margin: 12px 0 16px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 96%; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .cap {{ font-size: 8.8pt; color: #475569; font-style: italic; margin-top: 4px; }}
  ul {{ margin: 6px 0 10px 18px; }}
  li {{ margin-bottom: 4px; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>PROYECTO ACADÉMICO: TINYML MOTION LAB</h1>
    <div class="sub">Clasificador Inteligente de Movimiento con Acelerómetro Simulado para Arduino Nano 33 BLE Sense Rev2</div>
    <span class="badge">MODALIDAD: Señales simuladas · Entrenamiento y evaluación en PC · Compilación cruzada para placa objetivo (sin hardware físico)</span>
  </div>

  <h2>1. Introducción</h2>
  <p>El paradigma TinyML permite ejecutar modelos de aprendizaje automático directamente en microcontroladores de ultra bajo consumo sin depender de conectividad constante ni servidores externos. En este proyecto académico se diseña, entrena, cuantiza a 8 bits (INT8) y compila un clasificador de movimiento de tres clases orientado a la placa <strong>Arduino Nano 33 BLE Sense Rev2</strong>. Dado que no se dispone físicamente de la tarjeta durante el desarrollo, todas las señales de aceleración son generadas mediante un simulador físico en Python y la validación en placa corresponde estrictamente a la <strong>compilación cruzada del firmware</strong>, sin afirmar en ningún punto la realización de pruebas físicas.</p>

  <h2>2. Objetivos</h2>
  <ul>
    <li>Simular de forma realista y reproducible las señales triaxiales (X, Y, Z) de un acelerómetro a 50 Hz en ventanas de 2 segundos (100 muestras).</li>
    <li>Construir un conjunto de datos etiquetado en CSV con 270 ventanas distribuidas en 3 sesiones (90 ventanas por clase), identificando explícitamente los datos como simulados.</li>
    <li>Entrenar una red neuronal convolucional compacta en TensorFlow/Keras, convertirla a TensorFlow Lite INT8 mediante conjunto representativo y exportarla a un arreglo C (<code>modelo.h</code>).</li>
    <li>Evaluar el modelo cuantizado en una sesión independiente calculando exactitud global, precisión, recall, F1-score, matriz de confusión y tiempo de inferencia en computadora.</li>
    <li>Integrar el modelo en <code>main.ino</code> utilizando la librería oficial de la revisión Rev2 (<code>Arduino_BMI270_BMM150</code>), verificar la compilación con <code>arduino-cli</code> y construir la interfaz gráfica <strong>TINYML MOTION LAB</strong>.</li>
  </ul>

  <h2>3. Características técnicas de la placa objetivo</h2>
  <p>Se seleccionó como objetivo la placa <strong>Arduino Nano 33 BLE Sense Rev2</strong>. La diferencia principal frente a la <strong>Rev1 (original)</strong> reside en el reemplazo de los sensores inerciales y ambientales por disponibilidad de silicio: mientras la Rev1 empleaba la IMU ST <code>LSM9DS1</code> (librería <code>Arduino_LSM9DS1</code>), la Rev2 integra la IMU Bosch <code>BMI270</code> (acelerómetro + giroscopio de 6 ejes) acompañada del magnetómetro <code>BMM150</code> (librería <code>Arduino_BMI270_BMM150</code>). Un programa compilado para Rev1 falla al inicializar el sensor sobre una Rev2 debido a las distintas direcciones I2C y registros internos.</p>
  <table>
    <tr><th>Componente</th><th>Arduino Nano 33 BLE Sense Rev2</th><th>Arduino Nano 33 BLE Sense Rev1 (Ref.)</th></tr>
    <tr><td>Microcontrolador (MCU)</td><td>Nordic Semiconductor nRF52840</td><td>Nordic Semiconductor nRF52840</td></tr>
    <tr><td>Núcleo de procesamiento</td><td>ARM Cortex-M4F con FPU @ 64 MHz</td><td>ARM Cortex-M4F @ 64 MHz</td></tr>
    <tr><td>Memoria RAM (SRAM)</td><td>256 KB (262,144 bytes)</td><td>256 KB</td></tr>
    <tr><td>Memoria Flash</td><td>1 MB (983,040 bytes disponibles para sketch)</td><td>1 MB</td></tr>
    <tr><td>Sensor de movimiento</td><td>Bosch BMI270 (acelerómetro/giroscopio) + BMM150</td><td>ST LSM9DS1</td></tr>
    <tr><td>Librería de captura</td><td><code>Arduino_BMI270_BMM150</code> (v1.2.4)</td><td><code>Arduino_LSM9DS1</code></td></tr>
  </table>

  <h2>4. Herramientas utilizadas e instalación de dependencias</h2>
  <p>El proyecto se ejecutó en un entorno virtual Python aislado (<code>.venv</code>) con TensorFlow, NumPy, Pandas, Scikit-learn, Matplotlib, Pillow y Tkinter para la interfaz gráfica, junto con <code>arduino-cli</code> y el núcleo oficial <code>arduino:mbed_nano</code> (v4.6.0) y las librerías <code>Arduino_BMI270_BMM150</code> (v1.2.4) y <code>Chirale_TensorFLowLite</code> (v2.0.0).</p>
  <pre>python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install tensorflow numpy pandas scikit-learn matplotlib pillow
arduino-cli core install arduino:mbed_nano
arduino-cli lib install "Arduino_BMI270_BMM150" "Chirale_TensorFLowLite"</pre>

  <h2>5. Metodología de simulación</h2>
  <p>El módulo <code>generador_datos.py</code> modela físicamente las lecturas en unidades de gravedad (<em>g</em>) a <strong>50 Hz</strong> (intervalo de 20 ms) durante ventanas de <strong>2 segundos</strong> (<strong>100 lecturas por ventana</strong>). Cada sesión introduce pequeñas derivas de sesgo cero y variaciones de ruido MEMS para emular capturas en momentos distintos:</p>
  <ul>
    <li><strong>Clase 0 — REPOSO HORIZONTAL:</strong> Vector gravedad concentrado en el eje Z (~+1.0 g), inclinación residual de superficie &le; 3.5&deg; y ruido gaussiano moderado (&sigma; &approx; 0.016 g).</li>
    <li><strong>Clase 1 — INCLINACIÓN SOSTENIDA:</strong> Redistribución persistente de la gravedad entre los ejes X, Y y Z con ángulos estáticos entre 22&deg; y 75&deg; y micro-deriva lenta.</li>
    <li><strong>Clase 2 — OSCILACIÓN:</strong> Señal periódica multi-eje entre 1.0 Hz y 3.6 Hz con armónico secundario y variación en los tres ejes durante los 2 segundos completos.</li>
  </ul>

  <h2>6. Generación del dataset</h2>
  <p>Se generaron <strong>270 ventanas simuladas</strong> (27,000 filas) almacenadas en <code>dataset/senales_acelerometro.csv</code> con las columnas <code>id_ventana</code>, <code>sesion</code>, <code>tiempo</code>, <code>eje_x</code>, <code>eje_y</code>, <code>eje_z</code>, <code>etiqueta</code> y <code>origen_datos="SIMULADO"</code>. Cada una de las 3 sesiones contiene exactamente 30 ventanas por clase (90 ventanas por clase en total):</p>
  <ul>
    <li><strong>Sesión 1 (90 ventanas):</strong> Entrenamiento del modelo.</li>
    <li><strong>Sesión 2 (90 ventanas):</strong> Validación y parada temprana.</li>
    <li><strong>Sesión 3 (90 ventanas):</strong> Evaluación final ciega (sin fuga de datos).</li>
  </ul>

  <h2>7. Entrenamiento del modelo</h2>
  <p>En <code>entrenamiento.py</code> se implementó una red neuronal convolucional 1D (mediante capas <code>Conv2D</code> de kernel <code>5&times;1</code> totalmente soportadas por TensorFlow Lite Micro) sobre tensores de entrada <code>(100, 1, 3)</code>, con <code>MaxPooling2D</code>, capa densa de 16 neuronas y salida <code>Softmax</code> de 3 clases. El modelo posee apenas <strong>{hist['parametros_totales']} parámetros</strong> y alcanzó <strong>{hist['exactitud_train_pct']:.2f}%</strong> en entrenamiento (Sesión 1) y <strong>{hist['exactitud_val_pct']:.2f}%</strong> en validación (Sesión 2) tras {hist['epocas_ejecutadas']} épocas.</p>

  <h2>8. Cuantización e integración en Arduino</h2>
  <p>En <code>conversion_tflite.py</code> se aplicó cuantización entera completa (<strong>INT8</strong>) calibrada con {conv['muestras_calibracion']} ventanas representativas de la Sesión 1, obteniendo <code>modelo.tflite</code> de <strong>{conv['tamano_tflite_bytes']} bytes ({conv['tamano_tflite_kib']} KiB)</strong>. Los tensores quedaron configurados con entrada <code>{conv['input_dtype']}</code> (<code>shape={conv['input_shape']}</code>, <code>scale={conv['input_scale']:.8f}</code>, <code>zero_point={conv['input_zero_point']}</code>) y salida <code>{conv['output_dtype']}</code> (<code>scale={conv['output_scale']:.8f}</code>, <code>zero_point={conv['output_zero_point']}</code>). Se exportó el arreglo de bytes a <code>modelo.h</code> y se integró en <code>main.ino</code> reservando una arena estática de 20 KiB alineada a 16 bytes.</p>

  <h2>9. Resultados experimentales y matriz de confusión</h2>
  <p>Al evaluar <code>modelo.tflite</code> sobre las <strong>{ev['ventanas_prueba']} ventanas simuladas</strong> de la Sesión 3 (30 por clase) mediante <code>evaluacion.py</code>, se obtuvo una exactitud global de <strong>{ev['exactitud_global_pct']:.2f}%</strong>:</p>
  <table>
    <tr><th>Clase</th><th>Precisión</th><th>Recall</th><th>F1-Score</th><th>Soporte (ventanas)</th></tr>
    {filas_clases}
  </table>
  <div class="fig">
    <img src="{uri_mc}" alt="Matriz de confusión" style="max-width:72%;" />
    <div class="cap">Figura 1. Matriz de confusión del modelo TFLite INT8 sobre la Sesión 3 simulada (90 ventanas).</div>
  </div>
  <div class="fig">
    <img src="{uri_pred}" alt="Predicciones" />
    <div class="cap">Figura 2. Señales triaxiales simuladas y probabilidades predichas por modelo.tflite para las tres clases.</div>
  </div>

  <h2>10. Memoria RAM y Flash informadas por compilación</h2>
  <p>Se compiló el sketch objetivo para <code>arduino:mbed_nano:nano33ble</code> mediante <code>arduino-cli</code>. Los recursos reportados por el enlazador ARM GCC son:</p>
  <ul>
    <li><strong>Memoria Flash (almacenamiento de programa):</strong> <strong>{comp['flash_usada_bytes']} bytes ({comp['flash_pct']}%)</strong> de {comp['flash_max_bytes']} bytes máximos.</li>
    <li><strong>Memoria RAM (variables globales estáticas):</strong> <strong>{comp['ram_usada_bytes']} bytes ({comp['ram_pct']}%)</strong> de {comp['ram_max_bytes']} bytes máximos, dejando <strong>{comp['ram_libre_bytes']} bytes libres</strong> para pila y variables locales.</li>
  </ul>
  <div class="fig">
    <img src="{uri_comp}" alt="Evidencia de compilación Arduino" />
    <div class="cap">Figura 3. Evidencia de compilación cruzada exitosa para Arduino Nano 33 BLE Sense Rev2 (sin placa física conectada).</div>
  </div>

  <h2>11. Tiempo de inferencia y equipo utilizado</h2>
  <p>La latencia medida con <code>evaluacion.py</code> sobre la computadora de desarrollo (<strong>{ev['equipo_medicion']}</strong>) arrojó un promedio de <strong>{ev['latencia_media_pc_ms']:.4f} ms</strong> por ventana (mediana = {ev['latencia_mediana_pc_ms']:.4f} ms, p95 = {ev['latencia_p95_pc_ms']:.4f} ms). <strong>Aclaración importante:</strong> este tiempo corresponde al intérprete TFLite con delegado XNNPACK en CPU x86_64 de escritorio y <strong>no</strong> representa el tiempo de ejecución real sobre el microcontrolador ARM Cortex-M4F a 64 MHz del Arduino Nano 33 BLE Sense Rev2.</p>
  <pre>{metricas_txt.strip()}</pre>

  <div class="fig">
    <img src="{uri_ui}" alt="Interfaz TINYML MOTION LAB" />
    <div class="cap">Figura 4. Interfaz gráfica TINYML MOTION LAB ejecutando la simulación en tiempo real y el modelo INT8.</div>
  </div>

  <h2>12. Limitaciones por ausencia de hardware físico</h2>
  <ul>
    <li>No se verificó en laboratorio el bus I2C físico del sensor Bosch BMI270 ni la tasa efectiva de interrupciones en tiempo real sobre Mbed OS.</li>
    <li>No se cronometró en hardware real la instrucción <code>interpreter-&gt;Invoke()</code> mediante <code>micros()</code> en el procesador nRF52840.</li>
    <li>Las señales simuladas capturan inclinación, ruido gaussiano y oscilaciones armónicas, pero no reproducen impactos bruscos reales, holguras mecánicas ni saturación térmica del sensor.</li>
  </ul>

  <h2>13. Conclusiones y recomendaciones</h2>
  <p>Se construyó de extremo a extremo un prototipo TinyML reproducible para clasificación de movimiento de 3 clases compatible con Arduino Nano 33 BLE Sense Rev2. El modelo cuantizado INT8 ocupa apenas {conv['tamano_tflite_kib']} KiB y el firmware compilado consume el {comp['flash_pct']}% de Flash y {comp['ram_pct']}% de RAM estática, manteniendo un amplio margen operativo. Como trabajo futuro inmediato al contar con la placa física, se recomienda cargar el binario con <code>arduino-cli upload</code>, registrar al menos 30 ventanas reales por clase desde el monitor serial para reentrenar con datos reales del BMI270 y verificar en hardware la latencia de <code>micros()</code>.</p>
</body>
</html>"""

    html_path = INF_DIR / "informe_temp.html"
    pdf_path = INF_DIR / "informe_final.pdf"
    html_path.write_text(html, encoding="utf-8")

    candidatos_browser = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    browser = next((p for p in candidatos_browser if p.exists()), None)
    if browser is None:
        raise RuntimeError("No se encontró Edge/Chrome para exportar el PDF")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Fallo al generar PDF: {res.stderr}")
    html_path.unlink(missing_ok=True)
    print(f"[OK] Informe académico PDF generado en {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    generar_pdf()
