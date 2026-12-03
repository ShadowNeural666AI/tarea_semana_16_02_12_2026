# EDGE FOG LAB – Sistema Inteligente de Monitoreo de Laboratorio

Prototipo académico distribuido que integra dos nodos **Edge** (Visión Artificial con OpenCV y Clasificador de Movimiento TinyML), un nodo **Fog** central con almacenamiento y deduplicación en **SQLite**, comunicación bidireccional **MQTT** con cola persistente tolerante a cortes, y un tablero central en **Streamlit**.

> **Nota de modalidad académica:** Todo el sistema se ejecuta como simulación funcional multi-proceso en una sola computadora (sin cámaras USB, placas Arduino ni servidores físicos externos).

---

## Instalación de dependencias

Desde PowerShell en la carpeta `EDGE_FOG_LAB`:

```powershell
python -m pip install -r requirements.txt
```

### Broker MQTT (Eclipse Mosquitto o respaldo automático aMQTT)
- Si tienes **Eclipse Mosquitto** instalado en `C:\Program Files\mosquitto\mosquitto.exe` o en el `PATH`, el sistema lo detectará e iniciará automáticamente.
- Si no tienes permisos de administrador para instalar Mosquitto, el sistema incluye `amqtt` (instalado en `requirements.txt`) y levanta automáticamente un broker **MQTT 3.1.1** compatible con **Paho MQTT** en `127.0.0.1:1883`.

---

## Comandos exactos de ejecución

### 1. Ejecutar el sistema completo (Nodos independientes + Dashboard Streamlit)
```powershell
python main.py --modo completo
```
Se abrirá el tablero en `http://localhost:8501`.

### 2. Ejecutar únicamente los procesos de nodos (Broker, Fog, Edge 01, Edge 02)
```powershell
python main.py --modo nodos
```

### 3. Ejecutar el Dashboard Streamlit por separado
```powershell
python -m streamlit run dashboard/app.py --server.port 8501
```
Desde el mismo tablero puedes presionar **Iniciar sistema** y **Detener sistema**.

### 4. Ejecutar la suite experimental automática (Escenarios 1, 2 y 3)
```powershell
python main.py --modo experimentos
```
Y regenerar evidencias gráficas + informe PDF:
```powershell
python generar_evidencias_e_informe.py
```

### 5. Ejecutar cada nodo manualmente en terminales separadas
```powershell
# Terminal 1: Broker MQTT (si no usas mosquitto.exe)
python -m comunicacion.mqtt_client --broker

# Terminal 2: Nodo Fog Central
python -m fog_node.servidor_fog

# Terminal 3: Nodo Edge 01 (OpenCV)
python -m edge_01_vision.eventos_vision

# Terminal 4: Nodo Edge 02 (TinyML)
python -m edge_02_tinyml.eventos_tinyml

# Terminal 5: Dashboard Streamlit
python -m streamlit run dashboard/app.py
```
