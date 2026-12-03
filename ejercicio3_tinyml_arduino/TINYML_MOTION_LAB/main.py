"""Interfaz gráfica TINYML MOTION LAB (Simulación en tiempo real + TFLite INT8).

Diseño oscuro tecnológico (negro, azul y violeta) desarrollado con Tkinter y Matplotlib.
Todos los datos mostrados corresponden a señales simuladas (50 Hz, 2 s / 100 lecturas),
sin conexión física a una placa Arduino Nano 33 BLE Sense Rev2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageGrab
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset" / "senales_acelerometro.csv"
TFLITE_PATH = BASE_DIR / "modelo.tflite"
EVAL_JSON_PATH = BASE_DIR / "resultados" / "evaluacion_resumen.json"
COMP_JSON_PATH = BASE_DIR / "resultados" / "compilacion_resumen.json"

CLASES = [
    "REPOSO HORIZONTAL",
    "INCLINACIÓN SOSTENIDA",
    "OSCILACIÓN",
]

# Paleta oscura tecnológica (negro, azul eléctrico, violeta)
BG_MAIN = "#070910"
BG_CARD = "#0f1424"
BG_PANEL = "#151b30"
BORDER_VIOLET = "#6d28d9"
ACCENT_BLUE = "#38bdf8"
ACCENT_VIOLET = "#a78bfa"
ACCENT_CYAN = "#22d3ee"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"


class TinyMLMotionLabApp:
    def __init__(self, root: tk.Tk, snapshot_path: Path | None = None):
        self.root = root
        self.snapshot_path = snapshot_path
        self.root.title("TINYML MOTION LAB · Simulador IMU 50 Hz & LiteRT INT8")
        self.root.geometry("1240x790")
        self.root.configure(bg=BG_MAIN)
        self.root.resizable(False, False)

        # Carga del modelo TFLite INT8 y señales simuladas de Sesión 3
        self.interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        self.out_det = self.interpreter.get_output_details()[0]
        self.in_scale = float(self.in_det["quantization"][0])
        self.in_zp = int(self.in_det["quantization"][1])
        self.out_scale = float(self.out_det["quantization"][0])
        self.out_zp = int(self.out_det["quantization"][1])

        self.ventanas_por_clase = self._cargar_ventanas_sesion3()
        self.cola_demo = self._armar_secuencia_rotativa()
        self.demo_idx = 0

        self.simulando = False
        self.ventanas_procesadas = 0
        self.sample_cursor = 0
        self.ventana_actual = self.cola_demo[0]
        self.buffer_visual = np.zeros((100, 3), dtype=np.float32)
        self.buffer_visual[:, 2] = 1.0

        self._construir_ui()
        self._cargar_resultados_experimentales()

        if self.snapshot_path is not None:
            self.root.after(250, self._modo_captura_automatica)

    def _cargar_ventanas_sesion3(self) -> dict[str, list[np.ndarray]]:
        df = pd.read_csv(CSV_PATH)
        sub = df[df["sesion"] == 3]
        por_clase: dict[str, list[np.ndarray]] = {c: [] for c in CLASES}
        for _, grp in sub.groupby("id_ventana", sort=True):
            grp = grp.sort_values("tiempo")
            lbl = str(grp["etiqueta"].iloc[0])
            arr = grp[["eje_x", "eje_y", "eje_z"]].to_numpy(dtype=np.float32)
            por_clase[lbl].append(arr)
        return por_clase

    def _armar_secuencia_rotativa(self) -> list[np.ndarray]:
        seq = []
        for i in range(10):
            for c in CLASES:
                seq.append(self.ventanas_por_clase[c][i % len(self.ventanas_por_clase[c])])
        return seq

    def _construir_ui(self) -> None:
        # Encabezado superior
        hdr = tk.Frame(self.root, bg="#0b1020", highlightbackground=BORDER_VIOLET, highlightthickness=1)
        hdr.pack(fill="x", padx=16, pady=(12, 8))

        title_box = tk.Frame(hdr, bg="#0b1020")
        title_box.pack(side="left", padx=16, pady=10)
        tk.Label(
            title_box,
            text="TINYML MOTION LAB",
            font=("Segoe UI", 19, "bold"),
            fg=ACCENT_BLUE,
            bg="#0b1020",
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Clasificador Inteligente de Movimiento · Arduino Nano 33 BLE Sense Rev2 (Simulación 50 Hz · Ventana 2 s / 100 muestras)",
            font=("Segoe UI", 10),
            fg=TEXT_MUTED,
            bg="#0b1020",
        ).pack(anchor="w")

        ctrl_box = tk.Frame(hdr, bg="#0b1020")
        ctrl_box.pack(side="right", padx=16, pady=10)

        self.modo_var = tk.StringVar(value="Rotación automática (3 clases)")
        estilo = ttk.Style()
        estilo.theme_use("clam")
        estilo.configure(
            "Dark.TCombobox",
            fieldbackground=BG_PANEL,
            background=BG_PANEL,
            foreground=TEXT_PRIMARY,
            arrowcolor=ACCENT_BLUE,
        )
        estilo.configure(
            "Blue.Horizontal.TProgressbar",
            troughcolor="#1e293b",
            background="#3b82f6",
            bordercolor="#1e293b",
            lightcolor="#38bdf8",
            darkcolor="#2563eb",
        )
        estilo.configure(
            "Violet.Horizontal.TProgressbar",
            troughcolor="#1e293b",
            background="#8b5cf6",
            bordercolor="#1e293b",
        )
        estilo.configure(
            "Cyan.Horizontal.TProgressbar",
            troughcolor="#1e293b",
            background="#06b6d4",
            bordercolor="#1e293b",
        )

        self.combo_modo = ttk.Combobox(
            ctrl_box,
            textvariable=self.modo_var,
            state="readonly",
            width=26,
            style="Dark.TCombobox",
            values=["Rotación automática (3 clases)", *CLASES],
        )
        self.combo_modo.pack(side="left", padx=(0, 10))

        self.btn_toggle = tk.Button(
            ctrl_box,
            text="▶ Iniciar simulación",
            command=self.toggle_simulacion,
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#4f46e5",
            activebackground="#6d28d9",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=7,
            cursor="hand2",
        )
        self.btn_toggle.pack(side="left")

        # Cuerpo principal: izquierda (gráfica + XYZ), derecha (estado + probabilidades + resultados)
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill="both", expand=True, padx=16, pady=4)

        left = tk.Frame(body, bg=BG_MAIN)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = tk.Frame(body, bg=BG_MAIN, width=425)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # Panel superior izquierdo: Lecturas numéricas X, Y, Z
        xyz_card = tk.Frame(left, bg=BG_CARD, highlightbackground="#1e293b", highlightthickness=1)
        xyz_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            xyz_card,
            text="ACELERACIÓN EN TIEMPO REAL SIMULADO (Ejes X, Y, Z en g)",
            font=("Segoe UI", 10, "bold"),
            fg=ACCENT_VIOLET,
            bg=BG_CARD,
        ).pack(anchor="w", padx=14, pady=(10, 6))

        xyz_row = tk.Frame(xyz_card, bg=BG_CARD)
        xyz_row.pack(fill="x", padx=14, pady=(0, 12))

        self.lbl_x = self._crear_tarjeta_eje(xyz_row, "EJE X (g)", ACCENT_BLUE)
        self.lbl_y = self._crear_tarjeta_eje(xyz_row, "EJE Y (g)", ACCENT_VIOLET)
        self.lbl_z = self._crear_tarjeta_eje(xyz_row, "EJE Z (g)", ACCENT_CYAN)

        # Panel inferior izquierdo: Gráfica en tiempo real simulado
        plot_card = tk.Frame(left, bg=BG_CARD, highlightbackground="#1e293b", highlightthickness=1)
        plot_card.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(7.2, 4.4), dpi=105, facecolor=BG_CARD)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#090d18")
        self.t_eje = np.arange(100) * 0.02
        (self.line_x,) = self.ax.plot(self.t_eje, self.buffer_visual[:, 0], color=ACCENT_BLUE, lw=1.8, label="Eje X")
        (self.line_y,) = self.ax.plot(self.t_eje, self.buffer_visual[:, 1], color=ACCENT_VIOLET, lw=1.8, label="Eje Y")
        (self.line_z,) = self.ax.plot(self.t_eje, self.buffer_visual[:, 2], color=ACCENT_CYAN, lw=1.8, label="Eje Z")
        self.ax.set_ylim(-2.1, 2.1)
        self.ax.set_xlim(0.0, 2.0)
        self.ax.set_title("Ventana deslizante del acelerómetro (100 lecturas · 50 Hz · 2.0 s)", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
        self.ax.set_xlabel("Tiempo en ventana (s)", color=TEXT_MUTED, fontsize=9)
        self.ax.set_ylabel("Aceleración (g)", color=TEXT_MUTED, fontsize=9)
        self.ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        self.ax.grid(color="#1e293b", linestyle="--", linewidth=0.7)
        self.ax.legend(loc="upper right", facecolor=BG_PANEL, edgecolor="#334155", labelcolor=TEXT_PRIMARY, fontsize=8.5)
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_card)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        # Panel derecho 1: Indicador de movimiento detectado + contador + estado del modelo
        det_card = tk.Frame(right, bg=BG_CARD, highlightbackground=BORDER_VIOLET, highlightthickness=1)
        det_card.pack(fill="x", pady=(0, 10))

        tk.Label(
            det_card,
            text="MOVIMIENTO DETECTADO (INFERENCIA LOCAL TFLITE INT8)",
            font=("Segoe UI", 9, "bold"),
            fg=ACCENT_BLUE,
            bg=BG_CARD,
        ).pack(anchor="w", padx=14, pady=(10, 4))

        self.lbl_movimiento = tk.Label(
            det_card,
            text="ESPERANDO SIMULACIÓN",
            font=("Segoe UI", 15, "bold"),
            fg="#ffffff",
            bg="#1e293b",
            pady=10,
        )
        self.lbl_movimiento.pack(fill="x", padx=14, pady=(2, 8))

        meta_row = tk.Frame(det_card, bg=BG_CARD)
        meta_row.pack(fill="x", padx=14, pady=(0, 10))
        self.lbl_ventanas = tk.Label(
            meta_row,
            text="Ventanas procesadas: 0",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        )
        self.lbl_ventanas.pack(side="left")
        self.lbl_estado_modelo = tk.Label(
            meta_row,
            text="Estado: Modelo INT8 listo",
            font=("Segoe UI", 9),
            fg="#4ade80",
            bg=BG_CARD,
        )
        self.lbl_estado_modelo.pack(side="right")

        # Panel derecho 2: Probabilidades de las tres clases
        prob_card = tk.Frame(right, bg=BG_CARD, highlightbackground="#1e293b", highlightthickness=1)
        prob_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            prob_card,
            text="PROBABILIDADES POR CLASE",
            font=("Segoe UI", 9, "bold"),
            fg=ACCENT_VIOLET,
            bg=BG_CARD,
        ).pack(anchor="w", padx=14, pady=(10, 6))

        self.prob_bars = {}
        self.prob_lbls = {}
        estilos_barra = [
            "Cyan.Horizontal.TProgressbar",
            "Violet.Horizontal.TProgressbar",
            "Blue.Horizontal.TProgressbar",
        ]
        for idx, clase in enumerate(CLASES):
            row = tk.Frame(prob_card, bg=BG_CARD)
            row.pack(fill="x", padx=14, pady=4)
            top = tk.Frame(row, bg=BG_CARD)
            top.pack(fill="x")
            tk.Label(top, text=clase, font=("Segoe UI", 9, "bold"), fg=TEXT_PRIMARY, bg=BG_CARD).pack(side="left")
            lbl_pct = tk.Label(top, text="0.0%", font=("Segoe UI", 9, "bold"), fg=ACCENT_BLUE, bg=BG_CARD)
            lbl_pct.pack(side="right")
            bar = ttk.Progressbar(row, style=estilos_barra[idx], length=380, mode="determinate", maximum=100)
            bar.pack(fill="x", pady=(2, 2))
            self.prob_bars[clase] = bar
            self.prob_lbls[clase] = lbl_pct

        tk.Frame(prob_card, bg=BG_CARD, height=6).pack()

        # Panel derecho 3: Resultados experimentales
        exp_card = tk.Frame(right, bg=BG_CARD, highlightbackground="#1e293b", highlightthickness=1)
        exp_card.pack(fill="both", expand=True)
        tk.Label(
            exp_card,
            text="PANEL DE RESULTADOS EXPERIMENTALES",
            font=("Segoe UI", 9, "bold"),
            fg=ACCENT_BLUE,
            bg=BG_CARD,
        ).pack(anchor="w", padx=14, pady=(10, 6))

        self.txt_resultados = tk.Text(
            exp_card,
            bg=BG_PANEL,
            fg="#e2e8f0",
            font=("Consolas", 9),
            relief="flat",
            padx=10,
            pady=8,
            wrap="word",
            height=13,
        )
        self.txt_resultados.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self.txt_resultados.configure(state="disabled")

    def _crear_tarjeta_eje(self, parent: tk.Frame, titulo: str, color: str) -> tk.Label:
        box = tk.Frame(parent, bg=BG_PANEL, highlightbackground="#293548", highlightthickness=1)
        box.pack(side="left", fill="x", expand=True, padx=4)
        tk.Label(box, text=titulo, font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_PANEL).pack(pady=(6, 0))
        lbl = tk.Label(box, text="0.000 g", font=("Consolas", 15, "bold"), fg=color, bg=BG_PANEL)
        lbl.pack(pady=(2, 8))
        return lbl

    def _cargar_resultados_experimentales(self) -> None:
        lineas = [
            "Origen de datos : SIMULADO (sin placa física)",
            "Placa objetivo  : Nano 33 BLE Sense Rev2",
            "Muestreo / Vent.: 50 Hz · 2 s (100 muestras)",
        ]
        if EVAL_JSON_PATH.exists():
            ev = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
            lineas.extend(
                [
                    f"Exactitud test  : {ev['exactitud_global_pct']:.2f}% (90 vent.)",
                    f"Latencia en PC  : {ev['latencia_media_pc_ms']:.4f} ms/vent.",
                    "Métricas por clase (Sesión 3):",
                ]
            )
            for c, m in ev["reporte_clases"].items():
                corto = c.split()[0][:6]
                lineas.append(f"  {corto:<6} P:{m['precision']:.2f} R:{m['recall']:.2f} F1:{m['f1_score']:.2f}")
        if COMP_JSON_PATH.exists():
            cp = json.loads(COMP_JSON_PATH.read_text(encoding="utf-8"))
            lineas.append(f"Flash Arduino   : {cp['flash_usada_bytes']} B ({cp['flash_pct']}%)")
            lineas.append(f"RAM global Ard. : {cp['ram_usada_bytes']} B ({cp['ram_pct']}%)")

        tam_kb = TFLITE_PATH.stat().st_size / 1024.0 if TFLITE_PATH.exists() else 0.0
        lineas.append(f"Modelo INT8     : {tam_kb:.2f} KiB")

        self.txt_resultados.configure(state="normal")
        self.txt_resultados.delete("1.0", "end")
        self.txt_resultados.insert("1.0", "\n".join(lineas))
        self.txt_resultados.configure(state="disabled")

    def _seleccionar_siguiente_ventana(self) -> np.ndarray:
        modo = self.modo_var.get()
        if modo in CLASES:
            lista = self.ventanas_por_clase[modo]
            win = lista[self.demo_idx % len(lista)]
        else:
            win = self.cola_demo[self.demo_idx % len(self.cola_demo)]
        self.demo_idx += 1
        return win

    def _inferir_ventana(self, ventana: np.ndarray) -> tuple[str, np.ndarray]:
        x = ventana.reshape(1, 100, 1, 3).astype(np.float32)
        q_in = np.clip(np.round(x / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.in_det["index"], q_in)
        self.interpreter.invoke()
        q_out = self.interpreter.get_tensor(self.out_det["index"])[0]
        probs = (q_out.astype(np.float32) - self.out_zp) * self.out_scale
        s = float(np.sum(probs))
        if s > 0:
            probs = probs / s
        return CLASES[int(np.argmax(probs))], probs

    def _actualizar_indicadores_inferencia(self, clase: str, probs: np.ndarray) -> None:
        colores_badge = {
            "REPOSO HORIZONTAL": "#0e7490",
            "INCLINACIÓN SOSTENIDA": "#6d28d9",
            "OSCILACIÓN": "#1d4ed8",
        }
        self.lbl_movimiento.configure(text=clase, bg=colores_badge.get(clase, "#1e293b"))
        for idx, c in enumerate(CLASES):
            pct = float(probs[idx]) * 100.0
            self.prob_bars[c]["value"] = pct
            self.prob_lbls[c].configure(text=f"{pct:.1f}%")
        self.lbl_ventanas.configure(text=f"Ventanas procesadas: {self.ventanas_procesadas}")

    def toggle_simulacion(self) -> None:
        self.simulando = not self.simulando
        if self.simulando:
            self.btn_toggle.configure(text="⏹ Detener simulación", bg="#be123c")
            self.lbl_estado_modelo.configure(text="Estado: Simulando @ 50 Hz (INT8)", fg="#38bdf8")
            self._tick_simulacion()
        else:
            self.btn_toggle.configure(text="▶ Iniciar simulación", bg="#4f46e5")
            self.lbl_estado_modelo.configure(text="Estado: Simulación detenida", fg="#fbbf24")

    def _avanzar_muestras(self, paso: int = 5) -> None:
        for _ in range(paso):
            if self.sample_cursor >= 100:
                self.sample_cursor = 0
                self.ventanas_procesadas += 1
                clase, probs = self._inferir_ventana(self.ventana_actual)
                self._actualizar_indicadores_inferencia(clase, probs)
                self.ventana_actual = self._seleccionar_siguiente_ventana()

            muestra = self.ventana_actual[self.sample_cursor]
            self.buffer_visual[:-1] = self.buffer_visual[1:]
            self.buffer_visual[-1] = muestra
            self.sample_cursor += 1

        ultima = self.buffer_visual[-1]
        self.lbl_x.configure(text=f"{ultima[0]:+.3f} g")
        self.lbl_y.configure(text=f"{ultima[1]:+.3f} g")
        self.lbl_z.configure(text=f"{ultima[2]:+.3f} g")

        self.line_x.set_ydata(self.buffer_visual[:, 0])
        self.line_y.set_ydata(self.buffer_visual[:, 1])
        self.line_z.set_ydata(self.buffer_visual[:, 2])
        self.canvas.draw_idle()

    def _tick_simulacion(self) -> None:
        if not self.simulando:
            return
        self._avanzar_muestras(paso=5)
        self.root.after(70, self._tick_simulacion)

    def _renderizar_snapshot_offscreen(self, out_path: Path) -> None:
        """Compone la vista exacta de la interfaz con el canvas Matplotlib vivo cuando Win32 grab no está disponible."""
        W, H = 1240, 790
        img = Image.new("RGB", (W, H), BG_MAIN)
        draw = ImageDraw.Draw(img)

        try:
            f_title = ImageFont.truetype("segoeuib.ttf", 24)
            f_h2 = ImageFont.truetype("segoeuib.ttf", 13)
            f_txt = ImageFont.truetype("segoeui.ttf", 13)
            f_bold = ImageFont.truetype("segoeuib.ttf", 14)
            f_num = ImageFont.truetype("consolab.ttf", 22)
            f_mono = ImageFont.truetype("consola.ttf", 12)
        except OSError:
            f_title = f_h2 = f_txt = f_bold = f_num = f_mono = ImageFont.load_default()

        # Barra superior
        draw.rectangle([16, 12, W - 16, 86], fill="#0b1020", outline=BORDER_VIOLET, width=2)
        draw.text((34, 22), "TINYML MOTION LAB", fill=ACCENT_BLUE, font=f_title)
        draw.text(
            (34, 54),
            "Clasificador Inteligente de Movimiento · Arduino Nano 33 BLE Sense Rev2 (Simulación 50 Hz · Ventana 2 s / 100 muestras)",
            fill=TEXT_MUTED,
            font=f_txt,
        )
        draw.rectangle([820, 30, 1020, 64], fill=BG_PANEL, outline="#334155")
        draw.text((832, 39), self.modo_var.get()[:24], fill=TEXT_PRIMARY, font=f_txt)
        draw.rectangle([1034, 28, 1206, 66], fill="#be123c")
        draw.text((1052, 38), "Detener simulacion", fill="#ffffff", font=f_bold)

        # Panel XYZ
        draw.rectangle([16, 98, 782, 204], fill=BG_CARD, outline="#1e293b", width=1)
        draw.text((32, 108), "ACELERACIÓN EN TIEMPO REAL SIMULADO (Ejes X, Y, Z en g)", fill=ACCENT_VIOLET, font=f_h2)
        ultima = self.buffer_visual[-1]
        ejes_info = [
            ("EJE X (g)", f"{ultima[0]:+.3f} g", ACCENT_BLUE, 32),
            ("EJE Y (g)", f"{ultima[1]:+.3f} g", ACCENT_VIOLET, 282),
            ("EJE Z (g)", f"{ultima[2]:+.3f} g", ACCENT_CYAN, 532),
        ]
        for nom, val, col, x0 in ejes_info:
            draw.rectangle([x0, 134, x0 + 234, 194], fill=BG_PANEL, outline="#293548", width=1)
            draw.text((x0 + 80, 142), nom, fill=TEXT_MUTED, font=f_txt)
            draw.text((x0 + 62, 162), val, fill=col, font=f_num)

        # Gráfica Matplotlib en vivo (capturada desde buffer_rgba del canvas)
        draw.rectangle([16, 214, 782, 774], fill=BG_CARD, outline="#1e293b", width=1)
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        plot_img = Image.fromarray(buf).convert("RGB").resize((748, 538), Image.Resampling.LANCZOS)
        img.paste(plot_img, (25, 224))

        # Columna derecha: Movimiento detectado
        rx0, rx1 = 796, W - 16
        draw.rectangle([rx0, 98, rx1, 228], fill=BG_CARD, outline=BORDER_VIOLET, width=2)
        draw.text((rx0 + 16, 108), "MOVIMIENTO DETECTADO (INFERENCIA LOCAL INT8)", fill=ACCENT_BLUE, font=f_h2)
        det_txt = self.lbl_movimiento.cget("text")
        det_bg = self.lbl_movimiento.cget("bg")
        draw.rectangle([rx0 + 16, 134, rx1 - 16, 186], fill=det_bg)
        draw.text((rx0 + 135, 150), det_txt, fill="#ffffff", font=f_bold)
        draw.text((rx0 + 16, 198), self.lbl_ventanas.cget("text"), fill=TEXT_PRIMARY, font=f_txt)
        draw.text((rx0 + 210, 198), self.lbl_estado_modelo.cget("text"), fill=ACCENT_BLUE, font=f_txt)

        # Probabilidades por clase
        draw.rectangle([rx0, 238, rx1, 434], fill=BG_CARD, outline="#1e293b", width=1)
        draw.text((rx0 + 16, 248), "PROBABILIDADES POR CLASE", fill=ACCENT_VIOLET, font=f_h2)
        bar_colors = [ACCENT_CYAN, ACCENT_VIOLET, "#3b82f6"]
        y_bar = 278
        for idx, c in enumerate(CLASES):
            pct = float(self.prob_bars[c]["value"])
            draw.text((rx0 + 16, y_bar), c, fill=TEXT_PRIMARY, font=f_txt)
            draw.text((rx1 - 65, y_bar), f"{pct:.1f}%", fill=ACCENT_BLUE, font=f_bold)
            draw.rectangle([rx0 + 16, y_bar + 20, rx1 - 16, y_bar + 34], fill="#1e293b")
            fill_w = int((rx1 - rx0 - 32) * max(0.0, min(100.0, pct)) / 100.0)
            if fill_w > 0:
                draw.rectangle([rx0 + 16, y_bar + 20, rx0 + 16 + fill_w, y_bar + 34], fill=bar_colors[idx])
            y_bar += 50

        # Panel de resultados experimentales
        draw.rectangle([rx0, 444, rx1, 774], fill=BG_CARD, outline="#1e293b", width=1)
        draw.text((rx0 + 16, 454), "PANEL DE RESULTADOS EXPERIMENTALES", fill=ACCENT_BLUE, font=f_h2)
        draw.rectangle([rx0 + 14, 480, rx1 - 14, 760], fill=BG_PANEL)
        res_txt = self.txt_resultados.get("1.0", "end").strip()
        ry = 492
        for ln in res_txt.splitlines():
            draw.text((rx0 + 24, ry), ln, fill="#e2e8f0", font=f_mono)
            ry += 20

        img.save(out_path)

    def _modo_captura_automatica(self) -> None:
        """Ejecuta ciclos simulados breves, captura la ventana real y cierra."""
        try:
            self.simulando = True
            self.btn_toggle.configure(text="⏹ Detener simulación", bg="#be123c")
            self.lbl_estado_modelo.configure(text="Estado: Simulando @ 50 Hz (INT8)", fg="#38bdf8")
            self.modo_var.set("OSCILACIÓN")
            self._avanzar_muestras(paso=260)
            self.canvas.draw()
            self.root.update_idletasks()
            self.root.update()

            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                x = self.root.winfo_rootx()
                y = self.root.winfo_rooty()
                w = self.root.winfo_width()
                h = self.root.winfo_height()
                img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
                img.save(self.snapshot_path)
            except OSError:
                self._renderizar_snapshot_offscreen(self.snapshot_path)
            print(f"[OK] Captura de la interfaz guardada en {self.snapshot_path}")
        finally:
            self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="TINYML MOTION LAB")
    parser.add_argument("--snapshot", type=Path, default=None, help="Captura pantalla de la GUI y sale")
    args = parser.parse_args()

    root = tk.Tk()
    app = TinyMLMotionLabApp(root, snapshot_path=args.snapshot)
    root.mainloop()


if __name__ == "__main__":
    main()
