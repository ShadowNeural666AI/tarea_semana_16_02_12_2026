"""
Interfaz gráfica profesional para INSPECTOR LAB usando Tkinter + Pillow.

Incluye:
- Pestaña 1: Panel principal de inspección (Original vs Detección rotulada,
  selector de configuración A/B, carga de imágenes o selección del dataset,
  estado de P01..P04, contadores KPI, indicadores estadísticos por color y precisión).
- Pestaña 2: Comparación experimental (evaluación real sobre las 12 fotos / 48 casos,
  tabla comparativa A vs B, detalle de casos y exportación automática de evidencias).
"""

from pathlib import Path
from typing import Dict, Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from .config import (
    COLORES_ESTADO_HEX,
    DATASET_DIR,
    ESTADO_LIBRE,
    ESTADO_MANTENIMIENTO,
    ESTADO_OCUPADO,
    ESTADO_SIN_SENAL,
    EVIDENCIAS_DIR,
    PUESTOS,
    obtener_info_entorno,
)
from .detector_a import procesar_configuracion_a
from .detector_b import procesar_configuracion_b
from .detector_base import ResultadoInspeccion
from .evaluator import (
    cargar_o_crear_registro,
    ejecutar_experimento_completo,
    exportar_evidencias,
)

# Paleta visual oscura profesional
BG_APP = "#0B1120"
BG_PANEL = "#111827"
BG_CARD = "#1E293B"
BG_BORDER = "#334155"
FG_TEXT = "#F8FAFC"
FG_MUTED = "#94A3B8"
ACCENT_BLUE = "#3B82F6"
ACCENT_CYAN = "#06B6D4"


class InspectorLabApp(tk.Tk):
    """Ventana principal de la aplicación INSPECTOR LAB."""

    def __init__(self) -> None:
        super().__init__()
        self.title("INSPECTOR LAB — Inspección Visual de Puestos con OpenCV")
        self.geometry("1320x800")
        self.minsize(1120, 680)
        self.configure(bg=BG_APP)

        # Estado interno
        self.df_registro: pd.DataFrame = cargar_o_crear_registro(DATASET_DIR)
        self.imagen_actual_bgr: Optional[np.ndarray] = None
        self.ruta_actual: Optional[Path] = None
        self.resultado_actual: Optional[ResultadoInspeccion] = None
        self.config_var = tk.StringVar(value="B")
        self.dataset_combo_var = tk.StringVar()

        # Referencias PhotoImage para evitar recolección de basura
        self._photo_orig: Optional[ImageTk.PhotoImage] = None
        self._photo_det: Optional[ImageTk.PhotoImage] = None

        # Resultados experimentales en memoria
        self.df_detalle_exp: Optional[pd.DataFrame] = None
        self.df_comparativa_exp: Optional[pd.DataFrame] = None

        self._configurar_estilos()
        self._construir_ui()

        # Cargar la primera imagen del dataset automáticamente al iniciar
        fotos = sorted(DATASET_DIR.glob("img_*.png"))
        if fotos:
            self.dataset_combo_var.set(fotos[0].name)
            self._cargar_imagen_desde_ruta(fotos[0])

    def _configurar_estilos(self) -> None:
        """Configura estilos ttk oscuros y limpios."""
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TNotebook", background=BG_APP, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_MUTED,
            padding=(16, 8),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", ACCENT_BLUE)],
            foreground=[("selected", "#FFFFFF")],
        )

        style.configure(
            "Lab.Treeview",
            background=BG_CARD,
            foreground=FG_TEXT,
            fieldbackground=BG_CARD,
            rowheight=26,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Lab.Treeview.Heading",
            background="#0F172A",
            foreground=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Lab.Treeview", background=[("selected", "#2563EB")])

        style.configure(
            "TCombobox",
            fieldbackground=BG_CARD,
            background=BG_CARD,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )

    def _construir_ui(self) -> None:
        """Construye la estructura completa de la ventana."""
        # --- Encabezado superior ---
        header = tk.Frame(self, bg=BG_PANEL, height=58, highlightbackground=BG_BORDER, highlightthickness=1)
        header.pack(fill="x", padx=10, pady=(8, 4))
        header.pack_propagate(False)

        tk.Label(
            header,
            text="INSPECTOR LAB",
            bg=BG_PANEL,
            fg=ACCENT_CYAN,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left", padx=(16, 8))

        tk.Label(
            header,
            text="Inspección Visual Automatizada de Puestos de Laboratorio",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 10),
        ).pack(side="left")

        info = obtener_info_entorno()
        ver_txt = f"Python {info['python']}  |  OpenCV {info['opencv']}  |  NumPy {info['numpy']}  |  Pandas {info['pandas']}"
        tk.Label(
            header,
            text=ver_txt,
            bg=BG_PANEL,
            fg="#64748B",
            font=("Consolas", 8),
        ).pack(side="right", padx=16)

        # --- Contenedor de pestañas ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=4)

        self.tab_inspeccion = tk.Frame(self.notebook, bg=BG_APP)
        self.tab_experimento = tk.Frame(self.notebook, bg=BG_APP)
        self.notebook.add(self.tab_inspeccion, text="  Panel de Inspección  ")
        self.notebook.add(self.tab_experimento, text="  Comparación Experimental y Evidencias  ")

        self._construir_tab_inspeccion()
        self._construir_tab_experimento()

        # --- Barra de estado inferior ---
        self.status_var = tk.StringVar(value="Sistema listo.")
        status_bar = tk.Label(
            self,
            textvariable=self.status_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            anchor="w",
            font=("Segoe UI", 9),
            padx=12,
            pady=4,
        )
        status_bar.pack(fill="x", padx=10, pady=(2, 6))

    def _construir_tab_inspeccion(self) -> None:
        """Construye la pestaña principal de inspección visual."""
        # Barra de controles superior
        ctrl = tk.Frame(self.tab_inspeccion, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        ctrl.pack(fill="x", pady=(6, 6))

        btn_cargar = tk.Button(
            ctrl,
            text="Cargar Imagen...",
            command=self._accion_cargar_imagen,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        )
        btn_cargar.pack(side="left", padx=10, pady=8)

        tk.Label(ctrl, text="Dataset:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side="left", padx=(6, 4)
        )
        fotos = [p.name for p in sorted(DATASET_DIR.glob("img_*.png"))]
        self.combo_dataset = ttk.Combobox(
            ctrl,
            textvariable=self.dataset_combo_var,
            values=fotos,
            state="readonly",
            width=24,
            font=("Segoe UI", 9),
        )
        self.combo_dataset.pack(side="left", padx=4)
        self.combo_dataset.bind("<<ComboboxSelected>>", self._al_seleccionar_dataset)

        # Selector Configuración A / B
        tk.Label(ctrl, text="Pipeline:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side="left", padx=(18, 6)
        )
        for val, lbl in [("A", "Configuración A (Básico)"), ("B", "Configuración B (Homografía + CLAHE)")]:
            rb = tk.Radiobutton(
                ctrl,
                text=lbl,
                variable=self.config_var,
                value=val,
                command=self._reprocesar_actual,
                bg=BG_PANEL,
                fg=FG_TEXT,
                selectcolor="#0F172A",
                activebackground=BG_PANEL,
                activeforeground=ACCENT_CYAN,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            rb.pack(side="left", padx=6)

        btn_evid = tk.Button(
            ctrl,
            text="Exportar Evidencias",
            command=self._accion_exportar_evidencias,
            bg="#0D9488",
            fg="#FFFFFF",
            activebackground="#0F766E",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )
        btn_evid.pack(side="right", padx=10, pady=8)

        # Cuerpo principal dividido: Visores (izquierda/centro) + Panel analítico (derecha)
        cuerpo = tk.Frame(self.tab_inspeccion, bg=BG_APP)
        cuerpo.pack(fill="both", expand=True)
        cuerpo.columnconfigure(0, weight=3)
        cuerpo.columnconfigure(1, weight=1)
        cuerpo.rowconfigure(0, weight=1)

        # --- Visores de imagen (Original y Detección) ---
        visores = tk.Frame(cuerpo, bg=BG_APP)
        visores.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        visores.rowconfigure(0, weight=1)
        visores.rowconfigure(1, weight=1)
        visores.columnconfigure(0, weight=1)

        # Panel Original
        marco_orig = tk.Frame(visores, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        marco_orig.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        tk.Label(
            marco_orig,
            text="FOTOGRAFÍA ORIGINAL",
            bg="#0F172A",
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            padx=10,
            pady=4,
        ).pack(fill="x")
        self.canvas_orig = tk.Label(marco_orig, bg="#090D16")
        self.canvas_orig.pack(fill="both", expand=True, padx=6, pady=6)

        # Panel Detección Rotulada
        marco_det = tk.Frame(visores, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        marco_det.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        tk.Label(
            marco_det,
            text="DETECCIÓN DE TARJETAS CON RECTÁNGULOS Y ETIQUETAS",
            bg="#0F172A",
            fg=ACCENT_CYAN,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            padx=10,
            pady=4,
        ).pack(fill="x")
        self.canvas_det = tk.Label(marco_det, bg="#090D16")
        self.canvas_det.pack(fill="both", expand=True, padx=6, pady=6)

        # Redibujar imágenes al cambiar tamaño de ventana
        self.canvas_orig.bind("<Configure>", lambda _e: self._refrescar_lienzos())
        self.canvas_det.bind("<Configure>", lambda _e: self._refrescar_lienzos())

        # --- Panel lateral derecho (Estados, Contadores, Estadísticas, Precisión) ---
        lateral = tk.Frame(cuerpo, bg=BG_PANEL, width=360, highlightbackground=BG_BORDER, highlightthickness=1)
        lateral.grid(row=0, column=1, sticky="nsew")
        lateral.pack_propagate(False)

        # 1. Estado individual de P01..P04
        tk.Label(
            lateral,
            text="ESTADO DE PUESTOS",
            bg="#0F172A",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=6,
        ).pack(fill="x")

        grid_puestos = tk.Frame(lateral, bg=BG_PANEL)
        grid_puestos.pack(fill="x", padx=10, pady=8)
        grid_puestos.columnconfigure(0, weight=1)
        grid_puestos.columnconfigure(1, weight=1)

        self.tarjetas_puestos: Dict[str, Dict[str, tk.Label]] = {}
        for idx, puesto in enumerate(PUESTOS):
            r, c = divmod(idx, 2)
            card = tk.Frame(grid_puestos, bg=BG_CARD, highlightbackground=BG_BORDER, highlightthickness=1)
            card.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            lbl_id = tk.Label(card, text=puesto, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold"))
            lbl_id.pack(anchor="w", padx=8, pady=(5, 0))
            lbl_est = tk.Label(
                card,
                text="SIN SEÑAL",
                bg=COLORES_ESTADO_HEX[ESTADO_SIN_SENAL],
                fg="#FFFFFF",
                font=("Segoe UI", 8, "bold"),
                padx=6,
                pady=3,
            )
            lbl_est.pack(fill="x", padx=8, pady=(4, 4))
            lbl_meta = tk.Label(card, text="Área: 0 px²", bg=BG_CARD, fg="#94A3B8", font=("Segoe UI", 7))
            lbl_meta.pack(anchor="w", padx=8, pady=(0, 5))
            self.tarjetas_puestos[puesto] = {"estado": lbl_est, "meta": lbl_meta}

        # 2. Contadores por estado
        tk.Label(
            lateral,
            text="CONTADOR GENERAL DE ESTADOS",
            bg="#0F172A",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=6,
        ).pack(fill="x", pady=(4, 0))

        grid_cnt = tk.Frame(lateral, bg=BG_PANEL)
        grid_cnt.pack(fill="x", padx=10, pady=8)
        for i in range(4):
            grid_cnt.columnconfigure(i, weight=1)

        self.contadores_labels: Dict[str, tk.Label] = {}
        definiciones_cnt = [
            (ESTADO_LIBRE, "LIBRES"),
            (ESTADO_OCUPADO, "OCUPADOS"),
            (ESTADO_MANTENIMIENTO, "MANTEN."),
            (ESTADO_SIN_SENAL, "SIN SEÑAL"),
        ]
        for idx, (estado_key, titulo_corto) in enumerate(definiciones_cnt):
            box = tk.Frame(grid_cnt, bg=BG_CARD, highlightbackground=COLORES_ESTADO_HEX[estado_key], highlightthickness=1)
            box.grid(row=0, column=idx, sticky="nsew", padx=3)
            val_lbl = tk.Label(box, text="0", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 14, "bold"))
            val_lbl.pack(pady=(6, 0))
            tk.Label(
                box,
                text=titulo_corto,
                bg=BG_CARD,
                fg=COLORES_ESTADO_HEX[estado_key],
                font=("Segoe UI", 7, "bold"),
            ).pack(pady=(0, 6))
            self.contadores_labels[estado_key] = val_lbl

        # 3. Indicadores estadísticos por color
        tk.Label(
            lateral,
            text="INDICADORES ESTADÍSTICOS POR COLOR",
            bg="#0F172A",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=6,
        ).pack(fill="x", pady=(4, 0))

        stats_frame = tk.Frame(lateral, bg=BG_PANEL)
        stats_frame.pack(fill="x", padx=12, pady=6)

        self.barras_color: Dict[str, Dict] = {}
        colores_info = [
            ("VERDE", "Verde (LIBRE)", COLORES_ESTADO_HEX[ESTADO_LIBRE]),
            ("ROJO", "Rojo (OCUPADO)", COLORES_ESTADO_HEX[ESTADO_OCUPADO]),
            ("AMARILLO", "Amarillo (MANTENIMIENTO)", COLORES_ESTADO_HEX[ESTADO_MANTENIMIENTO]),
            ("SIN_TARJETA", "Sin tarjeta (SIN SEÑAL)", COLORES_ESTADO_HEX[ESTADO_SIN_SENAL]),
        ]
        for key, nombre, color_hex in colores_info:
            fila = tk.Frame(stats_frame, bg=BG_PANEL)
            fila.pack(fill="x", pady=3)
            top = tk.Frame(fila, bg=BG_PANEL)
            top.pack(fill="x")
            tk.Label(top, text=nombre, bg=BG_PANEL, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
            lbl_pct = tk.Label(top, text="0% (0/4)", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8, "bold"))
            lbl_pct.pack(side="right")

            barra_bg = tk.Canvas(fila, height=8, bg="#0F172A", highlightthickness=0)
            barra_bg.pack(fill="x", pady=(2, 0))
            self.barras_color[key] = {"canvas": barra_bg, "label": lbl_pct, "color": color_hex, "pct": 0.0}

        # 4. Tarjeta de Precisión
        tk.Label(
            lateral,
            text="PORCENTAJE DE PRECISIÓN",
            bg="#0F172A",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=12,
            pady=6,
        ).pack(fill="x", pady=(8, 0))

        prec_box = tk.Frame(lateral, bg=BG_CARD, highlightbackground=ACCENT_BLUE, highlightthickness=1)
        prec_box.pack(fill="x", padx=12, pady=8)
        self.lbl_precision_actual = tk.Label(
            prec_box, text="— %", bg=BG_CARD, fg=ACCENT_CYAN, font=("Segoe UI", 20, "bold")
        )
        self.lbl_precision_actual.pack(pady=(8, 2))
        self.lbl_precision_detalle = tk.Label(
            prec_box,
            text="Imagen actual vs registro manual",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=310,
        )
        self.lbl_precision_detalle.pack(pady=(0, 8), padx=8)

    def _construir_tab_experimento(self) -> None:
        """Construye la pestaña de comparación experimental (A vs B sobre 48 casos)."""
        top_bar = tk.Frame(self.tab_experimento, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        top_bar.pack(fill="x", pady=6)

        tk.Button(
            top_bar,
            text="Ejecutar Comparación (12 Fotos / 48 Estados)",
            command=self._accion_ejecutar_experimento,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
        ).pack(side="left", padx=10, pady=8)

        tk.Button(
            top_bar,
            text="Exportar Todas las Evidencias",
            command=self._accion_exportar_evidencias,
            bg="#0D9488",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
        ).pack(side="left", padx=6, pady=8)

        self.lbl_exp_resumen = tk.Label(
            top_bar,
            text="Presione 'Ejecutar Comparación' para calcular métricas reales.",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        )
        self.lbl_exp_resumen.pack(side="right", padx=14)

        # Tabla comparativa principal
        marco_comp = tk.Frame(self.tab_experimento, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        marco_comp.pack(fill="x", pady=(0, 8))
        tk.Label(
            marco_comp,
            text="TABLA COMPARATIVA DE CONFIGURACIONES (PORCENTAJE DE ACIERTOS = ACIERTOS / 48 × 100)",
            bg="#0F172A",
            fg=ACCENT_CYAN,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=5,
        ).pack(fill="x")

        cols_comp = ("Configuración", "Estados evaluados", "Aciertos", "Errores", "Porcentaje de precisión (%)")
        self.tree_comp = ttk.Treeview(marco_comp, columns=cols_comp, show="headings", height=3, style="Lab.Treeview")
        for col in cols_comp:
            self.tree_comp.heading(col, text=col)
            self.tree_comp.column(col, anchor="center", width=180)
        self.tree_comp.pack(fill="x", padx=8, pady=8)

        # Tabla de detalle de los 96 registros (48 x 2 configs)
        marco_det = tk.Frame(self.tab_experimento, bg=BG_PANEL, highlightbackground=BG_BORDER, highlightthickness=1)
        marco_det.pack(fill="both", expand=True)
        tk.Label(
            marco_det,
            text="REGISTRO DETALLADO POR FOTOGRAFÍA Y PUESTO",
            bg="#0F172A",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=5,
        ).pack(fill="x")

        cols_det = ("configuracion", "fotografia", "categoria", "puesto", "estado_esperado", "estado_detectado", "acierto")
        self.tree_det = ttk.Treeview(marco_det, columns=cols_det, show="headings", style="Lab.Treeview")
        titulos_det = {
            "configuracion": "Configuración",
            "fotografia": "Fotografía",
            "categoria": "Categoría",
            "puesto": "Puesto",
            "estado_esperado": "Esperado",
            "estado_detectado": "Detectado",
            "acierto": "Resultado",
        }
        for col in cols_det:
            self.tree_det.heading(col, text=titulos_det[col])
            self.tree_det.column(col, anchor="center", width=130)

        scroll_y = ttk.Scrollbar(marco_det, orient="vertical", command=self.tree_det.yview)
        self.tree_det.configure(yscrollcommand=scroll_y.set)
        scroll_y.pack(side="right", fill="y", pady=6)
        self.tree_det.pack(fill="both", expand=True, padx=(8, 0), pady=6)

    def _accion_cargar_imagen(self) -> None:
        """Abre diálogo de archivos para cargar una fotografía personalizada."""
        carpeta_pruebas = DATASET_DIR.parent / "pruebas_usuario"
        inicio = carpeta_pruebas if carpeta_pruebas.exists() else DATASET_DIR
        ruta = filedialog.askopenfilename(
            title="Seleccionar fotografía de laboratorio",
            initialdir=str(inicio),
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            self._cargar_imagen_desde_ruta(Path(ruta))

    def _al_seleccionar_dataset(self, _event=None) -> None:
        nombre = self.dataset_combo_var.get()
        if nombre:
            self._cargar_imagen_desde_ruta(DATASET_DIR / nombre)

    def _cargar_imagen_desde_ruta(self, ruta: Path) -> None:
        try:
            # Lectura robusta incluso con caracteres especiales en rutas Windows
            datos = np.fromfile(str(ruta), dtype=np.uint8)
            img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"No se pudo decodificar la imagen:\n{ruta}")

            self.imagen_actual_bgr = img
            self.ruta_actual = ruta
            if ruta.parent == DATASET_DIR and ruta.name in self.combo_dataset["values"]:
                self.dataset_combo_var.set(ruta.name)
            self._reprocesar_actual()
        except Exception as exc:
            messagebox.showerror("Error al cargar imagen", str(exc))

    def _obtener_esperados_actual(self) -> Optional[Dict[str, str]]:
        if self.ruta_actual is None:
            return None
        sub = self.df_registro[self.df_registro["fotografia"] == self.ruta_actual.name]
        if len(sub) == len(PUESTOS):
            return dict(zip(sub["puesto"], sub["estado_esperado"]))
        return None

    def _reprocesar_actual(self) -> None:
        """Ejecuta la configuración seleccionada sobre la imagen actual y actualiza toda la UI."""
        if self.imagen_actual_bgr is None:
            return

        try:
            esperados = self._obtener_esperados_actual()
            ruta_str = str(self.ruta_actual) if self.ruta_actual else ""
            if self.config_var.get() == "A":
                res = procesar_configuracion_a(self.imagen_actual_bgr, ruta_str, esperados)
            else:
                res = procesar_configuracion_b(self.imagen_actual_bgr, ruta_str, esperados)

            self.resultado_actual = res
            self._actualizar_panel_resultados(res, esperados)
            self._refrescar_lienzos()
            self.status_var.set(
                f"Imagen: {self.ruta_actual.name if self.ruta_actual else 'Personalizada'}  |  "
                f"{res.configuracion}  |  {res.notas}"
            )
        except Exception as exc:
            messagebox.showerror("Error de procesamiento", f"Ocurrió un error al procesar la imagen:\n{exc}")

    def _actualizar_panel_resultados(
        self, res: ResultadoInspeccion, esperados: Optional[Dict[str, str]]
    ) -> None:
        # 1. Tarjetas P01..P04
        for puesto in PUESTOS:
            det = res.detecciones[puesto]
            color_hex = COLORES_ESTADO_HEX.get(det.estado, "#64748B")
            widgets = self.tarjetas_puestos[puesto]
            widgets["estado"].config(text=det.estado, bg=color_hex)
            meta = f"Área: {int(det.area_px)} px²"
            if esperados and puesto in esperados:
                marca = "OK" if det.estado == esperados[puesto] else f"Esp: {esperados[puesto]}"
                meta = f"{meta} | {marca}"
            widgets["meta"].config(text=meta)

        # 2. Contadores de estado
        conteos = res.contadores_estados()
        for estado_key, lbl in self.contadores_labels.items():
            lbl.config(text=str(conteos.get(estado_key, 0)))

        # 3. Indicadores estadísticos por color
        for key, info_bar in self.barras_color.items():
            stat = res.estadisticas_color.get(key, {})
            pct_puestos = float(stat.get("porcentaje_puestos", 0.0))
            cnt_puestos = int(stat.get("puestos", 0))
            pct_area = float(stat.get("porcentaje_area_imagen", 0.0))
            info_bar["pct"] = pct_puestos
            txt = f"{pct_puestos:.0f}% ({cnt_puestos}/4)"
            if key != "SIN_TARJETA":
                txt += f" · {pct_area:.1f}% área"
            info_bar["label"].config(text=txt)

            canvas_b: tk.Canvas = info_bar["canvas"]
            canvas_b.update_idletasks()
            w_bar = max(120, canvas_b.winfo_width())
            canvas_b.delete("all")
            canvas_b.create_rectangle(0, 0, int(w_bar * pct_puestos / 100.0), 8, fill=info_bar["color"], outline="")

        # 4. Precisión de la imagen actual (o global si ya se ejecutó experimento)
        if esperados:
            aciertos = sum(1 for p in PUESTOS if res.detecciones[p].estado == esperados[p])
            pct = (aciertos / len(PUESTOS)) * 100.0
            self.lbl_precision_actual.config(text=f"{pct:.1f}%")
            self.lbl_precision_detalle.config(
                text=f"Imagen actual ({res.configuracion}): {aciertos}/4 puestos correctos"
            )
        elif self.df_comparativa_exp is not None:
            fila = self.df_comparativa_exp[self.df_comparativa_exp["Configuración"] == res.configuracion].iloc[0]
            self.lbl_precision_actual.config(text=f"{fila['Porcentaje de precisión (%)']:.2f}%")
            self.lbl_precision_detalle.config(
                text=f"Precisión experimental ({res.configuracion}): {int(fila['Aciertos'])}/48"
            )
        else:
            self.lbl_precision_actual.config(text="N/A")
            self.lbl_precision_detalle.config(
                text="Imagen externa sin etiqueta manual. Ejecute la comparación para ver precisión del dataset."
            )

    def _convertir_para_canvas(self, img_bgr: np.ndarray, widget: tk.Label) -> Optional[ImageTk.PhotoImage]:
        w_box = widget.winfo_width()
        h_box = widget.winfo_height()
        if w_box < 20 or h_box < 20:
            w_box, h_box = 620, 260

        h_img, w_img = img_bgr.shape[:2]
        escala = min((w_box - 8) / w_img, (h_box - 8) / h_img)
        nw = max(1, int(w_img * escala))
        nh = max(1, int(h_img * escala))

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(pil_img)

    def _refrescar_lienzos(self) -> None:
        if self.imagen_actual_bgr is not None:
            self._photo_orig = self._convertir_para_canvas(self.imagen_actual_bgr, self.canvas_orig)
            self.canvas_orig.config(image=self._photo_orig)

        if self.resultado_actual is not None:
            self._photo_det = self._convertir_para_canvas(self.resultado_actual.imagen_anotada, self.canvas_det)
            self.canvas_det.config(image=self._photo_det)

    def _accion_ejecutar_experimento(self) -> None:
        try:
            self.status_var.set("Ejecutando comparación experimental sobre las 12 fotografías...")
            self.update_idletasks()

            df_det, df_comp, _ = ejecutar_experimento_completo(DATASET_DIR)
            self.df_detalle_exp = df_det
            self.df_comparativa_exp = df_comp

            for item in self.tree_comp.get_children():
                self.tree_comp.delete(item)
            for _, row in df_comp.iterrows():
                self.tree_comp.insert("", "end", values=tuple(row.values))

            for item in self.tree_det.get_children():
                self.tree_det.delete(item)
            for _, row in df_det.iterrows():
                estado_ok = "OK" if row["acierto"] else "ERROR"
                self.tree_det.insert(
                    "",
                    "end",
                    values=(
                        row["configuracion"],
                        row["fotografia"],
                        row["categoria"],
                        row["puesto"],
                        row["estado_esperado"],
                        row["estado_detectado"],
                        estado_ok,
                    ),
                )

            fila_a = df_comp[df_comp["Configuración"] == "Configuración A"].iloc[0]
            fila_b = df_comp[df_comp["Configuración"] == "Configuración B"].iloc[0]
            self.lbl_exp_resumen.config(
                text=f"Config. A: {fila_a['Porcentaje de precisión (%)']}% ({int(fila_a['Aciertos'])}/48)  |  "
                f"Config. B: {fila_b['Porcentaje de precisión (%)']}% ({int(fila_b['Aciertos'])}/48)",
                fg=ACCENT_CYAN,
            )
            self.status_var.set("Comparación experimental completada correctamente sobre 48 casos.")
        except Exception as exc:
            messagebox.showerror("Error experimental", f"No se pudo completar el experimento:\n{exc}")

    def _accion_exportar_evidencias(self) -> None:
        try:
            self._accion_ejecutar_experimento()
            rutas = exportar_evidencias(EVIDENCIAS_DIR, DATASET_DIR)
            self.status_var.set(f"Evidencias exportadas en: {EVIDENCIAS_DIR}")
            messagebox.showinfo(
                "Evidencias Exportadas",
                "Se generaron correctamente los archivos en la carpeta 'evidencias':\n\n"
                f"• {rutas['csv_detalle'].name}\n"
                f"• {rutas['csv_comparativa'].name}\n"
                f"• {rutas['informe_md'].name}\n"
                f"• {rutas['img_1'].name}\n"
                f"• {rutas['img_2'].name}\n"
                f"• {rutas['img_3'].name}",
            )
        except Exception as exc:
            messagebox.showerror("Error al exportar", f"No se pudieron exportar las evidencias:\n{exc}")


def iniciar_aplicacion() -> None:
    """Punto de entrada gráfico de INSPECTOR LAB."""
    app = InspectorLabApp()
    app.mainloop()
