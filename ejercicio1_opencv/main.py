"""
INSPECTOR LAB — Punto de entrada principal.

Permite iniciar la interfaz gráfica Tkinter o ejecutar en modo consola
la generación del dataset, la comparación experimental y la exportación de evidencias.

Uso:
    python main.py                  # Inicia la interfaz gráfica Tkinter
    python main.py --experimento    # Ejecuta experimento completo y exporta evidencias
"""

import argparse

from src.config import DATASET_DIR, EVIDENCIAS_DIR, obtener_info_entorno
from src.dataset_generator import generar_dataset
from src.evaluator import ejecutar_experimento_completo, exportar_evidencias


def main() -> None:
    parser = argparse.ArgumentParser(
        description="INSPECTOR LAB — Inspección visual automatizada de puestos de laboratorio."
    )
    parser.add_argument(
        "--experimento",
        action="store_true",
        help="Ejecuta el experimento sobre las 12 fotos y exporta todas las evidencias sin abrir GUI.",
    )
    parser.add_argument(
        "--regenerar-dataset",
        action="store_true",
        help="Regenera las 12 fotografías de prueba y el registro manual de 48 casos.",
    )
    args = parser.parse_args()

    if args.regenerar_dataset:
        generar_dataset(DATASET_DIR, sobrescribir=True)

    if args.experimento:
        info = obtener_info_entorno()
        print("=== INSPECTOR LAB | MODO EXPERIMENTAL ===")
        print(
            f"Entorno -> Python {info['python']} | OpenCV {info['opencv']} | "
            f"NumPy {info['numpy']} | Pandas {info['pandas']}"
        )
        _, df_comp, _ = ejecutar_experimento_completo(DATASET_DIR)
        print("\nTabla comparativa (48 casos):")
        print(df_comp.to_string(index=False))
        rutas = exportar_evidencias(EVIDENCIAS_DIR, DATASET_DIR)
        print("\nEvidencias exportadas:")
        for clave, ruta in rutas.items():
            print(f"  - {clave}: {ruta}")
    else:
        from src.gui_app import iniciar_aplicacion

        iniciar_aplicacion()


if __name__ == "__main__":
    main()
