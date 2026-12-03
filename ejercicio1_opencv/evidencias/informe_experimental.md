# Informe Experimental — INSPECTOR LAB

## 1. Entorno de Ejecución Registrado
- **Python:** 3.15.2
- **Sistema:** Windows 11
- **OpenCV:** 5.1.0
- **NumPy:** 2.5.5
- **Pandas:** 3.1.2

## 2. Tabla Comparativa de Configuraciones (48 casos evaluados)

| Configuración | Estados evaluados | Aciertos | Errores | Porcentaje de precisión (%) |
| --- | --- | --- | --- | --- |
| Configuración A | 48 | 40 | 8 | 83.33 |
| Configuración B | 48 | 47 | 1 | 97.92 |

### Desglose por Categoría de Captura

| Configuración | Categoría | Aciertos | Evaluados | Precisión (%) |
| --- | --- | --- | --- | --- |
| Configuración A | Frontal | 16 | 16 | 100.0 |
| Configuración A | Iluminacion | 11 | 16 | 68.75 |
| Configuración A | Oblicua | 13 | 16 | 81.25 |
| Configuración B | Frontal | 16 | 16 | 100.0 |
| Configuración B | Iluminacion | 15 | 16 | 93.75 |
| Configuración B | Oblicua | 16 | 16 | 100.0 |

## 3. Informe de Dos Casos Difíciles

### Caso difícil: `img_12_iluminacion.png`
- **Aciertos Configuración A:** 2/4
- **Aciertos Configuración B:** 4/4

| Puesto | Esperado | Config. A | Config. B |
|---|---|---|---|
| P01 | LIBRE | SIN SEÑAL (ERROR) | LIBRE (OK) |
| P02 | LIBRE | LIBRE (OK) | LIBRE (OK) |
| P03 | MANTENIMIENTO | LIBRE (ERROR) | MANTENIMIENTO (OK) |
| P04 | OCUPADO | OCUPADO (OK) | OCUPADO (OK) |

**Análisis técnico (Caso 1):** Las condiciones extremas de iluminación (baja luminosidad o gradiente lateral con cambio de temperatura de color) degradan severamente los canales V y H en la Configuración A, provocando omisiones (`SIN SEÑAL` falso) o confusión cromática entre amarillo y verde. La Configuración B compensa el balance cromático y normaliza la luminancia local mediante CLAHE en espacio LAB antes de segmentar.

### Caso difícil: `img_11_iluminacion.png`
- **Aciertos Configuración A:** 4/4
- **Aciertos Configuración B:** 3/4

| Puesto | Esperado | Config. A | Config. B |
|---|---|---|---|
| P01 | MANTENIMIENTO | MANTENIMIENTO (OK) | SIN SEÑAL (ERROR) |
| P02 | LIBRE | LIBRE (OK) | LIBRE (OK) |
| P03 | SIN SEÑAL | SIN SEÑAL (OK) | SIN SEÑAL (OK) |
| P04 | OCUPADO | OCUPADO (OK) | OCUPADO (OK) |

**Análisis técnico (Caso 2):** Cuando coinciden sombras diagonales densas (~22% de reflectancia aparente) o escorzos oblicuos marcados, el umbral de saturación/luminancia y la división rígida de zonas sufren caídas locales. Mientras la homografía de la Configuración B alinea geométricamente los cuatro puestos P01–P04 y sus filtros morfológicos preservan la forma rectangular, las sombras muy profundas en tonos amarillos siguen representando el límite operativo más exigente para la segmentación por color.

## 4. Conclusión sobre la Configuración Más Conveniente

A partir de los resultados experimentales reales obtenidos sobre las 12 fotografías (48 puestos evaluados), la **Configuración B** resulta la más conveniente para la inspección visual automatizada del laboratorio:

- **Configuración A** obtuvo **40/48 aciertos (83.33%)**, funcionando adecuadamente en capturas frontales bien iluminadas pero fallando ante perspectivas oblicuas y cambios lumínicos.
- **Configuración B** obtuvo **47/48 aciertos (97.92%)**, demostrando alta estabilidad geométrica mediante rectificación homográfica, compensación lumínica por balance de blancos y CLAHE, y depuración espacial mediante morfología y validación de área y forma.
