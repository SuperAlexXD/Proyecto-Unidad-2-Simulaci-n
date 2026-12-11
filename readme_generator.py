"""
readme_generator.py
===================

Capa de PRESENTACIÓN — Generación automática del README.md del proyecto.

Documenta el "Sistema de Simulación y Optimización de Cartas de Control para
Six Sigma" y sincroniza la sección de resultados con la última ejecución
(óptimo ±kσ, ARL₀/ARL₁, costo esperado y riesgo de unidades defectuosas).

Nota: `main.py` regenera README.md en cada ejecución. Por eso el manual de
instalación y uso vive aquí (fuente única de verdad) y no solo en el .md.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

PROJECT_NAME = (
    "Sistema de Simulación y Optimización de Cartas de Control para Six Sigma"
)


def _num(value, pattern: str = "{:.2f}", fallback: str = "—") -> str:
    """Formatea un valor numérico de forma segura para el README."""
    try:
        return pattern.format(float(value))
    except (TypeError, ValueError):
        return fallback


def _build_readme(results: Optional[Dict]) -> str:
    results = results or {}
    opt = results.get("optimum") or {}
    case = results.get("case") or {}
    config = results.get("config") or {}

    target = _num(case.get("target"), "{:.0f}", "500")
    sigma = _num(case.get("sigma"), "{:g}", "1")
    n = case.get("n", 5) or 5
    production = case.get("production_per_hour_fmt") or _num(
        case.get("production_per_hour"), "{:,.0f}", "18,000"
    )
    sampling = _num(case.get("sampling_interval_min"), "{:g}", "2")
    subgrupos_hora = _num(case.get("subgroups_per_hour"), "{:g}", "30")

    k_opt = _num(opt.get("k"), "{:.2f}", "4.83")
    lcl = _num(opt.get("lcl_ml"), "{:.1f}", "497.8")
    ucl = _num(opt.get("ucl_ml"), "{:.1f}", "502.2")
    arl0 = _num(opt.get("arl0"), "{:.0f}", "714269")
    arl1 = _num(opt.get("arl1"), "{:.2f}", "14.15")
    fa_hour = _num(opt.get("false_alarms_per_hour"), "{:.3f}", "0.000")
    detect = _num(opt.get("detection_minutes"), "{:.1f}", "28.3")
    risk = _num(opt.get("defective_per_drift"), "{:.0f}", "0")
    cost = _num(opt.get("total_cost"), "{:.2f}", "0.02")

    iterations = config.get("n_iterations_fmt") or _num(
        config.get("n_iterations"), "{:,.0f}", "10,000"
    )
    seed = config.get("seed", "2024")

    return f"""# {PROJECT_NAME}

**SPC · Simulación Monte Carlo de ARL · Optimización económica del límite ±kσ**

Dashboard ejecutivo para evaluar el *trade-off* entre **falsas alarmas** y **detección tardía de fallos** en una máquina de llenado, bajo el marco de Six Sigma / SPC.

---

## 🚀 Inicio rápido

```bash
# 1) Clonar el repositorio
git clone https://github.com/<USUARIO>/<REPOSITORIO>.git
cd spc_simulator

# 2) Crear y activar el entorno virtual
python -m venv .venv
# Windows PowerShell:  .\\.venv\\Scripts\\Activate.ps1
# macOS / Linux:       source .venv/bin/activate

# 3) Instalar dependencias
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4) Ejecutar el menú de consola
python main.py
```

Para abrir la interfaz interactiva:

```bash
streamlit run app.py
```

---

## 📌 Descripción breve del proyecto

Este sistema simula **cartas de control X-R y C** usando un **generador LCG implementado a mano** (requisito de Simulación), valida los generadores de
variables aleatorias con pruebas **Chi-cuadrado y Kolmogorov-Smirnov**, estima el
**ARL (Average Run Length)** mediante **Monte Carlo** y traduce los resultados
estadísticos a **decisiones económicas de planta**.

El objetivo es resolver un problema clásico de SPC: **elegir los límites de
control que minimizan el costo total esperado**. Límites demasiado estrechos
producen falsas alarmas y paradas innecesarias; límites demasiado amplios dejan
pasar una descalibración y generan unidades defectuosas.

### 🏭 El caso de la máquina de llenado

Una llenadora opera con un objetivo de **{target} ml** (σ = {sigma} ml,
subgrupos de n = {n}, producción de {production} botellas/hora y un muestreo
cada {sampling} min, es decir {subgrupos_hora} subgrupos/hora). Por desgaste, la
media del **nivel de llenado (ml)** se desplaza lentamente
(**desplazamiento por descalibración δ**).

- **Fase 1 — proceso estable:** la carta debe permanecer en control.
- **Fase 2 — máquina descalibrada:** la media se corre y la carta debe detectarlo.
- **El trade-off:** los límites estrechos detectan rápido (ARL₁ bajo) pero
  disparan las **falsas alarmas** (ARL₀ bajo). Los límites amplios eliminan las
  falsas alarmas, pero elevan el **riesgo de unidades defectuosas** (ARL₁ alto).

El sistema recorre los límites **±kσ**, calcula el costo de cada escenario y
sugiere el **punto óptimo económico**.

### 📈 Resultado de la última ejecución

| Indicador | Resultado |
| :--- | :--- |
| Límite de control óptimo | **±{k_opt}σ** |
| Límites de la media X̄ | **{lcl} – {ucl} ml** |
| ARL₀ (subgrupos entre falsas alarmas) | **{arl0}** |
| Falsas alarmas esperadas | **{fa_hour} / hora** |
| ARL₁ ante δ = 1.5σ | **{arl1} subgrupos** |
| Tiempo medio de detección | **{detect} min** |
| Riesgo de unidades defectuosas | **{risk} botellas / descalibración** |
| Costo total esperado | **$ {cost} / hora** |

> Los valores se recalculan automáticamente en cada ejecución
> ({iterations} corridas Monte Carlo por escenario, semilla **{seed}**).

---

## 🧩 Requisitos previos

| Requisito | Versión / nota |
|---|---|
| Python | **3.10 o superior** (probado en 3.12, Windows) |
| pip | Incluido con Python |
| Git | Opcional, solo para clonar el repositorio |
| Navegador | Chrome / Edge / Firefox para abrir el HTML |
| SO | Windows, macOS o Linux |

> No se requieren variables de entorno ni servicios externos.

---

## ⚙️ Instalación paso a paso

### 1) Clonar el proyecto

```bash
git clone https://github.com/<USUARIO>/<REPOSITORIO>.git
cd spc_simulator
```

Si no usas Git, descarga el ZIP del repositorio y descomprímelo.

### 2) Crear el entorno virtual

```bash
python -m venv .venv
```

### 3) Activar el entorno virtual

```powershell
# Windows PowerShell
.\\.venv\\Scripts\\Activate.ps1
```

```bat
:: Windows CMD
.\\.venv\\Scripts\\activate.bat
```

```bash
# macOS / Linux
source .venv/bin/activate
```

### 4) Instalar dependencias

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5) Verificar la instalación

```bash
python -c "import numpy, scipy, pandas, jinja2, plotly, streamlit; print('Dependencias OK')"
```

Si ese comando imprime `Dependencias OK`, el entorno está listo.

### Librerías necesarias

| Librería | Uso en el proyecto |
| :--- | :--- |
| **numpy** | Cálculo numérico y simulación vectorizada. |
| **scipy** | Distribuciones, pruebas Chi-cuadrado y Kolmogorov-Smirnov. |
| **pandas** | Tablas de resultados, barrido de costos y exportación CSV. |
| **plotly** | Figuras interactivas del dashboard ejecutivo. |
| **jinja2** | Renderizado de la plantilla HTML. |
| **streamlit** | Interfaz interactiva (escenarios + animación). |

> `requirements.txt` no fija versiones estrictas: pip instalará versiones
> compatibles con tu Python. La librería `markdown` **no es necesaria**: este
> README se genera directamente como texto Markdown desde `readme_generator.py`.

---

## ▶️ Cómo ejecutar

### Opción A — Menú de consola (recomendado)

```bash
python main.py
```

Aparece un menú con cuatro opciones:

| Opción | Acción |
| :--- | :--- |
| `1` | Mejor Caso (Six Sigma Ideal) → genera `reporte_mejor_caso.html`. |
| `2` | Caso Promedio (Six Sigma Estándar) → genera `reporte_caso_promedio.html`. |
| `3` | Peor Caso (condiciones críticas) → genera `reporte_peor_caso.html`. |
| `4` | Abrir la interfaz interactiva de Streamlit (equivale a `streamlit run app.py`). |

El menú usa corridas rápidas (2 000 Monte Carlo) y, al terminar, intenta abrir
el dashboard en el navegador.

### Opción B — Interfaz interactiva (Streamlit)

```bash
streamlit run app.py
```

Se abre automáticamente `http://localhost:8501`. Desde la barra lateral puedes
cambiar **media objetivo**, **sigma**, **delta (δ)**, **±kσ**, **producción**,
**intervalo de muestreo**, **LSL/USL** y **costos**. La simulación Monte Carlo
(LCG manual) se recalcula y muestra ARL/costos. Incluye una **animación** de la
carta X̄ (20 muestras en control y luego se inyecta el fallo) y un botón
**"Generar Reporte Estático"** que ejecuta el pipeline original.

Para detener el servidor: `Ctrl+C` en la terminal.

### Opción C — Ejecución directa por CLI

```bash
# Valores por defecto (10 000 corridas Monte Carlo)
python main.py --iterations 10000 --seed 2024 --output reporte_simulacion.html

# Prueba rápida (pocas iteraciones)
python main.py --iterations 500 --seed 2024 --output reporte_simulacion.html

# Personalizar el proceso
python main.py --media 750 --sigma 1.0 --desplazamiento 2.0 --n 5 --k 3.0

# Especificación explícita y parámetros económicos
python main.py --lsl 744 --usl 756 --produccion 30000 --tiempo_muestreo 5
python main.py --costo_parada 250 --costo_defectuosa 4.5 --tasa_descalibracion 0.4

# Ver todas las opciones
python main.py --help
```

> `main.py` sin argumentos muestra el menú interactivo. Al pasar argumentos
> (por ejemplo desde `app.py` o la CLI), el menú se omite y se usa `argparse`.

### Verificación rápida después de instalar

```bash
python main.py --iterations 500 --seed 2024 --output reporte_simulacion.html
```

Debe imprimir los 5 pasos del pipeline y terminar con
`Proceso completado con éxito.` Además genera el dashboard, los CSV y
actualiza este README.

---

## 📤 Archivos generados (no se suben al repositorio)

Estos archivos se regeneran en cada ejecución y están incluidos en `.gitignore`:

| Archivo | Contenido | ¿Se versiona? |
| :--- | :--- | :--- |
| `reporte_simulacion.html` | Dashboard ejecutivo autocontenido. | No |
| `reporte_mejor_caso.html` / `reporte_caso_promedio.html` / `reporte_peor_caso.html` | Dashboards de los escenarios del menú. | No |
| `resultados_arl.csv` | ARL simulado/teórico por carta y δ. | No |
| `barrido_costos.csv` | Costo vs. ±kσ. | No |
| `tabla_decision.csv` | Comparación de límites candidatos. | No |
| `README.md` | Documentación (se regenera, pero **sí se versiona**). | Sí |

---

## 🗂️ Estructura del proyecto

```text
spc_simulator/
├── app.py                   # Interfaz interactiva Streamlit
├── main.py                  # Punto de entrada de consola / CLI
├── case_study.py            # Modelo de dominio: llenadora, ARL y modelo económico
├── statistical_engine.py    # Generadores (Strategy), GOF y motor Monte Carlo
├── control_charts.py        # Cartas X-R y C (Factory) con límites ±kσ configurables
├── report_generator.py      # Vista: figuras Plotly + render Jinja2 del dashboard
├── readme_generator.py      # Generación automática de este README.md
├── templates/
│   └── report.html          # Plantilla del dashboard ejecutivo
├── requirements.txt         # Dependencias del proyecto
├── .env.example             # Plantilla de variables de entorno (sin secretos)
├── .gitignore               # Exclusiones de Git
├── .python-version          # Versión sugerida de Python
└── README.md                # Documentación (generada automáticamente)
```

| Archivo | Responsabilidad |
| :--- | :--- |
| `app.py` | Interfaz interactiva: escenarios, animación de la carta y reporte estático. |
| `main.py` | Punto de entrada; coordina todo el flujo y exporta resultados. |
| `case_study.py` | Define la máquina de llenado, el ARL y el modelo de costos. |
| `statistical_engine.py` | Generadores normal/Poisson, pruebas GOF y motor Monte Carlo. |
| `control_charts.py` | Implementa las cartas X-R y C y su fábrica de creación. |
| `report_generator.py` | Construye las figuras y renderiza el dashboard HTML. |
| `readme_generator.py` | Genera este documento a partir de los resultados. |
| `templates/report.html` | Estructura y estilos del dashboard ejecutivo. |

---

## 🔐 Variables de entorno necesarias

No se requieren variables de entorno para ejecutar el proyecto. Si agregas
integraciones propias, usa `.env.example` como plantilla y **nunca** versiones
un archivo `.env` con secretos reales (ya está ignorado por Git).

---

## 👁️ Cómo visualizar los resultados

Abre el archivo `reporte_simulacion.html` en tu navegador:

```powershell
# Windows (PowerShell)
Start-Process .\\reporte_simulacion.html
```

```bash
# macOS
open reporte_simulacion.html

# Linux
xdg-open reporte_simulacion.html
```

También puedes hacer **doble clic** sobre el archivo. El dashboard es
**autocontenido**: Plotly.js se incrusta en el HTML, por lo que **no requiere
conexión a internet**.

### Secciones del dashboard

| Sección | Contenido |
| :--- | :--- |
| **Resumen ejecutivo** | KPIs de límite óptimo, falsas alarmas, detección, costo y riesgo. |
| **El caso** | Parámetros técnicos y económicos de la llenadora. |
| **Diagnóstico visual** | Fase 1 estable vs. Fase 2 descalibrada, con dos juegos de límites. |
| **Tres estrategias** | Límites estrechos, equilibrio recomendado y límites amplios. |
| **Diagnóstico y Toma de Decisiones** | Trade-off costo/ARL y punto óptimo ±kσ. |
| **Resultados Monte Carlo** | ARL vs. δ y tabla de validación estadística. |
| **Conclusiones** | Lectura ejecutiva para la toma de decisiones. |
| **Anexo técnico** | Pruebas GOF, histogramas y arquitectura del motor. |

---

## 🏛️ Arquitectura y patrones de diseño

El proyecto mantiene una separación estricta de responsabilidades, inspirada en
**MVC** y en patrones de diseño clásicos:

| Patrón | Dónde se aplica | Propósito |
| :--- | :--- | :--- |
| **Strategy** | `statistical_engine.py` | Intercambiar generadores (`MarsagliaPolarNormal`, `InverseTransformPoisson`) sin tocar el motor. |
| **Factory** | `control_charts.py` | Crear cartas X-R o C con límites ±kσ desde una clave. |
| **Observer** | `SimulationPublisher` / `ConsoleObserver` | Notificar el avance de cada escenario Monte Carlo. |
| **MVC** | `case_study.py` · `report_generator.py` + `templates/` · `main.py` | Separar dominio, presentación y orquestación. |

---

## 🛠️ Problemas comunes / troubleshooting

| Problema | Causa probable | Solución |
|---|---|---|
| `python` no se reconoce | Python no está en PATH | Instalar Python 3.10+ y marcar "Add Python to PATH". |
| `Activate.ps1` bloqueado | Política de ejecución de PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| `ModuleNotFoundError: streamlit` | Entorno virtual no activado o dependencias incompletas | Activar `.venv` y ejecutar `pip install -r requirements.txt`. |
| `streamlit` no se reconoce | Streamlit no instalado | `pip install -r requirements.txt` o `pip install streamlit`. |
| Error instalando dependencias | pip/setuptools desactualizados | `python -m pip install --upgrade pip setuptools wheel`. |
| Ejecución lenta | Muchas iteraciones Monte Carlo | Usar `--iterations 500` para pruebas rápidas. |
| El puerto 8501 está ocupado | Otra instancia de Streamlit activa | `streamlit run app.py --server.port 8502`. |

---

## 🧠 Metodología (resumen)

- **Generación normal:** método polar de Marsaglia.
- **Generación Poisson:** transformada inversa (inversión de la CDF).
- **Validación:** Chi-cuadrado con 20 clases y Kolmogorov-Smirnov al 5%.
- **ARL:** simulación Monte Carlo de {iterations} corridas por escenario.
- **ARL₀:** subgrupos esperados entre falsas alarmas (proceso estable).
- **ARL₁:** subgrupos esperados hasta detectar un corrimiento δ.
- **Modelo económico:**

```text
Costo/h = (subgrupos_hora / ARL₀) · costo_parada
        + tasa_descalibración · p_defectuosa · producción · (ARL₁ / subgrupos_hora) · costo_defectuosa
```

El barrido de **±kσ** permite ubicar el mínimo de esa función: el **punto óptimo
de los límites de control**.

---

## 🤝 Créditos y contexto

Este sistema fue diseñado como herramienta docente y de apoyo a la decisión para
evaluar el **equilibrio (trade-off) entre falsas alarmas y detección de fallos**
bajo el marco de **Six Sigma** y el **Control Estadístico de Procesos (SPC)**. Se
inspira en el diseño económico de cartas de control de Shewhart y en la práctica
de mejora continua **DMAIC**.

- **Marco:** Six Sigma · SPC · DMAIC.
- **Enfoque:** diseño económico de cartas de control.
- **Caso:** máquina de llenado con descalibración de la media.
- **Salida:** dashboard ejecutivo interactivo y autocontenido.

> **Nota académica:** los parámetros de costo y producción son ilustrativos y
> pueden ajustarse en `case_study.py` (clase `FillingCase`) para adaptar el
> análisis a una planta real.

*Documento generado automáticamente por `readme_generator.py`.*
"""


def generate_readme(output_path: str, results: Optional[Dict] = None) -> str:
    """Genera el README.md en `output_path` y devuelve la ruta absoluta."""
    content = _build_readme(results)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return output_path
