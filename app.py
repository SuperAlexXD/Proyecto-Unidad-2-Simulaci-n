"""
app.py
======

Interfaz interactiva (Streamlit) para el simulador SPC / Six Sigma.

Permite:
- Ajustar escenarios (media objetivo, sigma, delta, k) desde la barra lateral.
- Ejecutar Monte Carlo (ARL) en vivo usando el motor LCG manual + Marsaglia/Poisson.
- Ver una animacion paso a paso de la carta X-bar (muestras cayendo una a una).
- Generar el reporte HTML estatico original (boton).

Ejecutar:
    streamlit run app.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Dict, List

# Asegura imports locales al ejecutar: `streamlit run app.py`
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from case_study import FillingCase
from control_charts import ControlChartFactory
from statistical_engine import (
    InverseTransformPoisson,
    MarsagliaPolarNormal,
    MonteCarloEngine,
    SimulationPublisher,
)


st.set_page_config(
    page_title="SPC Interactivo - Maquina de llenado",
    page_icon="??",
    layout="wide",
)

# ---------------------------- Utilidades ---------------------------------
def _fmt(value, digits=2, suffix=""):
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except Exception:
        return str(value)


@st.cache_data(show_spinner=False)
def compute_metrics(target: float, sigma: float, n: int, k: float, delta: float,
                    c_param: float, n_iterations: int, seed: int,
                    false_alarm_cost: float, defect_cost: float,
                    drift_rate_per_hour: float, lsl: float, usl: float,
                    production_per_hour: int, sampling_interval_min: float) -> Dict:
    """Calcula ARL/costos usando el motor manual (LCG) y cartas existentes.

    LSL/USL son límites de especificación ABSOLUTOS: no se recalculan con la
    media, de modo que p_defectuosa refleje la distancia real media-especificación.
    La producción y el intervalo de muestreo alimentan el modelo económico.
    """
    case = FillingCase(
        target=target,
        sigma=sigma,
        n=n,
        lsl=lsl,
        usl=usl,
        typical_delta=delta,
        k_classic=k,
        false_alarm_cost=false_alarm_cost,
        defect_cost=defect_cost,
        drift_rate_per_hour=drift_rate_per_hour,
        production_per_hour=int(production_per_hour),
        sampling_interval_min=float(sampling_interval_min),
    )
    chart = ControlChartFactory.create("XR", mu=target, sigma=sigma, n=n, k_sigma=k)

    def xr_factory(d: float) -> MarsagliaPolarNormal:
        # Generador NORMAL manual: LCG -> Marsaglia polar (rechazo S<1)
        return MarsagliaPolarNormal(
            mu=target + float(d) * sigma,
            sigma=sigma,
            seed=seed + 1000 + int(round(float(d) * 10)),
        )

    arl0_theory = float(chart.theoretical_arl(0.0))
    arl1_theory = float(chart.theoretical_arl(float(delta)))

    # Con limites muy holgados (sigma pequena y +-k*sigma grande) el ARL0
    # teorico puede ser de cientos de miles: simularlo exigiria decenas de
    # millones de subgrupos y congelaria la interfaz. Presupuestamos las filas
    # simuladas y, si el ARL esperado lo excede, usamos el valor teorico exacto.
    MC_ROW_BUDGET = 2_000_000
    max_arl_mc = max(200.0, min(1_000.0, MC_ROW_BUDGET / max(1, n_iterations)))

    def arl_sim_or_theory(d: float, theory: float) -> float:
        if theory > max_arl_mc:
            return theory
        generator = xr_factory(d)
        engine = MonteCarloEngine(
            n_iterations=n_iterations, seed=seed,
            publisher=SimulationPublisher(),
        )
        return float(np.mean(engine.simulate_arl(chart, generator)))

    arl0_sim = arl_sim_or_theory(0.0, arl0_theory)
    arl1_sim = (
        arl0_sim if float(delta) == 0.0
        else arl_sim_or_theory(float(delta), arl1_theory)
    )

    # Teoria (para comparacion) y modelo economico
    cost = case.cost_model(k=k, delta=float(delta))

    # Poisson (demostracion de que el generador manual Poisson sigue disponible)
    pois = InverseTransformPoisson(lam=c_param, seed=seed + 999)
    pois_sample = pois.generate(2000)

    return {
        "case": case,
        "chart": chart,
        "arl0_sim": arl0_sim,
        "arl1_sim": arl1_sim,
        "arl0_theory": float(arl0_theory),
        "arl1_theory": float(arl1_theory),
        "arl0_simulated": arl0_theory <= max_arl_mc,
        "arl1_simulated": (
            arl0_theory <= max_arl_mc if float(delta) == 0.0
            else arl1_theory <= max_arl_mc
        ),
        "alpha_sim": 1.0 / arl0_sim if arl0_sim > 0 else float("nan"),
        "power_sim": 1.0 / arl1_sim if arl1_sim > 0 else float("nan"),
        "cost": cost,
        "pois_mean": float(np.mean(pois_sample)),
        "pois_var": float(np.var(pois_sample)),
    }


def build_sequence(target: float, sigma: float, n: int, delta: float, seed: int,
                   phase1: int = 20, phase2: int = 30) -> Dict:
    """Genera una secuencia: 20 subgrupos en control + fase con fallo (delta)."""
    gen_ok = MarsagliaPolarNormal(mu=target, sigma=sigma, seed=seed)
    means1 = gen_ok.generate(phase1 * n).reshape(phase1, n).mean(axis=1)

    gen_shift = MarsagliaPolarNormal(mu=target + float(delta) * sigma, sigma=sigma, seed=seed + 7919)
    means2 = gen_shift.generate(phase2 * n).reshape(phase2, n).mean(axis=1)

    means = np.concatenate([means1, means2])
    labels = (["En control"] * phase1) + (["Fallo (delta)"] * phase2)
    return {
        "means": means,
        "labels": labels,
        "phase1": phase1,
        "phase2": phase2,
        "drift_index": phase1,  # indice (0-based) donde inicia el fallo
    }


def make_animated_chart(seq: Dict, target: float, sigma: float, n: int, k: float) -> go.Figure:
    """Figura Plotly con frames para animar la construccion de la carta X-bar."""
    means = seq["means"]
    drift_index = seq["drift_index"]
    x = list(range(1, len(means) + 1))

    limits = FillingCase(target=target, sigma=sigma, n=n).control_limits_ml(k)
    cl, ucl, lcl = limits["cl"], limits["ucl"], limits["lcl"]

    def point_color(i: int, y: float) -> str:
        out = y > ucl or y < lcl
        if out:
            return "#D93025"  # fuera de control
        return "#0B6E4F" if i < drift_index else "#E4572E"

    colors = [point_color(i, float(y)) for i, y in enumerate(means)]

    base = go.Figure(
        data=[
            go.Scatter(x=x[:1], y=means[:1], mode="lines+markers",
                       line=dict(color="#334155", width=2),
                       marker=dict(size=8, color=colors[:1], line=dict(width=1, color="#334155")),
                       name="Media del subgrupo"),
            go.Scatter(x=x, y=[cl] * len(x), mode="lines", name="CL",
                       line=dict(color="#64748B", width=1.5, dash="dash")),
            go.Scatter(x=x, y=[ucl] * len(x), mode="lines", name="UCL",
                       line=dict(color="#D93025", width=1.5, dash="dash")),
            go.Scatter(x=x, y=[lcl] * len(x), mode="lines", name="LCL",
                       line=dict(color="#D93025", width=1.5, dash="dash")),
        ],
        layout=go.Layout(
            title="Animacion: construccion de la carta X-bar (muestras una a una)",
            xaxis=dict(title="Subgrupo (muestra)", range=[0, len(x) + 1], gridcolor="#E6E8EB"),
            yaxis=dict(title="Nivel de llenado (ml)", gridcolor="#E6E8EB"),
            template="plotly_white",
            legend=dict(orientation="h", y=-0.2),
            margin=dict(l=60, r=30, t=60, b=80),
            shapes=[
                dict(type="rect", x0=0.5, x1=drift_index + 0.5, y0=0, y1=1, xref="x", yref="paper",
                     fillcolor="#0B6E4F", opacity=0.06, line_width=0),
                dict(type="rect", x0=drift_index + 0.5, x1=len(x) + 0.5, y0=0, y1=1, xref="x", yref="paper",
                     fillcolor="#E4572E", opacity=0.07, line_width=0),
                dict(type="line", x0=drift_index + 0.5, x1=drift_index + 0.5, y0=0, y1=1, xref="x", yref="paper",
                     line=dict(color="#B23A1C", width=2, dash="dot")),
            ],
            annotations=[
                dict(x=drift_index / 2 + 0.5, y=1.02, xref="x", yref="paper", showarrow=False,
                     text="Fase 1: bajo control (20 muestras)", font=dict(color="#0B6E4F")),
                dict(x=drift_index + (len(x) - drift_index) / 2 + 0.5, y=1.02, xref="x", yref="paper",
                     showarrow=False, text=f"Fase 2: fallo inyectado (delta={seq.get('delta_label','')})",
                     font=dict(color="#B23A1C")),
            ],
            updatemenus=[dict(
                type="buttons", showactive=False, y=1.15, x=0, xanchor="left",
                buttons=[
                    dict(label="Play", method="animate",
                         args=[None, {"frame": {"duration": 350, "redraw": True}, "fromcurrent": True}]),
                    dict(label="Pausa", method="animate",
                         args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                ]
            )],
        ),
        frames=[
            go.Frame(
                data=[
                    go.Scatter(x=x[:i], y=means[:i], mode="lines+markers",
                               line=dict(color="#334155", width=2),
                               marker=dict(size=8, color=colors[:i], line=dict(width=1, color="#334155"))),
                    go.Scatter(x=x, y=[cl] * len(x)),
                    go.Scatter(x=x, y=[ucl] * len(x)),
                    go.Scatter(x=x, y=[lcl] * len(x)),
                ],
                name=str(i)
            )
            for i in range(1, len(x) + 1)
        ],
    )
    return base


# ---------------------------- Sidebar ------------------------------------
st.sidebar.title("?? Escenario SPC")
st.sidebar.caption("Modifica los parametros y la simulacion se recalcula.")

target = st.sidebar.number_input("Media objetivo (mu, ml)", min_value=100.0, max_value=2000.0, value=500.0, step=1.0)
sigma = st.sidebar.number_input("Desviacion estandar (sigma, ml)", min_value=0.1, max_value=100.0, value=1.0, step=0.1)
n = st.sidebar.selectbox("Tamano de subgrupo (n)", options=[2,3,4,5,6,8,10], index=3)
delta = st.sidebar.slider("Desplazamiento del fallo (delta, en sigmas)", min_value=0.0, max_value=3.0, value=1.5, step=0.1)
k = st.sidebar.slider("Limite de control (?k?sigma)", min_value=1.5, max_value=6.0, value=3.0, step=0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("Operacion")
production_per_hour = st.sidebar.number_input(
    "Produccion (botellas/hora)",
    min_value=1000, max_value=50000, value=18000, step=500,
)

# Intervalo de muestreo con selector de unidad. Al cambiar de unidad se
# convierte el valor actual para no reinterpretar 2 h como 2 min.
if "sampling_unit" not in st.session_state:
    st.session_state["sampling_unit"] = "Minutos"
if "sampling_unit_prev" not in st.session_state:
    st.session_state["sampling_unit_prev"] = "Minutos"
if "sampling_value" not in st.session_state:
    st.session_state["sampling_value"] = 2.0


def _on_sampling_unit_change():
    new_unit = st.session_state["sampling_unit"]
    prev_unit = st.session_state.get("sampling_unit_prev", new_unit)
    if new_unit == prev_unit:
        return
    value = float(st.session_state.get("sampling_value", 2.0))
    if new_unit == "Horas":
        st.session_state["sampling_value"] = max(0.001, min(24.0, value / 60.0))
    else:
        st.session_state["sampling_value"] = max(0.1, min(1440.0, value * 60.0))
    st.session_state["sampling_unit_prev"] = new_unit


st.sidebar.radio(
    "Unidad del intervalo de muestreo",
    options=["Minutos", "Horas"],
    key="sampling_unit",
    on_change=_on_sampling_unit_change,
)
if st.session_state["sampling_unit"] == "Minutos":
    sampling_value = st.sidebar.number_input(
        "Intervalo de muestreo (minutos)",
        min_value=0.1, max_value=1440.0, step=0.1, key="sampling_value",
    )
    sampling_interval_min = float(sampling_value)
else:
    sampling_value = st.sidebar.number_input(
        "Intervalo de muestreo (horas)",
        min_value=0.001, max_value=24.0, step=0.01, key="sampling_value",
    )
    sampling_interval_min = float(sampling_value) * 60.0
st.sidebar.caption(
    f"Equivale a {60.0 / sampling_interval_min:g} subgrupos/hora."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Especificaciones (fijas)")
lsl = st.sidebar.number_input(
    "LSL - limite inferior (ml)",
    min_value=0.0, max_value=5000.0, value=494.0, step=1.0,
)
usl = st.sidebar.number_input(
    "USL - limite superior (ml)",
    min_value=0.0, max_value=5000.0, value=506.0, step=1.0,
)
if lsl >= usl:
    st.sidebar.error("LSL debe ser menor que USL.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Simulacion Monte Carlo")
iterations = st.sidebar.select_slider("Corridas por escenario (ARL)", options=[200, 500, 1000, 2000, 5000, 10000], value=1000)
seed = st.sidebar.number_input("Semilla (LCG manual)", min_value=1, max_value=2**31-1, value=2024, step=1)
c_param = st.sidebar.number_input("Parametro c (Poisson, demo)", min_value=1.0, max_value=100.0, value=10.0, step=1.0)

st.sidebar.markdown("---")
st.sidebar.subheader("Modelo economico")
false_alarm_cost = st.sidebar.number_input(
    "Costo de parada por falsa alarma ($/hora)",
    min_value=10.0, max_value=1000.0, value=150.0, step=10.0,
)
defect_cost = st.sidebar.number_input(
    "Costo de botella defectuosa ($/unidad)",
    min_value=0.5, max_value=20.0, value=2.50, step=0.25, format="%.2f",
)
drift_rate_per_hour = st.sidebar.number_input(
    "Tasa de descalibracion (eventos/hora)",
    min_value=0.0, max_value=5.0, value=0.25, step=0.01, format="%.2f",
)

st.sidebar.markdown("---")
run_anim = st.sidebar.button("? Reproducir animacion paso a paso")
speed = st.sidebar.slider("Velocidad animacion (seg/punto)", 0.05, 1.0, 0.25, 0.05)


# ---------------------------- Calculo principal ---------------------------
metrics = compute_metrics(
    target, sigma, n, k, delta, c_param, iterations, seed,
    false_alarm_cost, defect_cost, drift_rate_per_hour, lsl, usl,
    production_per_hour, sampling_interval_min,
)
case: FillingCase = metrics["case"]
cost = metrics["cost"]

st.title("?? Simulador SPC interactivo ? M?quina de llenado")
st.write(
    "Ajusta los par?metros en la barra lateral. Los resultados usan el **LCG manual** "
    "(Marsaglia para Normal, transformada inversa para Poisson) y Monte Carlo para el ARL."
)

m1, m2, m3, m4, m5 = st.columns(5)
arl0_tag = "sim" if metrics["arl0_simulated"] else "teorico"
arl1_tag = "sim" if metrics["arl1_simulated"] else "teorico"
m1.metric(f"ARL0 {arl0_tag} (δ=0)", _fmt(metrics["arl0_sim"], 1))
m2.metric(f"ARL1 {arl1_tag} (δ={delta:g})", _fmt(metrics["arl1_sim"], 2))
m3.metric("Costo total", f"$ {_fmt(cost['total_cost'], 2)}/h")
m4.metric("Falsas alarmas/h", _fmt(cost["false_alarms_per_hour"], 3))
m5.metric("Deteccion media (min)", _fmt(cost["detection_minutes"], 1))

if not metrics["arl0_simulated"] or not metrics["arl1_simulated"]:
    st.caption(
        "Con límites muy holgados el ARL esperado es enorme: para evitar "
        "bloquear la interfaz se muestra el valor teórico exacto en lugar de "
        "una simulación Monte Carlo (el costo económico es analítico)."
    )

with st.expander("Ver detalle (teoria, costos y Poisson manual)", expanded=False):
    d1, d2, d3, d4 = st.columns(4)
    d1.write(f"**ARL0 teorico:** {_fmt(metrics['arl0_theory'], 2)}")
    d2.write(f"**ARL1 teorico:** {_fmt(metrics['arl1_theory'], 2)}")
    d3.write(f"**UCL/LCL:** {_fmt(cost['lcl_ml'], 2)} a {_fmt(cost['ucl_ml'], 2)} ml")
    d4.write(f"**Poisson(c={c_param:g}) manual (n=2000):** media={_fmt(metrics['pois_mean'],3)}, var={_fmt(metrics['pois_var'],3)}")
    st.dataframe(pd.DataFrame([{
        "k (sigma)": k,
        "ARL0 sim": metrics["arl0_sim"],
        "ARL1 sim": metrics["arl1_sim"],
        "ARL0 teoria": metrics["arl0_theory"],
        "ARL1 teoria": metrics["arl1_theory"],
        "Costo falsas alarmas ($/h)": cost["false_alarm_cost"],
        "Costo defectuosas ($/h)": cost["defect_cost"],
        "Costo total ($/h)": cost["total_cost"],
        "P(defectuosa)": cost["p_defective"],
    }]), use_container_width=True)


# ---------------------------- Animacion -----------------------------------
st.subheader("Animacion de la Carta X-bar (paso a paso)")
st.caption("Primeras 20 muestras en control; desde la 21 se inyecta el desplazamiento ?. "
           "Usa Play en el grafico o el boton de la barra lateral para la secuencia en vivo.")

seq = build_sequence(target, sigma, n, delta, seed=int(seed) + 77, phase1=20, phase2=30)
seq["delta_label"] = f"{delta:g}?"

fig = make_animated_chart(seq, target, sigma, n, k)
st.plotly_chart(fig, use_container_width=True)

# Animacion "en vivo" controlada por Streamlit (muestras cayendo una a una)
live_placeholder = st.empty()
progress = st.empty()
status = st.empty()
if run_anim:
    means = seq["means"]
    x = list(range(1, len(means) + 1))
    limits = case.control_limits_ml(k)
    cl, ucl, lcl = limits["cl"], limits["ucl"], limits["lcl"]
    drift_index = seq["drift_index"]

    for i in range(1, len(means) + 1):
        colors = ["#D93025" if (means[j] > ucl or means[j] < lcl) else ("#0B6E4F" if j < drift_index else "#E4572E") for j in range(i)]
        f = go.Figure()
        f.add_trace(go.Scatter(x=x[:i], y=means[:i], mode="lines+markers",
                               line=dict(color="#334155", width=2),
                               marker=dict(size=9, color=colors),
                               name="Media del subgrupo"))
        f.add_hline(y=cl, line_dash="dash", line_color="#64748B", annotation_text="CL")
        f.add_hline(y=ucl, line_dash="dash", line_color="#D93025", annotation_text="UCL")
        f.add_hline(y=lcl, line_dash="dash", line_color="#D93025", annotation_text="LCL")
        f.add_vline(x=drift_index + 0.5, line_dash="dot", line_color="#B23A1C",
                    annotation_text="Inicio del fallo (muestra 21)")
        f.update_layout(template="plotly_white", height=420,
                        title=f"Muestra {i} / {len(means)}",
                        xaxis_title="Subgrupo", yaxis_title="Nivel de llenado (ml)",
                        xaxis=dict(range=[0, len(means) + 1]))
        live_placeholder.plotly_chart(f, use_container_width=True)
        progress.progress(i / len(means))
        if i <= drift_index:
            status.info(f"Muestra {i}: proceso bajo control (fase estable).")
        else:
            last = means[i-1]
            if last > ucl or last < lcl:
                status.error(f"Muestra {i}: FALLA detectada (punto fuera de limites). Valor={last:.2f} ml")
            else:
                status.warning(f"Muestra {i}: fallo inyectado (delta={delta:g}?), aun dentro de limites. Valor={last:.2f} ml")
        time.sleep(float(speed))
    status.success("Animacion completada.")


# ---------------------------- Reporte estatico ----------------------------
st.subheader("Reporte estatico (HTML)")
st.write("Genera el reporte formal original (HTML + CSV) usando el pipeline existente.")

colA, colB = st.columns([1, 2])
with colA:
    gen_report = st.button("📊 Generar Reporte Estático")
with colB:
    report_iters = st.number_input("Iteraciones para el reporte", min_value=200, max_value=20000, value=2000, step=100)

if gen_report:
    report_filename = "reporte_simulacion.html"
    report_path = os.path.join(_BASE_DIR, report_filename)

    # Borra el reporte anterior: si main.py falla, nunca se ofrece un HTML viejo.
    try:
        os.remove(report_path)
    except FileNotFoundError:
        pass

    # Pasa TODOS los valores actuales de la barra lateral al motor de simulacion.
    cmd = [
        sys.executable, os.path.join(_BASE_DIR, "main.py"),
        "--iterations", str(int(report_iters)),
        "--seed", str(int(seed)),
        "--media", str(float(target)),
        "--sigma", str(float(sigma)),
        "--n", str(int(n)),
        "--desplazamiento", str(float(delta)),
        "--k", str(float(k)),
        "--c", str(float(c_param)),
        "--costo_parada", str(float(false_alarm_cost)),
        "--costo_defectuosa", str(float(defect_cost)),
        "--tasa_descalibracion", str(float(drift_rate_per_hour)),
        "--lsl", str(float(lsl)),
        "--usl", str(float(usl)),
        "--produccion", str(int(production_per_hour)),
        "--tiempo_muestreo", str(float(sampling_interval_min)),
        "--output", report_filename,
    ]
    st.code(" ".join(cmd))
    with st.spinner("Generando reporte estatico (main.py)..."):
        # Ejecuta el pipeline original en el directorio del proyecto.
        # capture_output + text guardan stdout/stderr como str (no bytes ni None).
        proc = None
        try:
            proc = subprocess.run(
                cmd,
                cwd=_BASE_DIR,
                capture_output=True,
                text=True,
                encoding="utf-8",   # main.py escribe stdout/stderr en UTF-8
                errors="replace",
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            st.error("main.py excedio el tiempo limite de 600 s y fue detenido.")
        except Exception as exc:
            st.error(f"No se pudo ejecutar main.py: {exc}")

    if proc is not None:
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        if proc.returncode != 0:
            st.error(f"Error al generar el reporte (main.py termino con codigo {proc.returncode}).")
            st.subheader("Mensaje de error (stderr)")
            st.text(stderr[-4000:] if stderr else "(main.py no escribio nada en stderr)")
            if stdout:
                st.subheader("Salida estandar (stdout)")
                st.text(stdout[-4000:])
        else:
            st.success(
                f"Reporte generado con media={float(target):g} ml, sigma={float(sigma):g} ml, "
                f"especificacion [{float(lsl):g}, {float(usl):g}] ml y "
                f"desplazamiento={float(delta):g}. Operacion: {int(production_per_hour):,} botellas/h, "
                f"muestreo cada {float(sampling_interval_min):g} min "
                f"({60.0 / float(sampling_interval_min):g} subgrupos/h). "
                f"Costos: parada=${float(false_alarm_cost):g}, "
                f"defectuosa=${float(defect_cost):g}, descalibracion={float(drift_rate_per_hour):g}/h. "
                f"Archivo: {report_filename}"
            )

            # Confirma en pantalla que los parametros llegaron al motor.
            verification = next(
                (line.strip() for line in stdout.splitlines()
                 if "Simulaci" in line and "ejecutada con media=" in line),
                "",
            )
            if verification:
                st.code(verification, language="text")

            if stdout:
                st.text(stdout[-4000:])
            else:
                st.info("main.py termino correctamente, pero no imprimio nada en stdout.")

            if os.path.exists(report_path):
                with open(report_path, "rb") as f:
                    st.download_button(
                        f"Descargar {report_filename}",
                        data=f,
                        file_name=report_filename,
                        mime="text/html",
                        key=(
                            f"dl_report_{float(target):g}_{float(sigma):g}_{int(n)}_"
                            f"{float(delta):g}_{float(k):g}_{float(c_param):g}_"
                            f"{float(false_alarm_cost):g}_{float(defect_cost):g}_"
                            f"{float(drift_rate_per_hour):g}_{float(lsl):g}_{float(usl):g}_"
                            f"{int(production_per_hour)}_{float(sampling_interval_min):g}_"
                            f"{int(seed)}_{int(report_iters)}"
                        ),
                    )
            else:
                st.warning(f"No se encontro el archivo de salida esperado: {report_path}")

st.markdown("---")
st.caption("Motor: LCG manual (a=1664525, c=1013904223, m=2^32) + Marsaglia polar + transformada inversa de Poisson. Reporte estatico: main.py/report_generator.py.")
