"""
report_generator.py
===================

Capa de PRESENTACIÓN — Dashboard ejecutivo del caso "Máquina de llenado".

Genera figuras interactivas con Plotly y renderiza `reporte_simulacion.html`
con Jinja2. El enfoque es la TOMA DE DECISIONES: falsas alarmas vs. unidades
defectuosas, y el límite de control económicamente óptimo (±kσ).
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List

import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Environment, FileSystemLoader, select_autoescape
from plotly.subplots import make_subplots

# Paleta corporativa (dashboard)
PALETTE = {
    "fill": "#0B6E4F",        # verde proceso estable
    "fill_light": "#149A6D",
    "drift": "#E4572E",       # naranja descalibración / falsa alarma
    "drift_dark": "#B23A1C",
    "defect": "#1F6FEB",      # azul unidades defectuosas
    "classic": "#8B5CF6",     # violeta límite clásico
    "alarm": "#F59E0B",       # ámbar falsas alarmas
    "danger": "#D93025",
    "grid": "#E6E8EB",
    "text": "#1F2933",
}


def _round(value, digits=2):
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return value


class ReportGenerator:
    """Construye el dashboard HTML del caso de la llenadora."""

    def __init__(self, template_dir: str | None = None):
        if template_dir is None:
            template_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "templates"
            )
        self.template_dir = template_dir
        self.env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    # ==================================================================
    # Utilidades Plotly
    # ==================================================================
    @staticmethod
    def _figure_to_html(
        fig: go.Figure,
        include_js: bool = False,
    ) -> str:
        fig.update_layout(
            template="plotly_white",
            font=dict(family="Inter, Segoe UI, Arial", color=PALETTE["text"], size=13),
            height=625,
            margin=dict(l=70, r=40, t=110, b=190),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hoverlabel=dict(bgcolor="white"),
            legend=dict(
                orientation="h", x=0, xanchor="left",
                y=-0.18, yanchor="top",
            ),
        )
        return pio.to_html(
            fig,
            include_plotlyjs=include_js,
            full_html=False,
            config={"displayModeBar": True, "responsive": True},
        )

    # ==================================================================
    # Figura 1: Fase 1 estable vs Fase 2 descalibrada
    # ==================================================================
    def _case_episode_figure(self, episode: Dict, include_js: bool = False) -> str:
        means = episode["fill_mean"]
        drift = episode["drift_index"]
        x = episode["subgroup_index"]
        last_x = episode["phase1_len"] + episode["phase2_len"] - 1

        narrow, wide = episode["narrow"], episode["wide"]
        titles = [
            f"<b>Límites estrechos (±{narrow['k']:g}σ)</b><br>"
            f"Falsas alarmas (Fase 1): {narrow['false_alarms']}<br>"
            f"Señal en {narrow['delay_subgroups']} subgrupos",
            f"<b>Límites amplios (±{wide['k']:g}σ)</b><br>"
            f"Falsas alarmas (Fase 1): {wide['false_alarms']}<br>"
            f"Señal en {wide['delay_subgroups']} subgrupos "
            f"(≈{wide['delay_minutes']:.0f} min)",
        ]

        fig = make_subplots(
            rows=1, cols=2, shared_yaxes=True,
            subplot_titles=titles, horizontal_spacing=0.08,
        )
        for annotation in fig.layout.annotations:
            annotation.font = dict(size=10)

        for col, panel in enumerate((narrow, wide), start=1):
            show = (col == 1)
            # Sombreado de fases
            fig.add_vrect(
                x0=-0.5, x1=drift - 0.5, fillcolor=PALETTE["fill"],
                opacity=0.07, line_width=0, row=1, col=col,
            )
            fig.add_vrect(
                x0=drift - 0.5, x1=last_x + 0.5, fillcolor=PALETTE["drift"],
                opacity=0.09, line_width=0, row=1, col=col,
            )
            # Límites de control
            for name, val, color in (
                ("UCL", panel["ucl"], PALETTE["danger"]),
                ("LCL", panel["lcl"], PALETTE["danger"]),
                ("CL (objetivo)", episode["target"], "#64748B"),
            ):
                fig.add_trace(
                    go.Scatter(
                        x=[-0.5, last_x + 0.5], y=[val, val], mode="lines",
                        line=dict(color=color, width=1.4, dash="dash"),
                        name=name, showlegend=show, hoverinfo="skip",
                    ),
                    row=1, col=col,
                )
            # Serie de nivel de llenado
            fig.add_trace(
                go.Scatter(
                    x=x, y=means, mode="lines+markers",
                    line=dict(color="#334155", width=1.4),
                    marker=dict(size=4, color=PALETTE["fill"]),
                    name="Nivel de llenado (media del subgrupo, ml)",
                    showlegend=show,
                    hovertemplate="Subgrupo %{x}<br>Nivel %{y:.2f} ml<extra></extra>",
                ),
                row=1, col=col,
            )
            # Falsas alarmas (solo Fase 1)
            fa_idx = panel["false_alarm_indices"]
            if fa_idx:
                fig.add_trace(
                    go.Scatter(
                        x=fa_idx, y=[means[i] for i in fa_idx], mode="markers",
                        marker=dict(symbol="triangle-up", size=13,
                                    color=PALETTE["alarm"],
                                    line=dict(color=PALETTE["drift_dark"], width=1)),
                        name="Falsa alarma (parada innecesaria)", showlegend=show,
                        hovertemplate="FALSA ALARMA · subgrupo %{x}<br>%{y:.2f} ml<extra></extra>",
                    ),
                    row=1, col=col,
                )
            # Detección real del corrimiento
            di = panel["detection_index"]
            if di is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[di], y=[means[di]], mode="markers",
                        marker=dict(symbol="x", size=14, color=PALETTE["danger"],
                                    line=dict(width=3, color=PALETTE["danger"])),
                        name="Detección de la descalibración", showlegend=show,
                        hovertemplate="DETECCIÓN · subgrupo %{x}<br>%{y:.2f} ml<extra></extra>",
                    ),
                    row=1, col=col,
                )
            # Inicio de la descalibración
            fig.add_vline(
                x=drift - 0.5, line=dict(color=PALETTE["drift_dark"], width=2, dash="dot"),
                row=1, col=col,
            )

        fig.update_layout(
            title=(
                "Nivel de llenado (ml): Fase 1 estable → Fase 2 descalibrada "
                f"(δ = {episode['delta']:g}σ = {episode['delta_ml']:g} ml)"
            ),
            hovermode="x unified",
        )
        fig.update_xaxes(title_text="Subgrupo de llenado (uno cada 2 min)",
                         gridcolor=PALETTE["grid"], row=1, col=1)
        fig.update_xaxes(title_text=None, gridcolor=PALETTE["grid"], row=1, col=2)
        fig.update_yaxes(title_text="Nivel de llenado (media del subgrupo, ml)",
                         gridcolor=PALETTE["grid"], row=1, col=1)
        # Anotación de fases
        fig.add_annotation(
            x=(drift - 1) / 2, y=1.0, xref="x", yref="paper",
            text="FASE 1 · estable", showarrow=False,
            font=dict(color=PALETTE["fill"], size=12),
        )
        fig.add_annotation(
            x=(drift + last_x) / 2, y=1.0, xref="x", yref="paper",
            text="FASE 2 · descalibrada", showarrow=False,
            font=dict(color=PALETTE["drift_dark"], size=12),
        )
        return self._figure_to_html(fig, include_js=include_js)

    # ==================================================================
    # Figura 2: Curva del trade-off económico
    # ==================================================================
    def _cost_tradeoff_figure(self, sweep, optimum: Dict, case: Dict) -> str:
        k = sweep["k"]
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=k, y=sweep["false_alarm_cost"], mode="lines",
            name="Riesgo/costo de falsas alarmas (paradas)",
            line=dict(color=PALETTE["alarm"], width=2.5, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=k, y=sweep["defect_cost"], mode="lines",
            name="Riesgo de unidades defectuosas (costo)",
            line=dict(color=PALETTE["defect"], width=2.5, dash="dot"),
        ))
        fig.add_trace(go.Scatter(
            x=k, y=sweep["total_cost"], mode="lines",
            name="Costo total esperado",
            line=dict(color=PALETTE["fill"], width=4),
        ))
        fig.add_trace(go.Scatter(
            x=[optimum["k"]], y=[optimum["total_cost"]], mode="markers",
            name="Óptimo económico",
            marker=dict(symbol="star", size=20, color=PALETTE["drift"],
                        line=dict(color=PALETTE["drift_dark"], width=1)),
        ))
        fig.add_trace(go.Scatter(
            x=[case["k_classic"]],
            y=[sweep.loc[(sweep["k"] - case["k_classic"]).abs().idxmin(), "total_cost"]],
            mode="markers", name="Límite clásico ±3σ",
            marker=dict(symbol="circle-open", size=16, color=PALETTE["classic"],
                        line=dict(width=3)),
        ))

        fig.add_vline(
            x=optimum["k"], line=dict(color=PALETTE["drift"], width=2, dash="dash"),
        )
        fig.add_annotation(
            x=optimum["k"], y=optimum["total_cost"],
            text=f"Óptimo: ±{optimum['k']:.2f}σ<br>${optimum['total_cost']:.2f}/hora",
            showarrow=True, arrowhead=2, ax=45, ay=-45,
            bgcolor="white", bordercolor=PALETTE["drift"],
            font=dict(color=PALETTE["drift_dark"], size=12),
        )
        fig.update_layout(
            title=(
                "Diagnóstico y toma de decisiones: costo de falsas alarmas "
                "vs. riesgo de unidades defectuosas"
            ),
            xaxis_title="Límite de control del nivel de llenado (±kσ)",
            yaxis_title="Costo esperado (USD por hora)",
            hovermode="x unified",
        )
        fig.update_xaxes(gridcolor=PALETTE["grid"], range=[case["k_min"], case["k_max"]])
        fig.update_yaxes(gridcolor=PALETTE["grid"], rangemode="tozero")
        return self._figure_to_html(fig)

    # ==================================================================
    # Figura 3: ARL₀ y ARL₁ vs ±kσ
    # ==================================================================
    def _arl_vs_k_figure(self, sweep, optimum: Dict, case: Dict) -> str:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sweep["k"], y=sweep["arl0"], mode="lines",
            name="ARL₀ bajo → falsas alarmas frecuentes",
            line=dict(color=PALETTE["alarm"], width=3),
        ))
        fig.add_trace(go.Scatter(
            x=sweep["k"], y=sweep["arl1"], mode="lines",
            name="ARL₁ alto → detección lenta de la descalibración",
            line=dict(color=PALETTE["defect"], width=3),
        ))
        fig.add_vline(
            x=optimum["k"], line=dict(color=PALETTE["drift"], width=2, dash="dash"),
        )
        fig.add_annotation(
            x=optimum["k"], y=1.0, yref="paper",
            text=f"óptimo ±{optimum['k']:.2f}σ",
            showarrow=False, yshift=12,
            font=dict(color=PALETTE["drift_dark"], size=12),
        )
        fig.update_layout(
            title=(
                "Trade-off de sensibilidad: ARL₀ (falsas alarmas) "
                "vs. ARL₁ (detección de la descalibración)"
            ),
            xaxis_title="Límite de control del nivel de llenado (±kσ)",
            yaxis_title="ARL (subgrupos hasta señal, escala log)",
            hovermode="x unified",
        )
        fig.update_yaxes(type="log", gridcolor=PALETTE["grid"])
        fig.update_xaxes(gridcolor=PALETTE["grid"], range=[case["k_min"], case["k_max"]])
        return self._figure_to_html(fig)

    # ==================================================================
    # Figura 4: ARL de la carta X-R vs descalibración (Monte Carlo)
    # ==================================================================
    def _arl_delta_figure(self, xr: Dict, case: Dict) -> str:
        deltas = [s["delta"] for s in xr["scenarios"]]
        deltas_ml = [d * case["sigma"] for d in deltas]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=deltas, y=[s["arl_sim"] for s in xr["scenarios"]],
            mode="lines+markers", name="ARL simulado (Monte Carlo)",
            line=dict(color=PALETTE["fill"], width=3), marker=dict(size=10),
            customdata=[[m] for m in deltas_ml],
            hovertemplate="δ=%{x}σ · %{customdata[0]:.1f} ml<br>ARL=%{y:.1f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=deltas, y=[s["arl_theory"] for s in xr["scenarios"]],
            mode="lines", name="ARL teórico",
            line=dict(color=PALETTE["classic"], width=2, dash="dash"),
        ))
        fig.update_layout(
            title=(
                "Riesgo de unidades defectuosas: la descalibración dispara la "
                "señal en la carta X̄"
            ),
            xaxis_title=(
                f"Desplazamiento por descalibración δ (σ = {case['sigma']:g} ml)"
            ),
            yaxis_title="ARL (subgrupos hasta señal, escala log)",
            hovermode="x unified",
        )
        fig.update_yaxes(type="log", gridcolor=PALETTE["grid"])
        fig.update_xaxes(gridcolor=PALETTE["grid"])
        return self._figure_to_html(fig)

    # ==================================================================
    # Figuras de validación (anexo técnico)
    # ==================================================================
    def _normal_figure(self, gof: Dict) -> str:
        plot = gof["plot"]
        edges, counts = plot["hist_edges"], plot["hist_counts"]
        centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
        widths = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=centers, y=counts, width=widths, name="Datos generados",
            marker=dict(color="rgba(11,110,79,0.40)",
                        line=dict(color=PALETTE["fill"], width=0.5)),
        ))
        fig.add_trace(go.Scatter(
            x=plot["x_grid"], y=plot["pdf_grid"], mode="lines",
            name="Normal teórica", line=dict(color=PALETTE["drift"], width=3),
        ))
        fig.update_layout(
            title="Validación del generador Normal (Marsaglia)",
            xaxis_title="Nivel estandarizado z", yaxis_title="Densidad",
            bargap=0.02,
        )
        fig.update_xaxes(range=[-4.5, 4.5], gridcolor=PALETTE["grid"])
        fig.update_yaxes(gridcolor=PALETTE["grid"])
        return self._figure_to_html(fig)

    def _poisson_figure(self, gof: Dict) -> str:
        plot = gof["plot"]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=plot["k_values"], y=plot["obs_freq"], name="Datos generados",
            marker=dict(color="rgba(31,111,235,0.40)",
                        line=dict(color=PALETTE["defect"], width=0.5)),
        ))
        fig.add_trace(go.Scatter(
            x=plot["k_values"], y=plot["pmf"], mode="lines+markers",
            name="Poisson teórica", line=dict(color=PALETTE["drift"], width=3),
            marker=dict(size=6),
        ))
        fig.update_layout(
            title="Validación del generador Poisson (transformada inversa)",
            xaxis_title="Defectos por lote k", yaxis_title="Probabilidad",
            bargap=0.15,
        )
        fig.update_xaxes(gridcolor=PALETTE["grid"])
        fig.update_yaxes(gridcolor=PALETTE["grid"])
        return self._figure_to_html(fig)

    # ==================================================================
    # Preparación de filas para tablas
    # ==================================================================
    def _xr_rows(self, chart_result: Dict, case: Dict) -> List[Dict]:
        rows = []
        interval = case["sampling_interval_min"]
        s_per_hour = case["subgroups_per_hour"]
        sigma = case["sigma"]
        for s in chart_result["scenarios"]:
            is_base = abs(s["delta"]) < 1e-12
            rows.append({
                "delta": s["delta"],
                "delta_ml": _round(s["delta"] * sigma, 2),
                "is_base": is_base,
                "arl_sim": _round(s["arl_sim"], 2),
                "arl_theory": _round(s["arl_theory"], 2),
                "arl_std": _round(s["arl_std"], 2),
                "signal_minutes": _round(s["arl_sim"] * interval, 2),
                "error_label": "α (Tipo I)" if is_base else "β (Tipo II)",
                "error_pct": _round(
                    (s["alpha_sim"] if is_base else s["beta_sim"]) * 100.0, 3
                ),
                "power_pct": None if is_base else _round(s["power_sim"] * 100.0, 3),
                "false_alarms_hour": (
                    _round(s_per_hour / s["arl_sim"], 3) if is_base else None
                ),
            })
        return rows

    def _c_rows(self, chart_result: Dict) -> List[Dict]:
        rows = []
        for s in chart_result["scenarios"]:
            is_base = abs(s["delta"]) < 1e-12
            rows.append({
                "delta": s["delta"],
                "is_base": is_base,
                "arl_sim": _round(s["arl_sim"], 2),
                "arl_theory": _round(s["arl_theory"], 2),
                "error_label": "α (Tipo I)" if is_base else "β (Tipo II)",
                "error_pct": _round(
                    (s["alpha_sim"] if is_base else s["beta_sim"]) * 100.0, 3
                ),
                "power_pct": None if is_base else _round(s["power_sim"] * 100.0, 3),
            })
        return rows

    @staticmethod
    def _verdict_class(reject: bool) -> str:
        return "badge badge-fail" if reject else "badge badge-pass"

    @staticmethod
    def _tag_for_test(test: Dict) -> str:
        return "Rechazada" if test["reject"] else "No rechazada"

    # ==================================================================
    # Render principal
    # ==================================================================
    def generate(self, results: Dict, output_path: str) -> str:
        case = results["case"]
        episode = results["episode"]
        sweep = results["sweep"]
        optimum = results["optimum"]
        diagnosis = results["diagnosis"]
        xr = results["xr"]
        c = results["c"]
        gof_n = results["gof_normal"]
        gof_p = results["gof_poisson"]

        figures = {
            # Primera figura del documento: incrusta plotly.js (offline).
            "episode": self._case_episode_figure(episode, include_js=True),
            "cost": self._cost_tradeoff_figure(sweep, optimum, case),
            "arl_k": self._arl_vs_k_figure(sweep, optimum, case),
            "arl_delta": self._arl_delta_figure(xr, case),
            "gof_normal": self._normal_figure(gof_n),
            "gof_poisson": self._poisson_figure(gof_p),
        }

        xr_rows = self._xr_rows(xr, case)
        c_rows = self._c_rows(c)

        validation_ok = (
            not gof_n["chi_square"]["reject"]
            and not gof_n["ks"]["reject"]
            and not gof_p["chi_square"]["reject"]
            and not gof_p["ks"]["reject"]
        )

        narrow, classic = diagnosis["narrow"], diagnosis["classic"]
        wide = diagnosis["wide"]
        savings_vs_narrow = narrow["total_cost"] - optimum["total_cost"]

        kpis = {
            "k_opt": _round(optimum["k"], 2),
            "ucl_opt": _round(optimum["ucl_ml"], 2),
            "lcl_opt": _round(optimum["lcl_ml"], 2),
            "fa_hour_opt": _round(optimum["false_alarms_per_hour"], 3),
            "fa_shift_opt": _round(optimum["false_alarms_per_shift"], 2),
            "detect_min_opt": _round(optimum["detection_minutes"], 1),
            "cost_opt": _round(optimum["total_cost"], 2),
            "cost_narrow": _round(narrow["total_cost"], 2),
            "cost_classic": _round(classic["total_cost"], 2),
            "savings_narrow": _round(savings_vs_narrow, 2),
            "defective_per_drift_opt": _round(optimum["defective_per_drift"], 0),
        }

        conclusions = []
        conclusions.append(
            f"Con límites <strong>estrechos (±{case['k_narrow']:.1f}σ)</strong> el ARL₀ "
            f"cae a {narrow['arl0']:.0f} subgrupos y se producen "
            f"<strong>{narrow['false_alarms_per_hour']:.2f} falsas alarmas por hora</strong> "
            f"(≈ {narrow['false_alarms_per_shift']:.0f} por turno de 8 h): la línea se "
            f"detiene innecesariamente y el costo asciende a "
            f"<strong>${narrow['total_cost']:.0f}/h</strong>."
        )
        conclusions.append(
            f"Con límites <strong>amplios (±{case['k_wide']:.1f}σ)</strong> desaparecen las "
            f"falsas alarmas, pero el ARL₁ sube a {wide['arl1']:.1f} subgrupos "
            f"(<strong>{wide['detection_minutes']:.1f} min de detección</strong>): se "
            f"producen ≈ {wide['defective_per_drift']:.0f} botellas defectuosas por "
            f"descalibración y el costo sube a <strong>${wide['total_cost']:.0f}/h</strong>."
        )
        conclusions.append(
            f"El <strong>equilibrio económico</strong> está en ±{optimum['k']:.2f}σ "
            f"(X̄ entre {optimum['lcl_ml']:.1f} y {optimum['ucl_ml']:.1f} ml), con "
            f"{optimum['false_alarms_per_hour']:.2f} falsas alarmas/h y detección media "
            f"en {optimum['detection_minutes']:.1f} min. El costo mínimo es "
            f"<strong>${optimum['total_cost']:.2f}/h</strong>, frente a "
            f"${narrow['total_cost']:.2f}/h con ±{case['k_narrow']:.1f}σ "
            f"(ahorro ≈ ${savings_vs_narrow:.2f}/h)."
        )
        gap_classic = abs(optimum["k"] - case["k_classic"])
        if gap_classic <= 0.5:
            conclusions.append(
                f"El óptimo (±{optimum['k']:.2f}σ) está muy cerca del límite clásico ±3σ "
                f"(costo ${classic['total_cost']:.2f}/h), lo que valida la práctica "
                f"tradicional de Shewhart. Si el costo de una botella defectuosa sube, conviene "
                f"<strong>estrechar</strong> ligeramente los límites; si el costo de una parada "
                f"sube, conviene <strong>ampliarlos</strong>."
            )
        else:
            conclusions.append(
                f"El óptimo (±{optimum['k']:.2f}σ) se aleja del límite clásico ±3σ "
                f"(costo ${classic['total_cost']:.2f}/h): con σ = {case['sigma']:g} ml y una "
                f"especificación de ±{((case['usl'] - case['lsl']) / 2.0) / case['sigma']:g}σ, "
                f"el proceso es tan capaz que el riesgo de botellas defectuosas es "
                f"prácticamente nulo, por lo que conviene <strong>ampliar</strong> los límites "
                f"para eliminar falsas alarmas sin generar chatarra. Si el costo de una botella "
                f"defectuosa sube, conviene <strong>estrechar</strong> los límites; si el costo "
                f"de una parada sube, conviene <strong>ampliarlos</strong>."
            )

        config = dict(results["config"])
        config.setdefault("n_iterations_fmt", f"{config.get('n_iterations', 0):,}")
        config.setdefault("gof_samples_fmt", f"{config.get('gof_samples', 0):,}")
        # Metadatos del generador manual (materia de Simulacion)
        config.setdefault("prng_name", "LCG manual (congruencial lineal)")
        config.setdefault("lcg_a", 1664525)
        config.setdefault("lcg_c", 1013904223)
        config.setdefault("lcg_m", 2**32)

        context = {
            "config": config,
            "meta": {
                "title": "Máquina de llenado: el dilema de los límites de control",
                "subtitle": (
                    "Dashboard ejecutivo de SPC y Six Sigma — cuánto tightening tolera la "
                    "línea antes de que las falsas alarmas cuesten más que las botellas "
                    "defectuosas."
                ),
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "case": case,
            "episode": episode,
            "optimum": optimum,
            "diagnosis": diagnosis,
            "decision": results.get("decision", []),
            "kpis": kpis,
            "xr": xr,
            "c": c,
            "xr_rows": xr_rows,
            "c_rows": c_rows,
            "gof_normal": gof_n,
            "gof_poisson": gof_p,
            "figures": figures,
            "validation_ok": validation_ok,
            "conclusions": conclusions,
            "verdict_class": self._verdict_class,
            "tag_for_test": self._tag_for_test,
        }

        template = self.env.get_template("report.html")
        html = template.render(**context)

        # Guarda en la ruta indicada; si es relativa, se resuelve desde el directorio actual (cwd).
        if not os.path.isabs(output_path):
            output_path = os.path.join(os.getcwd(), output_path)
        output_path = os.path.abspath(output_path)
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(html)
        return output_path
