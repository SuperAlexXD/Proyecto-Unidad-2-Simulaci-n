"""
main.py
=======

Punto de entrada — Caso de estudio "Máquina de llenado".

Orquesta:
    1. Validación del motor (Chi-cuadrado 20 clases + Kolmogorov-Smirnov).
    2. Cartas X-R y C mediante el patrón Factory (±kσ configurable).
    3. Simulación Monte Carlo del ARL₀ y ARL₁ (descalibración δ).
    4. Caso de estudio: Fase 1 estable + Fase 2 descalibrada.
    5. Modelo económico: costo de falsas alarmas vs. unidades defectuosas.
    6. Barrido ±kσ para hallar el límite económicamente óptimo.
    7. Exportación de CSV (pandas), dashboard HTML (Plotly + Jinja2) y README.md.

Uso:
    python main.py                        # menú interactivo de escenarios
    python main.py --iterations 10000 --seed 2024 --output reporte_simulacion.html
    python main.py --media 750 --sigma 1.0 --desplazamiento 2.0 --n 5 --k 3.0
    python main.py --media 750 --lsl 744 --usl 756      # especificación explícita
    python main.py --produccion 30000 --tiempo_muestreo 5
    python main.py --costo_parada 250 --costo_defectuosa 4.5 --tasa_descalibracion 0.4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import math
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

import pandas as pd

# Consolas de Windows (cp1252) no soportan glifos como δ; forzamos UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # pragma: no cover
    pass

from case_study import FillingCase
from control_charts import ControlChartFactory
from readme_generator import generate_readme
from report_generator import ReportGenerator
from statistical_engine import (
    ConsoleObserver,
    GoodnessOfFitTester,
    InverseTransformPoisson,
    MarsagliaPolarNormal,
    MonteCarloEngine,
    SimulationPublisher,
)

# Directorio de trabajo actual: los resultados se guardan donde se ejecuta el programa.
BASE_DIR = os.getcwd()
DEFAULT_CONFIG = {
    "n_iterations": 10_000,
    "seed": 2024,
    "gof_samples": 10_000,
    "deltas": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
    "c_param": 10.0,
    # Parámetros del proceso (sobrescribibles por CLI).
    # Escenario por defecto: Six Sigma real (especificación ±6σ con σ = 1 ml).
    "target": 500.0,
    "sigma": 1.0,
    "n": 5,
    "delta": 1.5,
    "k": 3.0,
    # Parámetros económicos (sobrescribibles por CLI).
    "false_alarm_cost": 150.0,
    "defect_cost": 2.5,
    "drift_rate_per_hour": 0.25,
    # Operación (sobrescribibles por CLI).
    "production_per_hour": 18_000,
    "sampling_interval_min": 2.0,
    # Especificaciones ABSOLUTAS del producto (no dependen de la media).
    "lsl": 494.0,
    "usl": 506.0,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caso de estudio: máquina de llenado (ARL X-R/C + costo óptimo)."
    )
    parser.add_argument("--iterations", type=int, default=DEFAULT_CONFIG["n_iterations"],
                        help="Corridas Monte Carlo por escenario (default: 10000).")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"],
                        help="Semilla global de reproducibilidad.")
    parser.add_argument("--media", type=float, default=DEFAULT_CONFIG["target"],
                        help="Media objetivo de llenado en ml (default: 500).")
    parser.add_argument("--sigma", type=float, default=DEFAULT_CONFIG["sigma"],
                        help="Desviación estándar individual en ml (default: 1 = Six Sigma).")
    parser.add_argument("--n", type=int, default=DEFAULT_CONFIG["n"],
                        help="Tamaño de subgrupo (default: 5).")
    parser.add_argument("--desplazamiento", type=float, default=DEFAULT_CONFIG["delta"],
                        help="Desplazamiento del fallo delta, en unidades de sigma (default: 1.5).")
    parser.add_argument("--k", type=float, default=DEFAULT_CONFIG["k"],
                        help="Multiplicador de los límites de control ±k·sigma (default: 3).")
    parser.add_argument("--c", dest="c_param", type=float, default=DEFAULT_CONFIG["c_param"],
                        help="Parámetro c de la carta C / Poisson (default: 10).")
    parser.add_argument("--costo_parada", type=float,
                        default=DEFAULT_CONFIG["false_alarm_cost"],
                        help="Costo de parada por falsa alarma en $ (default: 150).")
    parser.add_argument("--costo_defectuosa", type=float,
                        default=DEFAULT_CONFIG["defect_cost"],
                        help="Costo de una botella defectuosa en $ (default: 2.5).")
    parser.add_argument("--tasa_descalibracion", type=float,
                        default=DEFAULT_CONFIG["drift_rate_per_hour"],
                        help="Tasa de descalibración en eventos/hora (default: 0.25).")
    parser.add_argument("--produccion", type=int,
                        default=DEFAULT_CONFIG["production_per_hour"],
                        help="Producción en botellas/hora (default: 18000).")
    parser.add_argument("--tiempo_muestreo", type=float,
                        default=DEFAULT_CONFIG["sampling_interval_min"],
                        help="Intervalo de muestreo en MINUTOS (default: 2.0). "
                             "Los subgrupos/hora se calculan como 60 / tiempo_muestreo.")
    parser.add_argument("--lsl", type=float, default=DEFAULT_CONFIG["lsl"],
                        help="Límite inferior de especificación ABSOLUTO en ml (default: 494).")
    parser.add_argument("--usl", type=float, default=DEFAULT_CONFIG["usl"],
                        help="Límite superior de especificación ABSOLUTO en ml (default: 506).")
    parser.add_argument("--output", type=str, default="reporte_simulacion.html",
                        help="Nombre/ruta del dashboard HTML de salida.")
    args = parser.parse_args(argv)

    # Validaciones tempranas: evitan reportes sin sentido (sigma <= 0, etc.).
    if args.media <= 0:
        parser.error("--media debe ser mayor que 0.")
    if args.sigma <= 0:
        parser.error("--sigma debe ser mayor que 0.")
    if args.n < 2:
        parser.error("--n debe ser al menos 2.")
    if args.desplazamiento < 0:
        parser.error("--desplazamiento no puede ser negativo.")
    if args.k <= 0:
        parser.error("--k debe ser mayor que 0.")
    if args.c_param <= 0:
        parser.error("--c debe ser mayor que 0.")
    if args.costo_parada < 0:
        parser.error("--costo_parada no puede ser negativo.")
    if args.costo_defectuosa < 0:
        parser.error("--costo_defectuosa no puede ser negativo.")
    if args.tasa_descalibracion < 0:
        parser.error("--tasa_descalibracion no puede ser negativa.")
    if args.lsl >= args.usl:
        parser.error("--lsl debe ser menor que --usl.")
    if args.produccion <= 0:
        parser.error("--produccion debe ser mayor que 0.")
    if args.tiempo_muestreo <= 0:
        parser.error("--tiempo_muestreo debe ser mayor que 0 (minutos).")
    return args


def build_generator_factories(config: Dict, case: FillingCase):
    """Fábricas de generadores (Strategy) para cada escritorio δ."""
    seed = config["seed"]
    c_param = config["c_param"]

    def xr_factory(delta: float) -> MarsagliaPolarNormal:
        # La media del llenado se desplaza δ·σ (σ = 1 ml, Six Sigma).
        return MarsagliaPolarNormal(
            mu=case.target + float(delta) * case.sigma,
            sigma=case.sigma,
            seed=seed + 1000 + int(round(delta * 10)),
        )

    def c_factory(delta: float) -> InverseTransformPoisson:
        lam = c_param + float(delta) * math.sqrt(c_param)
        return InverseTransformPoisson(
            lam=float(lam), seed=seed + 2000 + int(round(delta * 10))
        )

    return xr_factory, c_factory


def augment_with_theory(scenarios: List[Dict], chart) -> None:
    """Añade valores teóricos y tasas de error a cada escenario simulado."""
    for scenario in scenarios:
        delta = scenario["delta"]
        scenario["arl_theory"] = chart.theoretical_arl(delta)
        scenario["power_theory"] = chart.theoretical_power(delta)
        scenario["beta_theory"] = chart.theoretical_beta(delta)
        scenario["alpha_theory"] = chart.theoretical_alpha()
        scenario["alpha_sim"] = scenario["power_sim"] if delta == 0.0 else None


def build_summary_dataframe(xr_scenarios: List[Dict],
                            c_scenarios: List[Dict]) -> pd.DataFrame:
    records = []
    for chart_name, scenarios in (("X-R", xr_scenarios), ("C", c_scenarios)):
        for s in scenarios:
            is_base = s["delta"] == 0.0
            records.append({
                "carta": chart_name,
                "delta_sigma": s["delta"],
                "arl_sim": round(s["arl_sim"], 4),
                "arl_theory": round(s["arl_theory"], 4),
                "arl_std": round(s["arl_std"], 4),
                "alpha_sim": round(s["alpha_sim"], 6) if is_base else None,
                "beta_sim": None if is_base else round(s["beta_sim"], 6),
                "power_sim": None if is_base else round(s["power_sim"], 6),
                "power_theory": round(s["power_theory"], 6),
            })
    return pd.DataFrame.from_records(records)


def build_case_dict(case: FillingCase) -> Dict:
    return {
        "target": case.target,
        "sigma": case.sigma,
        "n": case.n,
        "lsl": case.lsl,
        "usl": case.usl,
        "production_per_hour": case.production_per_hour,
        "production_per_hour_fmt": f"{case.production_per_hour:,}",
        "sampling_interval_min": case.sampling_interval_min,
        "subgroups_per_hour": case.subgroups_per_hour,
        "sigma_xbar": case.sigma_xbar,
        "cp": case.cp,
        "false_alarm_cost": case.false_alarm_cost,
        "defect_cost": case.defect_cost,
        "drift_rate_per_hour": case.drift_rate_per_hour,
        "typical_delta": case.typical_delta,
        "k_narrow": case.k_narrow,
        "k_classic": case.k_classic,
        "k_wide": case.k_wide,
        "k_min": 1.5,
        "k_max": 6.0,
    }


def main(argv: Optional[List[str]] = None) -> Dict:
    args = parse_args(argv)

    config = dict(DEFAULT_CONFIG)
    config["n_iterations"] = int(args.iterations)
    config["seed"] = int(args.seed)
    config["c_param"] = float(args.c_param)

    # El desplazamiento elegido debe estar entre los escenarios del reporte.
    delta = float(args.desplazamiento)
    config["deltas"] = sorted(
        set([0.0] + [float(d) for d in config["deltas"]] + [delta])
    )
    config["n_iterations_fmt"] = f"{config['n_iterations']:,}"
    config["gof_samples_fmt"] = f"{config['gof_samples']:,}"

    # Especificaciones absolutas: NO se derivan de media ± 3σ. Así, al mover la
    # media, p_defectuosa evalúa la distancia real a LSL/USL y el costo reacciona.
    sigma = float(args.sigma)
    lsl = float(args.lsl)
    usl = float(args.usl)

    case = FillingCase(
        target=float(args.media),
        sigma=sigma,
        n=int(args.n),
        lsl=lsl,
        usl=usl,
        typical_delta=delta,
        k_classic=float(args.k),
        false_alarm_cost=float(args.costo_parada),
        defect_cost=float(args.costo_defectuosa),
        drift_rate_per_hour=float(args.tasa_descalibracion),
        production_per_hour=int(args.produccion),
        sampling_interval_min=float(args.tiempo_muestreo),
    )

    # Verificación visible en proc.stdout (Streamlit): confirma que los
    # parámetros enviados desde la interfaz llegaron al motor.
    print(f"Simulación ejecutada con media={case.target:g} ml, "
          f"sigma={case.sigma:g} ml, desplazamiento={case.typical_delta:g} sigma, "
          f"n={case.n}, k={case.k_classic:g}, c={config['c_param']:g}, "
          f"costo_parada={case.false_alarm_cost:g}, "
          f"costo_defectuosa={case.defect_cost:g}, "
          f"tasa_descalibracion={case.drift_rate_per_hour:g}, "
          f"produccion={case.production_per_hour}, "
          f"tiempo_muestreo={case.sampling_interval_min:g} min "
          f"({case.subgroups_per_hour:g} subgrupos/h), "
          f"seed={config['seed']}, iterations={config['n_iterations']}")

    print("=" * 74)
    print("  CASO DE ESTUDIO: MÁQUINA DE LLENADO  ·  SPC / SIX SIGMA")
    print("=" * 74)
    print(f"  Objetivo de llenado : {case.target:.0f} ml"
          f"  |  Especificación: [{case.lsl:.0f}, {case.usl:.0f}] ml"
          f"  (σ = {case.sigma:g} ml, n = {case.n})")
    print(f"  Producción          : {case.production_per_hour:,} botellas/hora")
    print(f"  Muestreo            : 1 subgrupo cada {case.sampling_interval_min:g} min"
          f"  ->  {case.subgroups_per_hour:g} subgrupos/hora")
    print(f"  Corridas Monte Carlo: {config['n_iterations_fmt']} por escenario")
    print(f"  Desplazamientos δ   : {config['deltas']}")
    print("  Modelo: Monte Carlo; ARL = longitud media de corrida hasta una senal.")
    print(f"  PRNG base: LCG MANUAL (X_{{n+1}}=(a*X_n+c) mod m), semilla {config['seed']}.")
    print("  Parametros LCG: a=1664525, c=1013904223, m=2^32 (sin numpy.random/random).")
    print(
        f"  X-R: X ~ N(mu_delta, sigma^2), mu_delta = objetivo + delta*sigma "
        f"(sigma={case.sigma:g} ml, n={case.n}); Marsaglia polar (rechazo S<1) alimentado por LCG."
    )
    print(
        f"  C: C ~ Poisson(lambda_delta), lambda_delta = c + delta*sqrt(c) "
        f"(c={config['c_param']:g}); transformada inversa alimentada por LCG."
    )
    print("-" * 74)

    # ------------------------------------------------------------------
    # 1) Validación del motor
    # ------------------------------------------------------------------
    print("\n[1/5] Validando generadores (Chi-cuadrado + K-S)...")
    normal_generator = MarsagliaPolarNormal(mu=0.0, sigma=1.0, seed=config["seed"] + 1)
    normal_sample = normal_generator.generate(config["gof_samples"])
    gof_normal = GoodnessOfFitTester.validate_normal(normal_sample, n_classes=20)

    poisson_generator = InverseTransformPoisson(lam=config["c_param"],
                                                seed=config["seed"] + 2)
    poisson_sample = poisson_generator.generate(config["gof_samples"])
    gof_poisson = GoodnessOfFitTester.validate_poisson(
        poisson_sample, lam=config["c_param"], n_classes=20
    )
    print(
        f"  Normal  -> Chi2 p={gof_normal['chi_square']['p_value']:.4f} | "
        f"KS p={gof_normal['ks']['p_value']:.4f}"
    )
    print(
        f"  Poisson -> Chi2 p={gof_poisson['chi_square']['p_value']:.4f} | "
        f"KS p={gof_poisson['ks']['p_value']:.4f}"
    )

    # ------------------------------------------------------------------
    # 2) Cartas de control (Factory)
    # ------------------------------------------------------------------
    print("\n[2/5] Construyendo cartas de control (Factory, ±3σ clásico)...")
    xbar_chart = ControlChartFactory.create(
        "XR", mu=case.target, sigma=case.sigma, n=case.n, k_sigma=case.k_classic
    )
    c_chart = ControlChartFactory.create("C", c=config["c_param"])
    print(f"  Carta X-R (n={xbar_chart.n}) · Carta C (c={c_chart.c:g})")

    # ------------------------------------------------------------------
    # 3) Simulación Monte Carlo
    # ------------------------------------------------------------------
    print("\n[3/5] Simulación Monte Carlo del ARL...")
    publisher = SimulationPublisher()
    publisher.subscribe(ConsoleObserver())
    engine = MonteCarloEngine(
        n_iterations=config["n_iterations"], seed=config["seed"], publisher=publisher
    )
    xr_factory, c_factory = build_generator_factories(config, case)

    xr_scenarios = engine.run_scenarios(
        xbar_chart, xr_factory, config["deltas"], "Carta X-R (llenado)"
    )
    c_scenarios = engine.run_scenarios(
        c_chart, c_factory, config["deltas"], "Carta C (defectos)"
    )
    augment_with_theory(xr_scenarios, xbar_chart)
    augment_with_theory(c_scenarios, c_chart)

    # ------------------------------------------------------------------
    # 4) Caso de estudio + análisis económico
    # ------------------------------------------------------------------
    print("\n[4/5] Analizando el caso de la llenadora y el costo óptimo...")
    episode_seed = case.find_episode_seed()
    episode = case.build_episode(episode_seed)
    sweep = case.sweep(k_min=1.5, k_max=6.0, n_points=91)
    optimum = case.optimum(sweep)
    diagnosis = {
        "narrow": case.cost_model(case.k_narrow),
        "classic": case.cost_model(case.k_classic),
        "wide": case.cost_model(case.k_wide),
    }
    decision_rows = case.decision_table(
        [case.k_narrow, 2.5, case.k_classic, case.k_wide], optimum["k"]
    )
    print(
        f"  Óptimo económico: ±{optimum['k']:.2f}σ  ->  "
        f"${optimum['total_cost']:.2f}/hora  |  "
        f"ARL0={optimum['arl0']:.0f}, {optimum['false_alarms_per_hour']:.2f} "
        f"falsas alarmas/h, detección {optimum['detection_minutes']:.1f} min"
    )
    print(
        f"  Comparación: ±{case.k_narrow:.1f}σ = ${diagnosis['narrow']['total_cost']:.0f}/h"
        f"  |  ±3σ = ${diagnosis['classic']['total_cost']:.0f}/h"
        f"  |  ±{case.k_wide:.1f}σ = ${diagnosis['wide']['total_cost']:.0f}/h"
    )

    # ------------------------------------------------------------------
    # 5) CSV + dashboard HTML
    # ------------------------------------------------------------------
    print("\n[5/5] Exportando CSV y generando dashboard HTML + README...")
    summary_df = build_summary_dataframe(xr_scenarios, c_scenarios)
    summary_df.to_csv(os.path.join(BASE_DIR, "resultados_arl.csv"),
                      index=False, encoding="utf-8")
    sweep.to_csv(os.path.join(BASE_DIR, "barrido_costos.csv"),
                 index=False, encoding="utf-8")
    pd.DataFrame(decision_rows).to_csv(
        os.path.join(BASE_DIR, "tabla_decision.csv"), index=False, encoding="utf-8"
    )
    print("  CSV: resultados_arl.csv · barrido_costos.csv · tabla_decision.csv")

    results = {
        "config": config,
        "case": build_case_dict(case),
        "episode": episode,
        "sweep": sweep,
        "optimum": optimum,
        "diagnosis": diagnosis,
        "decision": decision_rows,
        "gof_normal": gof_normal,
        "gof_poisson": gof_poisson,
        "xr": {
            "name": "X-R",
            "limits": xbar_chart.control_limits(),
            "scenarios": xr_scenarios,
        },
        "c": {
            "name": "C",
            "limits": c_chart.control_limits(),
            "scenarios": c_scenarios,
        },
    }

    output_path = os.path.join(BASE_DIR, args.output)
    report_path = ReportGenerator().generate(results, output_path)
    print(f"  Dashboard HTML: {report_path}")

    readme_path = generate_readme(os.path.join(BASE_DIR, "README.md"), results)
    print(f"  README: {readme_path}")

    print("\n" + "=" * 74)
    print("  RECOMENDACIÓN DEL INGENIERO")
    print("=" * 74)
    print(
        f"  Usar límites de control ±{optimum['k']:.2f}σ "
        f"(X̄ entre {optimum['lcl_ml']:.1f} y {optimum['ucl_ml']:.1f} ml).\n"
        f"  Equilibra {optimum['false_alarms_per_hour']:.2f} falsas alarmas/hora con una\n"
        f"  detección media de {optimum['detection_minutes']:.1f} min, por un costo\n"
        f"  esperado de ${optimum['total_cost']:.2f}/hora."
    )
    print("=" * 74)
    print(
        f"  Parámetros aplicados: media={case.target:g}, sigma={case.sigma:g}, "
        f"delta={case.typical_delta:g}, n={case.n}, k={case.k_classic:g}, "
        f"costo_parada={case.false_alarm_cost:g}, "
        f"costo_defectuosa={case.defect_cost:g}, "
        f"tasa_descalibracion={case.drift_rate_per_hour:g}, "
        f"produccion={case.production_per_hour}, "
        f"tiempo_muestreo={case.sampling_interval_min:g} min "
        f"({case.subgroups_per_hour:g} subgrupos/h), "
        f"seed={config['seed']}, iteraciones={config['n_iterations']}"
    )
    print("  Proceso completado con éxito.")
    print("=" * 74)
    return results


# ----------------------------------------------------------------------
# Menú interactivo de escenarios (solo cuando no se pasan argumentos CLI)
# ----------------------------------------------------------------------
# Máquina base: proceso Six Sigma real (media=500, especificación ±6, σ=1.0).
# Lo que varía entre escenarios son las condiciones de planta.
_BASE_SCENARIO: Dict = {
    "media": 500.0,
    "sigma": 1.0,
    "n": 5,
    "k": 3.0,
    "lsl": 494.0,   # 500 - 6
    "usl": 506.0,   # 500 + 6
    "costo_defectuosa": 2.5,
    "tasa_descalibracion": 0.25,
    "iterations": 2_000,  # corridas por escenario: rápido para consola
    "seed": 2024,
}

SCENARIOS: Dict[str, Dict] = {
    "1": {
        **_BASE_SCENARIO,
        "title": "Mejor Caso (Six Sigma Ideal)",
        "description": "Línea rápida con muestreo frecuente y fallo leve.",
        "produccion": 18_000,
        "tiempo_muestreo": 2.0,
        "costo_parada": 150.0,
        "delta": 1.0,
        "output": "reporte_mejor_caso.html",
    },
    "2": {
        **_BASE_SCENARIO,
        "title": "Caso Promedio (Six Sigma Estándar)",
        "description": "Línea con muestreo más lento y fallo moderado.",
        "produccion": 18_000,
        "tiempo_muestreo": 30.0,
        "costo_parada": 300.0,
        "delta": 2.0,
        "output": "reporte_caso_promedio.html",
    },
    "3": {
        **_BASE_SCENARIO,
        "title": "Peor Caso (Six Sigma bajo condiciones críticas)",
        "description": "Línea masiva, muestreo lento y fallo catastrófico.",
        "produccion": 50_000,
        "tiempo_muestreo": 60.0,
        "costo_parada": 1000.0,
        "delta": 3.0,
        "output": "reporte_peor_caso.html",
    },
}


def scenario_to_argv(scenario: Dict) -> List[str]:
    """Traduce un escenario a los mismos flags que acepta argparse (CLI)."""
    return [
        "--media", str(scenario["media"]),
        "--sigma", str(scenario["sigma"]),
        "--n", str(scenario["n"]),
        "--desplazamiento", str(scenario["delta"]),
        "--k", str(scenario["k"]),
        "--lsl", str(scenario["lsl"]),
        "--usl", str(scenario["usl"]),
        "--costo_parada", str(scenario["costo_parada"]),
        "--costo_defectuosa", str(scenario["costo_defectuosa"]),
        "--tasa_descalibracion", str(scenario["tasa_descalibracion"]),
        "--produccion", str(scenario["produccion"]),
        "--tiempo_muestreo", str(scenario["tiempo_muestreo"]),
        "--iterations", str(scenario["iterations"]),
        "--seed", str(scenario["seed"]),
        "--output", str(scenario["output"]),
    ]


def open_report(report_path: str) -> None:
    """Abre el reporte HTML en el navegador/sistema por defecto."""
    try:
        if os.name == "nt":
            os.startfile(report_path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", report_path], check=False)
        else:
            subprocess.run(["xdg-open", report_path], check=False)
    except Exception as exc:
        print(f"  No se pudo abrir el HTML automáticamente: {exc}")
        print(f"  Ábralo manualmente: {report_path}")


def run_scenario(choice: str) -> None:
    """Ejecuta el escenario elegido y genera su reporte HTML."""
    scenario = SCENARIOS[choice]
    argv = scenario_to_argv(scenario)

    print()
    print(f"  Ejecutando: {scenario['title']}")
    print(f"  {scenario['description']}")
    print(
        f"  Parámetros: producción={scenario['produccion']:,} bot/h, "
        f"muestreo cada {scenario['tiempo_muestreo']:g} min, "
        f"costo parada=${scenario['costo_parada']:g}, "
        f"δ={scenario['delta']:g}σ"
    )
    print("  Generando simulación, espere por favor...")

    captured = io.StringIO()
    try:
        # El pipeline imprime detalle técnico; en modo menú lo silenciamos
        # y mostramos un resumen claro al final.
        with contextlib.redirect_stdout(captured):
            results = main(argv)
    except Exception:
        # Si algo falla, mostramos el log capturado para poder diagnosticar.
        print(captured.getvalue())
        raise

    case = results["case"]
    optimum = results["optimum"]
    report_path = os.path.join(BASE_DIR, scenario["output"])

    print()
    print("=" * 74)
    print(f"  ESCENARIO GENERADO: {choice}. {scenario['title']}")
    print(f"  Máquina base: media={case['target']:g} ml, σ={case['sigma']:g} ml, "
          f"especificación [{case['lsl']:g}, {case['usl']:g}] ml")
    print(
        f"  Condiciones: producción={case['production_per_hour']:,} bot/h, "
        f"muestreo cada {case['sampling_interval_min']:g} min, "
        f"costo parada=${case['false_alarm_cost']:g}, "
        f"fallo inyectado δ={scenario['delta']:g}σ"
    )
    print(
        f"  Resultado: Cp={case['cp']:.2f} · límite óptimo ±{optimum['k']:.2f}σ · "
        f"costo esperado ${optimum['total_cost']:.2f}/h"
    )
    print(f"  Reporte HTML: {report_path}")
    print("=" * 74)
    print("  Abriendo reporte HTML...")
    open_report(report_path)


def launch_streamlit() -> None:
    """Abre la interfaz interactiva (app.py) con Streamlit."""
    app_path = os.path.join(BASE_DIR, "app.py")
    if not os.path.exists(app_path):
        print(f"  No se encontró app.py en {BASE_DIR}.")
        return

    print("\n  Abriendo interfaz interactiva de Streamlit...")
    print("  (Ctrl+C para detener el servidor de Streamlit)")
    try:
        completed = subprocess.run(["streamlit", "run", "app.py"], cwd=BASE_DIR)
    except FileNotFoundError:
        completed = None
    if completed is None or completed.returncode != 0:
        print(
            "  No se pudo iniciar Streamlit. Verifique la instalación: "
            "pip install streamlit"
        )


def interactive_menu() -> None:
    print()
    print("Bienvenido al Simulador SPC & Six Sigma (Máquina Base: σ=1.0)")
    print("Por favor, elija un escenario de simulación:")
    print("1. Mejor Caso (Six Sigma Ideal)")
    print("2. Caso Promedio (Six Sigma Estándar)")
    print("3. Peor Caso (Six Sigma bajo condiciones críticas)")
    print("4. Elegir datos de ejecución manualmente (Abrir interfaz interactiva)")

    while True:
        try:
            choice = input("\nOpción [1-4]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Operación cancelada.")
            return

        if choice == "4":
            launch_streamlit()
            return
        if choice in SCENARIOS:
            run_scenario(choice)
            return
        print("  Opción no válida. Ingrese 1, 2, 3 o 4.")


if __name__ == "__main__":
    # Con argumentos (p. ej. desde Streamlit) se respeta el modo CLI.
    # Sin argumentos se despliega el menú interactivo de escenarios.
    if len(sys.argv) > 1:
        main()
    else:
        interactive_menu()
