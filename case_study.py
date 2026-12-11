"""
case_study.py
=============

Capa de DOMINIO del caso de estudio REAL: "La máquina de llenado".

Historia
--------
Una llenadora opera con un objetivo de 500 ml y una desviación estándar de
1 ml (especificación ±6σ: Six Sigma). Por desgaste/descalibración, la media
del llenado se desplaza. Si el
corrimiento no se detecta, se producen unidades fuera de especificación.
Si la carta de control es demasiado sensible, se generan falsas alarmas que
detienen la línea innecesariamente.

Este módulo traduce la estadística a decisiones de planta:

  * Fase 1 (proceso estable) y Fase 2 (máquina descalibrada).
  * ARL₀ / ARL₁ en función del multiplicador de límites ±kσ.
  * Modelo económico: costo de falsas alarmas (paradas) vs. costo de
    unidades defectuosas.
  * Barrido de k para encontrar el límite económicamente óptimo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from statistical_engine import MarsagliaPolarNormal


@dataclass
class FillingCase:
    """Parámetros técnicos y económicos de la llenadora."""

    # Proceso
    target: float = 500.0              # objetivo de llenado (ml)
    sigma: float = 1.0                 # Six Sigma: especificación ±6σ (ml)
    n: int = 5                         # tamaño de subgrupo
    lsl: float = 494.0                 # límite inferior de especificación (ml)
    usl: float = 506.0                 # límite superior de especificación (ml)

    # Planta
    production_per_hour: int = 18_000  # botellas/hora
    sampling_interval_min: float = 2.0 # un subgrupo cada 2 minutos
    false_alarm_cost: float = 150.0    # costo de una parada por falsa alarma ($)
    defect_cost: float = 2.5           # costo de una botella defectuosa ($)
    drift_rate_per_hour: float = 0.25  # descalibraciones esperadas por hora

    # Escenario de descalibración típico (en unidades de σ)
    typical_delta: float = 1.5         # 1.5σ = 1.5 ml

    # Multiplicadores de límites para el diagnóstico visual
    k_narrow: float = 2.0
    k_classic: float = 3.0
    k_wide: float = 4.0

    # ------------------------------------------------------------------
    # Propiedades del proceso
    # ------------------------------------------------------------------
    @property
    def subgroups_per_hour(self) -> float:
        return 60.0 / self.sampling_interval_min

    @property
    def sigma_xbar(self) -> float:
        """Desviación estándar de la media del subgrupo (ml)."""
        return self.sigma / math.sqrt(self.n)

    @property
    def cp(self) -> float:
        """Capacidad potencial del proceso (Cp)."""
        return (self.usl - self.lsl) / (6.0 * self.sigma)

    def control_limits_ml(self, k: float) -> Dict[str, float]:
        return {
            "cl": self.target,
            "ucl": self.target + k * self.sigma_xbar,
            "lcl": self.target - k * self.sigma_xbar,
        }

    # ------------------------------------------------------------------
    # Estadística: ARL y defectuosos
    # ------------------------------------------------------------------
    def p_defective(self, delta: float) -> float:
        """Fracción de botellas fuera de especificación con corrimiento δσ."""
        mu = self.target + delta * self.sigma
        return float(
            stats.norm.cdf(self.lsl, mu, self.sigma)
            + stats.norm.sf(self.usl, mu, self.sigma)
        )

    def arl0(self, k: float) -> float:
        """ARL₀ de la carta X̄ con límites ±kσ (proceso estable)."""
        p = 2.0 * stats.norm.sf(k)
        return float(1.0 / p) if p > 0 else float("inf")

    def arl1(self, k: float, delta: Optional[float] = None) -> float:
        """ARL₁ de la carta X̄ ante un corrimiento δσ."""
        delta = self.typical_delta if delta is None else delta
        z = delta * math.sqrt(self.n)
        power = stats.norm.sf(k - z) + stats.norm.cdf(-k - z)
        return float(1.0 / power) if power > 0 else float("inf")

    # ------------------------------------------------------------------
    # Modelo económico
    # ------------------------------------------------------------------
    def cost_model(self, k: float, delta: Optional[float] = None) -> Dict:
        """
        Costo esperado por hora para límites ±kσ.

        Costo/h = costo de falsas alarmas + costo de unidades defectuosas
        """
        delta = self.typical_delta if delta is None else delta
        arl0 = self.arl0(k)
        arl1 = self.arl1(k, delta)

        false_alarms_per_hour = self.subgroups_per_hour / arl0
        false_alarm_cost = false_alarms_per_hour * self.false_alarm_cost

        p_def = self.p_defective(delta)
        detection_hours = arl1 / self.subgroups_per_hour
        defective_per_drift = p_def * self.production_per_hour * detection_hours
        defect_cost = (
            self.drift_rate_per_hour * defective_per_drift * self.defect_cost
        )

        limits = self.control_limits_ml(k)
        return {
            "k": float(k),
            "ucl_ml": limits["ucl"],
            "lcl_ml": limits["lcl"],
            "arl0": arl0,
            "arl1": arl1,
            "false_alarms_per_hour": false_alarms_per_hour,
            "false_alarms_per_shift": false_alarms_per_hour * 8.0,
            "false_alarm_cost": false_alarm_cost,
            "detection_minutes": detection_hours * 60.0,
            "p_defective": p_def,
            "defective_per_drift": defective_per_drift,
            "defect_cost": defect_cost,
            "total_cost": false_alarm_cost + defect_cost,
        }

    def sweep(self, k_min: float = 1.5, k_max: float = 6.0,
              n_points: int = 91, delta: Optional[float] = None) -> pd.DataFrame:
        """Barrido de k para construir la curva del trade-off económico."""
        ks = np.linspace(k_min, k_max, n_points)
        return pd.DataFrame([self.cost_model(k, delta) for k in ks])

    def optimum(self, sweep: Optional[pd.DataFrame] = None,
                delta: Optional[float] = None) -> Dict:
        if sweep is None:
            sweep = self.sweep(delta=delta)
        idx = sweep["total_cost"].idxmin()
        return sweep.loc[idx].to_dict()

    def decision_table(self, ks: List[float], optimum_k: float,
                       delta: Optional[float] = None) -> List[Dict]:
        """Compara conjuntos de límites candidatos para la toma de decisiones."""
        rows = []
        for k in ks:
            row = self.cost_model(k, delta)
            row["label"] = f"±{k:.2f}σ"
            row["is_optimum"] = abs(k - optimum_k) < 1e-9
            row["is_classic"] = abs(k - self.k_classic) < 1e-9
            rows.append(row)

        # Inserta el óptimo si no está en la lista.
        if not any(abs(r["k"] - optimum_k) < 1e-9 for r in rows):
            row = self.cost_model(optimum_k, delta)
            row["label"] = f"±{optimum_k:.2f}σ"
            row["is_optimum"] = True
            row["is_classic"] = False
            rows.append(row)
        rows.sort(key=lambda r: r["k"])
        return rows

    # ------------------------------------------------------------------
    # Simulación ilustrativa Fase 1 (estable) + Fase 2 (descalibrada)
    # ------------------------------------------------------------------
    def build_episode(self, seed: int, phase1_len: int = 60,
                      phase2_len: int = 120,
                      delta: Optional[float] = None) -> Dict:
        """
        Genera UNA realización del proceso: subgrupos estables y luego
        descalibrados. Aplica dos juegos de límites (±k estrecho y amplio)
        sobre los MISMOS datos para comparar falsas alarmas vs. detección.
        """
        delta = self.typical_delta if delta is None else delta

        gen_stable = MarsagliaPolarNormal(self.target, self.sigma, seed=seed)
        means1 = gen_stable.generate(phase1_len * self.n).reshape(
            phase1_len, self.n
        ).mean(axis=1)

        gen_shift = MarsagliaPolarNormal(
            self.target + delta * self.sigma, self.sigma, seed=seed + 7919
        )
        means2 = gen_shift.generate(phase2_len * self.n).reshape(
            phase2_len, self.n
        ).mean(axis=1)

        means = np.concatenate([means1, means2])
        drift_index = phase1_len

        def analyze(k: float) -> Dict:
            limits = self.control_limits_ml(k)
            outside = (means > limits["ucl"]) | (means < limits["lcl"])

            false_alarm_idx = np.nonzero(outside[:phase1_len])[0]
            signals_phase2 = np.nonzero(outside[phase1_len:])[0]
            detection_index = (
                phase1_len + int(signals_phase2[0])
                if signals_phase2.size else None
            )
            delay = (
                detection_index - drift_index
                if detection_index is not None else None
            )
            return {
                "k": float(k),
                "ucl": limits["ucl"],
                "lcl": limits["lcl"],
                "false_alarms": int(false_alarm_idx.size),
                "false_alarm_indices": [int(i) for i in false_alarm_idx],
                "detection_index": detection_index,
                "delay_subgroups": delay,
                "delay_minutes": (
                    None if delay is None
                    else delay * self.sampling_interval_min
                ),
            }

        return {
            "seed": int(seed),
            "delta": float(delta),
            "delta_ml": float(delta * self.sigma),
            "target": self.target,
            "sigma": self.sigma,
            "sigma_xbar": self.sigma_xbar,
            "phase1_len": phase1_len,
            "phase2_len": phase2_len,
            "drift_index": drift_index,
            "subgroup_index": list(range(means.size)),
            "fill_mean": means.tolist(),
            "narrow": analyze(self.k_narrow),
            "wide": analyze(self.k_wide),
        }

    def find_episode_seed(self, phase1_len: int = 60,
                          phase2_len: int = 120,
                          max_tries: int = 2000,
                          delta: Optional[float] = None) -> int:
        """
        Busca una semilla que produzca un episodio didáctico:
        falsas alarmas con límites estrechos y detección lenta con amplios.
        """
        for seed in range(1000, 1000 + max_tries):
            episode = self.build_episode(seed, phase1_len, phase2_len, delta)
            narrow, wide = episode["narrow"], episode["wide"]
            if (
                2 <= narrow["false_alarms"] <= 8
                and narrow["delay_subgroups"] is not None
                and narrow["delay_subgroups"] <= 2
                and wide["false_alarms"] == 0
                and wide["delay_subgroups"] is not None
                and 3 <= wide["delay_subgroups"] <= 30
            ):
                return seed
        return 1000
