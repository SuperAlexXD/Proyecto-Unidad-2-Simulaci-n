"""
control_charts.py
=================

Capa de DOMINIO de cartas de control del simulador SPC / Six Sigma.

Contenido
---------
1. Interfaz base `ControlChart`.
2. Carta X-R (subgrupos de n = 5)  -> `XBarRChart`.
3. Carta C (número de defectos)    -> `CChart`.
4. Patrón Factory                  -> `ControlChartFactory`.

Notas de diseño
---------------
* El ARL de interés para "desplazamiento de la media" se evalúa sobre el
  subgráfico X̄ de la carta X-R (es el subgráfico sensible a la media). El
  subgráfico R se calcula y se reporta, pero no participa en el ARL de media
  para conservar la correspondencia con la teoría clásica de SPC.
* Las cartas usan parámetros CONOCIDOS (μ, σ para X-R; c para C), de modo que
  las simulación Monte Carlo sea comparable con los valores teóricos.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Optional

import numpy as np
from scipy import stats


# Constantes de cartas de control para subgrupos n = 2..10
_CHART_CONSTANTS = {
    2: {"A2": 1.880, "d2": 1.128, "D3": 0.000, "D4": 3.267},
    3: {"A2": 1.023, "d2": 1.693, "D3": 0.000, "D4": 2.574},
    4: {"A2": 0.729, "d2": 2.059, "D3": 0.000, "D4": 2.282},
    5: {"A2": 0.577, "d2": 2.326, "D3": 0.000, "D4": 2.114},
    6: {"A2": 0.483, "d2": 2.534, "D3": 0.076, "D4": 2.004},
    7: {"A2": 0.419, "d2": 2.704, "D3": 0.136, "D4": 1.924},
    8: {"A2": 0.373, "d2": 2.847, "D3": 0.184, "D4": 1.864},
    9: {"A2": 0.337, "d2": 2.970, "D3": 0.223, "D4": 1.816},
    10: {"A2": 0.308, "d2": 3.078, "D3": 0.256, "D4": 1.777},
}


class ControlChart(ABC):
    """Interfaz común de una carta de control."""

    name: str = ""

    @property
    @abstractmethod
    def sample_size(self) -> int:
        """Número de unidades por punto graficado."""

    @abstractmethod
    def evaluate(self, values: np.ndarray) -> Dict:
        """Evalúa una observación y devuelve estadísticos y señal."""

    @abstractmethod
    def control_limits(self) -> Dict:
        """Devuelve los límites de control para el reporte."""

    @abstractmethod
    def theoretical_power(self, delta: float) -> float:
        """Probabilidad de señal por punto ante un desplazamiento δ."""

    def theoretical_alpha(self) -> float:
        return self.theoretical_power(0.0)

    def theoretical_arl(self, delta: float) -> float:
        power = self.theoretical_power(delta)
        return 1.0 / power if power > 0 else float("inf")

    def theoretical_beta(self, delta: float) -> float:
        return 1.0 - self.theoretical_power(delta)


class XBarRChart(ControlChart):
    """Carta X-R para subgrupos de tamaño n (por defecto n = 5)."""

    name = "X-R"

    def __init__(self, mu: float = 0.0, sigma: float = 1.0, n: int = 5,
                 k_sigma: float = 3.0):
        if n not in _CHART_CONSTANTS:
            raise ValueError("n debe estar entre 2 y 10.")
        if sigma <= 0:
            raise ValueError("sigma debe ser positivo.")
        if k_sigma <= 0:
            raise ValueError("k_sigma debe ser positivo.")
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.n = int(n)
        self.k_sigma = float(k_sigma)
        self._k = _CHART_CONSTANTS[self.n]

        # Subgráfico X̄ (media): límites a ±kσ del error estándar del subgrupo.
        self.sigma_xbar = self.sigma / math.sqrt(self.n)
        rbar = self._k["d2"] * self.sigma
        self.rbar = rbar
        self.cl_xbar = self.mu
        self.ucl_xbar = self.mu + self.k_sigma * self.sigma_xbar
        self.lcl_xbar = self.mu - self.k_sigma * self.sigma_xbar

        # Subgráfico R (rango): límites clásicos de 3σ (D3, D4).
        self.cl_r = rbar
        self.ucl_r = self._k["D4"] * rbar
        self.lcl_r = self._k["D3"] * rbar

        # Límite estandarizado real (para teoría consistente con la simulación)
        self._z_limit = self.k_sigma

    @property
    def sample_size(self) -> int:
        return self.n

    def evaluate(self, values: np.ndarray) -> Dict:
        values = np.asarray(values, dtype=float)
        xbar = float(values.mean())
        r = float(values.max() - values.min())

        signal_xbar = bool(xbar < self.lcl_xbar or xbar > self.ucl_xbar)
        signal_r = bool(r < self.lcl_r or r > self.ucl_r)

        return {
            "xbar": xbar,
            "range": r,
            "signal": signal_xbar,          # señal por media (usada en ARL)
            "signal_xbar": signal_xbar,
            "signal_r": signal_r,
            "signal_any": signal_xbar or signal_r,
        }

    def control_limits(self) -> Dict:
        return {
            "chart": "X̄ - R",
            "n": self.n,
            "xbar": {
                "center": self.cl_xbar,
                "ucl": self.ucl_xbar,
                "lcl": self.lcl_xbar,
                "k_sigma": self.k_sigma,
                "sigma_xbar": self.sigma_xbar,
                "A2": self._k["A2"],
            },
            "range": {
                "center": self.cl_r,
                "ucl": self.ucl_r,
                "lcl": self.lcl_r,
                "d2": self._k["d2"],
                "D3": self._k["D3"],
                "D4": self._k["D4"],
            },
        }

    def theoretical_power(self, delta: float) -> float:
        # δ se expresa en unidades de σ (desviación individual).
        # El corrimiento de la media del subgrupo, estandarizado, es δ·√n.
        z_shift = delta * math.sqrt(self.n)
        power = stats.norm.sf(self._z_limit - z_shift) + stats.norm.cdf(
            -self._z_limit - z_shift
        )
        return float(power)


class CChart(ControlChart):
    """Carta C (conteo de defectos) basada en Poisson(c)."""

    name = "C"

    def __init__(self, c: float = 10.0, k_sigma: float = 3.0):
        if c <= 0:
            raise ValueError("c debe ser positivo.")
        if k_sigma <= 0:
            raise ValueError("k_sigma debe ser positivo.")
        self.c = float(c)
        self.k_sigma = float(k_sigma)
        self.sqrt_c = math.sqrt(self.c)
        self.cl = self.c
        self.ucl = self.c + self.k_sigma * self.sqrt_c
        self.lcl = self.c - self.k_sigma * self.sqrt_c

    @property
    def sample_size(self) -> int:
        return 1

    def evaluate(self, values: np.ndarray) -> Dict:
        value = float(np.asarray(values, dtype=float).reshape(-1)[0])
        signal = bool(value < self.lcl or value > self.ucl)
        return {
            "count": value,
            "signal": signal,
            "signal_xbar": signal,
            "signal_any": signal,
        }

    def control_limits(self) -> Dict:
        return {
            "chart": "C",
            "c": self.c,
            "k_sigma": self.k_sigma,
            "center": self.cl,
            "ucl": self.ucl,
            "lcl": self.lcl,
            "lcl_display": max(0.0, self.lcl),
        }

    def theoretical_power(self, delta: float) -> float:
        # δ se expresa en unidades de √c (desviación estándar de Poisson).
        lam = self.c + delta * self.sqrt_c
        if lam <= 0:
            return 0.0
        # Señal si X < LCL o X > UCL (X entero).
        p_low = (
            float(stats.poisson.cdf(math.ceil(self.lcl) - 1, lam))
            if self.lcl > 0 else 0.0
        )
        p_high = float(stats.poisson.sf(math.floor(self.ucl), lam))
        return float(min(max(p_low + p_high, 0.0), 1.0))


# ---------------------------------------------------------------------------
# 4) PATRÓN FACTORY
# ---------------------------------------------------------------------------
class ControlChartFactory:
    """Fábrica que instancia cartas de control según su tipo."""

    _XR_ALIASES = {"xr", "x-r", "xbar-r", "xbar_r", "x-r chart", "xbarr"}
    _C_ALIASES = {"c", "c-chart", "c_chart", "carta c"}

    @classmethod
    def create(cls, chart_type: str, **kwargs) -> ControlChart:
        key = str(chart_type).strip().lower()
        if key in cls._XR_ALIASES:
            allowed = {"mu", "sigma", "n", "k_sigma"}
            return XBarRChart(**{k: v for k, v in kwargs.items() if k in allowed})
        if key in cls._C_ALIASES:
            allowed = {"c", "k_sigma"}
            return CChart(**{k: v for k, v in kwargs.items() if k in allowed})
        raise ValueError(
            f"Tipo de carta no soportado: '{chart_type}'. "
            f"Use 'XR' o 'C'."
        )
