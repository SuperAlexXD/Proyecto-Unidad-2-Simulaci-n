"""
statistical_engine.py
=====================

Capa de DOMINIO estadistico del simulador SPC / Six Sigma.

Contenido
---------
1. Generador LCG manual (congruencial lineal) - base de TODA la aleatoriedad.
   Implementado "a mano" para la materia de Simulacion (sin numpy.random/random).

2. Patron Strategy: generadores de variables aleatorias
   - MarsagliaPolarNormal  -> Normal por metodo polar de Marsaglia.
   - InverseTransformPoisson -> Poisson por transformada inversa (inversion de CDF).

3. Pruebas de bondad de ajuste (validacion del motor)
   - Chi-cuadrado con 20 clases (equiprobables para Normal, por cuantiles para Poisson).
   - Kolmogorov-Smirnov (una muestra).

4. Patron Observer / Publisher-Subscriber
   - SimulationPublisher notifica a sus observadores el avance de las corridas.

5. Motor de simulacion Monte Carlo
   - Calcula ARL (Average Run Length) mediante corridas de longitud aleatoria.

Autor: Arquitecto de Software / Ciencia de Datos
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# 1) GENERADOR LCG MANUAL (BASE DE ALEATORIEDAD)
# ---------------------------------------------------------------------------
class LCG:
    """
    Generador Congruencial Lineal (LCG) implementado manualmente.

    Formula (generacion manual, sin librerias de aleatoriedad):
        X_{n+1} = (a * X_n + c) mod m

    Parametros estandar (Numerical Recipes / uso academico):
        a = 1664525
        c = 1013904223
        m = 2^32

    - Recibe una semilla (X_0).
    - Produce numeros pseudoaleatorios uniformes U(0,1) como X_{n+1} / m.
    - Se usa como fuente unica de aleatoriedad para Marsaglia y Poisson,
      cumpliendo el requisito de la materia de Simulacion de no emplear
      numpy.random ni random.
    """

    def __init__(self, seed: int = 1):
        # Parametros del LCG (fijos por requisito academico)
        self.a = 1664525
        self.c = 1013904223
        self.m = 2 ** 32  # modulo m = 2^32
        # Estado interno X_n (entero). Se normaliza al rango [0, m).
        self.state = int(seed) % self.m

    def next_uint(self) -> int:
        """Genera el siguiente entero X_{n+1} del LCG (manual)."""
        # Aplicacion directa de la formula: X_{n+1} = (a * X_n + c) mod m
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def random(self) -> float:
        """Devuelve un flotante uniforme en [0, 1) a partir del estado LCG."""
        return self.next_uint() / self.m

    def random_array(self, size: int) -> np.ndarray:
        """
        Genera un arreglo de `size` uniformes U(0,1) usando el LCG manual.
        Se usa un bucle Python explicito (sin numpy.random) para evidenciar
        la generacion manual; el resultado se almacena en un np.ndarray para
        compatibilidad con el resto del motor de simulacion.
        """
        if size <= 0:
            return np.empty(0, dtype=float)
        out = np.empty(size, dtype=float)
        # Variables locales para velocidad en el bucle
        a, c, m, state = self.a, self.c, self.m, self.state
        for i in range(size):
            # Formula LCG manual: X_{n+1} = (a * X_n + c) mod m
            state = (a * state + c) % m
            out[i] = state / m
        self.state = state
        return out


# ---------------------------------------------------------------------------
# 2) PATRON STRATEGY: GENERADORES DE VARIABLES ALEATORIAS
# ---------------------------------------------------------------------------
class RandomGeneratorStrategy(ABC):
    """Interfaz comun para todos los generadores de numeros aleatorios."""

    @abstractmethod
    def generate(self, size: int = 1) -> np.ndarray:
        """Devuelve un arreglo de `size` observaciones aleatorias."""
        raise NotImplementedError


class MarsagliaPolarNormal(RandomGeneratorStrategy):
    """
    Generador Normal(media, sigma) mediante el metodo polar de Marsaglia.

    Implementacion MANUAL para la materia de Simulacion:
    - Los uniformes U, V provienen del LCG propio (no de numpy.random).
    - Se aplica el ciclo de rechazo clasico S = U^2 + V^2 < 1.
    - Se usa la transformacion polar de Marsaglia para obtener Z ~ N(0,1).

    Algoritmo:
        1. Generar u, v ~ U(-1, 1) a partir de uniformes del LCG.
        2. Calcular S = u^2 + v^2.
        3. Si S >= 1 o S == 0, descartar y repetir (rechazo).
        4. factor = sqrt(-2 * ln(S) / S).
        5. z1 = u * factor, z2 = v * factor  (se aprovechan ambos valores).
        6. X = mu + sigma * Z.
    """

    def __init__(self, mu: float = 0.0, sigma: float = 1.0, seed: Optional[int] = None):
        if sigma <= 0:
            raise ValueError("sigma debe ser positivo.")
        self.mu = float(mu)
        self.sigma = float(sigma)
        # Fuente de aleatoriedad MANUAL (LCG). Sin numpy.random / random.
        self._rng = LCG(seed if seed is not None else 1)
        self._pending = np.empty(0, dtype=float)

    def _next_pair(self) -> tuple[float, float]:
        """
        Genera un par (z1, z2) normal estandar por Marsaglia (manual).
        Aplica el ciclo de rechazo hasta cumplir S = U^2 + V^2 < 1.
        """
        while True:
            # Uniformes U1,U2 en (0,1) desde el LCG manual
            u1 = self._rng.random()
            u2 = self._rng.random()
            # Mapeo a (-1, 1)
            u = 2.0 * u1 - 1.0
            v = 2.0 * u2 - 1.0
            s = u * u + v * v
            # Ciclo de rechazo de Marsaglia: aceptar solo si S < 1 y S > 0
            if 0.0 < s < 1.0:
                # Transformacion polar de Marsaglia
                factor = math.sqrt(-2.0 * math.log(s) / s)
                return u * factor, v * factor
            # Si no cumple, se rechaza y se repite el ciclo

    def generate(self, size: int = 1) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=float)

        result = np.empty(size, dtype=float)
        filled = 0

        # 1) Reutilizar valores pendientes (Marsaglia produce pares).
        if self._pending.size > 0:
            take = min(size, self._pending.size)
            result[:take] = self._pending[:take]
            self._pending = self._pending[take:]
            filled = take

        # 2) Generar hasta completar el tamano pedido.
        #    Cada iteracion produce 2 normales (z1, z2) usando el LCG manual.
        while filled < size:
            z1, z2 = self._next_pair()
            result[filled] = z1
            filled += 1
            if filled < size:
                result[filled] = z2
                filled += 1
            else:
                # Guardar el sobrante del par para la siguiente llamada
                self._pending = np.array([z2], dtype=float)

        # Escalado a Normal(mu, sigma): X = mu + sigma * Z
        return self.mu + self.sigma * result


class InverseTransformPoisson(RandomGeneratorStrategy):
    """
    Generador Poisson(lambda) por transformada inversa (inversion de la CDF).

    Implementacion MANUAL para la materia de Simulacion:
    - El uniforme U proviene del LCG propio (no de numpy.random).
    - Se aplica la acumulacion iterativa de probabilidades hasta superar U.

    Algoritmo (inversion de CDF / busqueda secuencial):
        p = exp(-lambda); F = p; k = 0
        generar U ~ U(0,1)  (desde LCG manual)
        mientras U > F:
            k = k + 1
            p = p * lambda / k
            F = F + p
        devolver k
    """

    def __init__(self, lam: float, seed: Optional[int] = None):
        if lam < 0:
            raise ValueError("lambda debe ser >= 0.")
        self.lam = float(lam)
        # Fuente de aleatoriedad MANUAL (LCG). Sin numpy.random / random.
        self._rng = LCG(seed if seed is not None else 1)

    def _generate_one(self, lam: float) -> int:
        """Genera una observacion Poisson(lam) por transformada inversa manual."""
        # Uniforme U en (0,1) generado por LCG manual
        u = self._rng.random()
        k = 0
        p = math.exp(-lam)   # P(X=0)
        cdf = p              # F(0)
        # Acumulacion iterativa de probabilidades hasta superar U
        while u > cdf:
            k += 1
            p = p * lam / k      # P(X=k) recursivo
            cdf += p             # F(k) = F(k-1) + P(X=k)
        return k

    def generate(self, size: int = 1) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=int)

        out = np.empty(size, dtype=int)
        lam = self.lam
        # Generacion manual muestra a muestra (cada una usa un U del LCG)
        for i in range(size):
            out[i] = self._generate_one(lam)
        return out

# ---------------------------------------------------------------------------
# 3) PRUEBAS DE BONDAD DE AJUSTE
# ---------------------------------------------------------------------------
class GoodnessOfFitTester:
    """Implementa Chi-cuadrado (20 clases) y Kolmogorov-Smirnov."""

    ALPHA = 0.05

    # -- Utilidades internas -------------------------------------------------
    @staticmethod
    def _merge_low_expected(observed: np.ndarray,
                            expected: np.ndarray,
                            min_expected: float = 5.0):
        """Fusiona clases adyacentes con frecuencia esperada < min_expected."""
        obs_out, exp_out = [], []
        acc_o, acc_e = 0.0, 0.0
        for o, e in zip(observed, expected):
            acc_o += float(o)
            acc_e += float(e)
            if acc_e >= min_expected:
                obs_out.append(acc_o)
                exp_out.append(acc_e)
                acc_o, acc_e = 0.0, 0.0
        if acc_e > 0.0:
            if exp_out:
                obs_out[-1] += acc_o
                exp_out[-1] += acc_e
            else:
                obs_out.append(acc_o)
                exp_out.append(acc_e)
        return np.asarray(obs_out), np.asarray(exp_out)

    @classmethod
    def _chi_square_summary(cls, observed, expected, n_classes_requested):
        observed, expected = cls._merge_low_expected(observed, expected)
        if observed.size < 2:
            return {
                "statistic": float("nan"),
                "p_value": float("nan"),
                "df": 0,
                "n_classes": int(observed.size),
                "n_classes_requested": int(n_classes_requested),
                "reject": False,
                "verdict": "No concluyente (clases insuficientes)",
            }
        statistic = float(np.sum((observed - expected) ** 2 / expected))
        df = int(observed.size - 1)
        p_value = float(stats.chi2.sf(statistic, df))
        reject = p_value < cls.ALPHA
        return {
            "statistic": statistic,
            "p_value": p_value,
            "df": df,
            "n_classes": int(observed.size),
            "n_classes_requested": int(n_classes_requested),
            "reject": bool(reject),
            "verdict": "Se RECHAZA H0" if reject else "NO se rechaza H0",
            "observed": observed.tolist(),
            "expected": expected.tolist(),
        }

    @staticmethod
    def _kolmogorov_sf(lam: float) -> float:
        """Funcion de supervivencia asintotica de Kolmogorov Q(lambda)."""
        if lam <= 0.0:
            return 1.0
        total = 0.0
        for k in range(1, 200):
            term = 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
            total += term
            if abs(term) < 1e-12:
                break
        return float(min(max(total, 0.0), 1.0))

    @staticmethod
    def _ks_summary(data: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray]):
        """K-S de una muestra para distribuciones continuas (via SciPy)."""
        result = stats.kstest(data, cdf)
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
        reject = p_value < GoodnessOfFitTester.ALPHA
        return {
            "statistic": statistic,
            "p_value": p_value,
            "reject": bool(reject),
            "verdict": "Se RECHAZA H0" if reject else "NO se rechaza H0",
        }

    # -- API publica ---------------------------------------------------------
    @classmethod
    def chi_square_normal(cls, data: np.ndarray, n_classes: int = 20) -> Dict:
        """Chi-cuadrado con clases equiprobables para una Normal estandar."""
        data = np.asarray(data, dtype=float)
        n = data.size
        probs = np.linspace(0.0, 1.0, n_classes + 1)
        edges = stats.norm.ppf(probs)
        edges[0], edges[-1] = -np.inf, np.inf

        observed, _ = np.histogram(data, bins=edges)
        expected = np.full(n_classes, n / n_classes, dtype=float)
        summary = cls._chi_square_summary(observed, expected, n_classes)
        summary["edges"] = [float(e) if np.isfinite(e) else None for e in edges]
        return summary

    @classmethod
    def chi_square_poisson(cls, data: np.ndarray, lam: float,
                           n_classes: int = 20) -> Dict:
        """
        Chi-cuadrado para Poisson con aproximadamente 20 clases contiguas.
        Se agrupan colas para cumplir frecuencia esperada >= 5.
        """
        data = np.asarray(data, dtype=int)
        n = data.size

        kmax = int(stats.poisson.ppf(1.0 - 1e-9, lam)) + 1
        ks = np.arange(0, kmax + 1)
        obs = np.array([(data == k).sum() for k in ks], dtype=float)
        exp = stats.poisson.pmf(ks, lam) * n

        bins: List[List[float]] = [[float(o), float(e)] for o, e in zip(obs, exp)]

        # Fusionar clases con esperado < 5.
        changed = True
        while changed and len(bins) > 1:
            changed = False
            for i, (_, e) in enumerate(bins):
                if e < 5.0:
                    if i == 0:
                        j = 1
                    elif i == len(bins) - 1:
                        j = i - 1
                    else:
                        j = i - 1 if bins[i - 1][1] <= bins[i + 1][1] else i + 1
                    a, b = sorted((i, j))
                    bins[a][0] += bins[b][0]
                    bins[a][1] += bins[b][1]
                    del bins[b]
                    changed = True
                    break

        # Reducir al numero de clases solicitado.
        while len(bins) > n_classes:
            combined = [bins[i][1] + bins[i + 1][1] for i in range(len(bins) - 1)]
            j = int(np.argmin(combined))
            bins[j][0] += bins[j + 1][0]
            bins[j][1] += bins[j + 1][1]
            del bins[j + 1]

        observed = np.array([b[0] for b in bins])
        expected = np.array([b[1] for b in bins])
        summary = cls._chi_square_summary(observed, expected, n_classes)
        summary["bounds"] = list(range(1, len(bins) + 1))
        return summary

    @classmethod
    def ks_normal(cls, data: np.ndarray) -> Dict:
        data = np.asarray(data, dtype=float)
        return cls._ks_summary(data, stats.norm.cdf)

    @classmethod
    def ks_poisson(cls, data: np.ndarray, lam: float) -> Dict:
        """
        K-S correcto para una distribucion DISCRETA.

        Para variables discretas se calcula:
            D = max_k |F_n(k) - F(k)|  y  |F_n(k-) - F(k-)|
        evaluado en el soporte observado. El p-valor usa la distribucion
        asintotica de Kolmogorov (conservadora para discretas).
        """
        data = np.asarray(data, dtype=int)
        n = data.size
        if n == 0:
            return {"statistic": float("nan"), "p_value": float("nan"),
                    "reject": False, "verdict": "Sin datos"}

        ks = np.arange(0, int(data.max()) + 1)
        emp_right = np.array([np.count_nonzero(data <= k) for k in ks]) / n
        theo_right = stats.poisson.cdf(ks, lam)
        emp_left = np.array([np.count_nonzero(data < k) for k in ks]) / n
        theo_left = stats.poisson.cdf(ks - 1, lam)

        statistic = float(max(
            np.max(np.abs(emp_right - theo_right)),
            np.max(np.abs(emp_left - theo_left)),
        ))
        lam_k = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * statistic
        p_value = cls._kolmogorov_sf(lam_k)
        reject = p_value < cls.ALPHA
        return {
            "statistic": statistic,
            "p_value": p_value,
            "reject": bool(reject),
            "verdict": "Se RECHAZA H0" if reject else "NO se rechaza H0",
        }

    # -- Resultado completo con datos para graficos --------------------------
    @classmethod
    def validate_normal(cls, data: np.ndarray, n_classes: int = 20) -> Dict:
        data = np.asarray(data, dtype=float)
        chi = cls.chi_square_normal(data, n_classes)
        ks = cls.ks_normal(data)

        hist_counts, hist_edges = np.histogram(data, bins=40, density=True)
        x_grid = np.linspace(min(-4.5, data.min()), max(4.5, data.max()), 400)
        pdf_grid = stats.norm.pdf(x_grid)

        return {
            "distribution": "Normal(0, 1)",
            "method": "Marsaglia (polar) + LCG manual",
            "n": int(data.size),
            "mean": float(np.mean(data)),
            "std": float(np.std(data, ddof=1)),
            "chi_square": chi,
            "ks": ks,
            "plot": {
                "hist_counts": hist_counts.tolist(),
                "hist_edges": hist_edges.tolist(),
                "x_grid": x_grid.tolist(),
                "pdf_grid": pdf_grid.tolist(),
            },
        }

    @classmethod
    def validate_poisson(cls, data: np.ndarray, lam: float,
                         n_classes: int = 20) -> Dict:
        data = np.asarray(data, dtype=int)
        chi = cls.chi_square_poisson(data, lam, n_classes)
        ks = cls.ks_poisson(data, lam)

        kmax = int(max(data.max(), stats.poisson.ppf(0.9999, lam)))
        k_values = np.arange(0, kmax + 1)
        counts = np.array([(data == k).sum() for k in k_values], dtype=float)
        obs_freq = counts / max(data.size, 1)
        pmf = stats.poisson.pmf(k_values, lam)

        return {
            "distribution": f"Poisson(lambda={lam:g})",
            "method": "Transformada inversa + LCG manual",
            "n": int(data.size),
            "mean": float(np.mean(data)),
            "variance": float(np.var(data, ddof=1)),
            "chi_square": chi,
            "ks": ks,
            "plot": {
                "k_values": k_values.tolist(),
                "obs_freq": obs_freq.tolist(),
                "pmf": pmf.tolist(),
            },
        }


# ---------------------------------------------------------------------------
# 4) PATRON OBSERVER / PUBLISHER-SUBSCRIBER
# ---------------------------------------------------------------------------
class SimulationObserver(ABC):
    """Interfaz de observador para eventos del motor de simulacion."""

    @abstractmethod
    def update(self, event: str, payload: Dict) -> None:
        raise NotImplementedError


class ConsoleObserver(SimulationObserver):
    """Observador que imprime el progreso en consola."""

    def update(self, event: str, payload: Dict) -> None:
        if event == "scenario_complete":
            print(
                f"  [OK] {payload['label']:<12} delta={payload['delta']:<4g} "
                f"ARL_sim={payload['arl']:.2f}"
            )
        elif event == "simulation_complete":
            print(
                f"  [FIN] {payload['label']}: "
                f"{len(payload['results'])} escenarios simulados."
            )
        elif event == "started":
            print(f"  [INI] {payload['label']}: iniciando simulacion Monte Carlo...")


class SimulationPublisher:
    """Sujeto observable que notifica a una lista de observadores."""

    def __init__(self) -> None:
        self._observers: List[SimulationObserver] = []

    def subscribe(self, observer: SimulationObserver) -> None:
        if observer not in self._observers:
            self._observers.append(observer)

    def unsubscribe(self, observer: SimulationObserver) -> None:
        if observer in self._observers:
            self._observers.remove(observer)

    def notify(self, event: str, payload: Dict) -> None:
        for observer in list(self._observers):
            observer.update(event, payload)


# ---------------------------------------------------------------------------
# 5) MOTOR DE SIMULACION MONTE CARLO
# ---------------------------------------------------------------------------
class MonteCarloEngine:
    """
    Motor que estima el ARL mediante simulacion Monte Carlo.

    Para cada iteracion se generan observaciones (subgrupos o conteos) hasta
    que la carta de control emite una senal. La longitud de la corrida es el
    ARL muestral; el promedio sobre `n_iterations` corridas estima el ARL.

    Relaciones utilizadas (distribucion geometrica):
        alpha (Error Tipo I)  = 1 / ARL0
        Potencia (1 - beta)   = 1 / ARL1
        beta (Error Tipo II)  = 1 - 1/ARL1
    """

    def __init__(
        self,
        n_iterations: int = 10_000,
        seed: int = 12345,
        chunk_size: int = 2048,
        max_run_length: int = 2_000_000,
        publisher: Optional[SimulationPublisher] = None,
    ):
        self.n_iterations = int(n_iterations)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.max_run_length = int(max_run_length)
        self.publisher = publisher

    # -- Flujo de observaciones ---------------------------------------------
    def _observation_stream(self, generator: RandomGeneratorStrategy,
                            sample_size: int):
        """Genera observaciones (filas) de tamano `sample_size` de forma perezosa."""
        while True:
            raw = generator.generate(self.chunk_size * sample_size)
            block = raw.reshape(self.chunk_size, sample_size)
            for row in block:
                yield row

    # -- ARL de un escenario --------------------------------------------------
    def simulate_arl(self, chart, generator: RandomGeneratorStrategy) -> np.ndarray:
        """Devuelve las longitudes de corrida de `n_iterations` simulaciones."""
        stream = self._observation_stream(generator, chart.sample_size)
        run_lengths = np.empty(self.n_iterations, dtype=np.int64)

        for i in range(self.n_iterations):
            length = 0
            while True:
                row = next(stream)
                length += 1
                if chart.evaluate(row)["signal"]:
                    break
                if length >= self.max_run_length:
                    break
            run_lengths[i] = length

        return run_lengths

    # -- Orquestacion de escenarios ------------------------------------------
    def run_scenarios(
        self,
        chart,
        generator_factory: Callable[[float], RandomGeneratorStrategy],
        deltas: List[float],
        label: str,
    ) -> List[Dict]:
        """Simula el ARL para cada desplazamiento delta y publica los resultados."""
        if self.publisher is not None:
            self.publisher.notify("started", {"label": label})

        results: List[Dict] = []
        for delta in deltas:
            generator = generator_factory(delta)
            run_lengths = self.simulate_arl(chart, generator)

            mean_arl = float(np.mean(run_lengths))
            std_arl = float(np.std(run_lengths, ddof=1))
            p_signal = 1.0 / mean_arl if mean_arl > 0 else float("nan")

            scenario = {
                "delta": float(delta),
                "arl_sim": mean_arl,
                "arl_std": std_arl,
                "arl_median": float(np.median(run_lengths)),
                "arl_min": int(run_lengths.min()),
                "arl_max": int(run_lengths.max()),
                "power_sim": float(p_signal),
                "beta_sim": float(1.0 - p_signal),
                "run_lengths": run_lengths,
            }
            results.append(scenario)

            if self.publisher is not None:
                self.publisher.notify(
                    "scenario_complete",
                    {"label": label, "delta": float(delta), "arl": mean_arl},
                )

        if self.publisher is not None:
            self.publisher.notify(
                "simulation_complete", {"label": label, "results": results}
            )
        return results
