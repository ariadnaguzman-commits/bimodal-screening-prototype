"""Respuesta de la nariz electrónica: Delta ADC, ppm de NH3 y LOD/LOQ.

Description:
    Reúne en un solo archivo el análisis que se hace en los notebooks
    `notebooks/enose/calibracion_sensores.ipynb` y
    `notebooks/enose/adquisicion_en_vivo.ipynb` (secciones 7 y 8), para poder
    usarlo desde Python sin abrir Jupyter.

    Delta ADC = meseta - línea base, cortando la señal en PURGA_ON.
    La línea base son las primeras N_BASE muestras y la meseta las últimas
    N_MESETA antes de la purga. El Delta se pasa a ppm con la curva inversa
    de cada sensor y se clasifica con LOD = 3.3 sigma y LOQ = 10 sigma
    (sigma = ruido del blanco de agua).

    Las curvas salen de una sola tanda (sin réplicas), así que las ppm sirven
    para ordenar las muestras, no como valores certificados.

Inputs:
    - CSV generado por la ESP32 / el notebook en vivo con columnas
      tiempo_s, mq137, mq135, temp_C, humedad_pct, presion_hPa, evento

Usage:
    python src/enose/calibration.py data/raw/enose_csv/Tanda_1/tanda1_5_F2_5mL_r1.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Curvas de calibración (Delta ADC en función de ppm), sección 4.3 de la calibración
# MQ-135: potencial  Delta = a * ppm^b   (R² = 0.9735)
# MQ-137: lineal     Delta = m * ppm + b (R² = 0.9577)
CALIBRATION = {
    "mq135": {"model": "power", "a": 8.2641, "b": 0.7034},
    "mq137": {"model": "linear", "m": 1.29394, "b": 3.90},
}

# Límites en cuentas ADC (3.3*sigma y 10*sigma del blanco de agua), sección 5.1
LIMITS = {
    "mq137": {"sigma": 3.61, "LOD": 11.90, "LOQ": 36.05},
    "mq135": {"sigma": 1.95, "LOD": 6.45, "LOQ": 19.54},
}

SENSOR_NAMES = {"mq137": "MQ-137", "mq135": "MQ-135"}

N_BASE = 10     # muestras iniciales que forman la línea base
N_MESETA = 20   # muestras finales (antes de la purga) que forman la meseta


def delta_to_ppm(delta: float, sensor: str) -> float:
    """Convierte un Delta ADC a ppm de NH3 con la ecuación inversa del sensor."""
    c = CALIBRATION[sensor]
    if not np.isfinite(delta) or delta <= 0:
        return 0.0
    if c["model"] == "power":
        return float((delta / c["a"]) ** (1.0 / c["b"]))
    return max(0.0, float((delta - c["b"]) / c["m"]))


def classify(delta: float, sensor: str) -> str:
    """No detectado (< LOD), detectado (< LOQ) o cuantificable (>= LOQ)."""
    if delta < LIMITS[sensor]["LOD"]:
        return "not detected (<LOD)"
    if delta < LIMITS[sensor]["LOQ"]:
        return "detected (<LOQ)"
    return "quantifiable (>=LOQ)"


def exposure_window(df: pd.DataFrame) -> pd.DataFrame:
    """Recorta la señal justo antes del primer PURGA_ON (si existe)."""
    if "evento" in df.columns:
        eventos = df["evento"].fillna("").astype(str).str.upper()
        purga = df.index[eventos.str.startswith("PURGA_ON")].tolist()
        if purga:
            return df.iloc[: purga[0]]
    return df


def analyze_measurement(csv_path: str | Path, n_base: int = N_BASE, n_meseta: int = N_MESETA) -> pd.DataFrame:
    """Delta ADC, ppm y estado de cada sensor para un archivo de medición."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.reset_index(drop=True)
    exp = exposure_window(df)
    if len(exp) < n_base + n_meseta:
        raise ValueError(
            f"{csv_path.name}: la exposición tiene {len(exp)} muestras, se necesitan al menos {n_base + n_meseta}."
        )

    rows = []
    for s in ("mq137", "mq135"):
        base = exp[s].iloc[:n_base].mean()
        meseta = exp[s].iloc[-n_meseta:].mean()
        delta = meseta - base
        rows.append({
            "measurement": csv_path.stem,
            "sensor": SENSOR_NAMES[s],
            "base_adc": base,
            "plateau_adc": meseta,
            "delta_adc": delta,
            "lod_adc": LIMITS[s]["LOD"],
            "loq_adc": LIMITS[s]["LOQ"],
            "status": classify(delta, s),
            "ppm_nh3": delta_to_ppm(delta, s),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    tablas = [analyze_measurement(p) for p in sys.argv[1:]]
    out = pd.concat(tablas, ignore_index=True)
    print(out.round(2).to_string(index=False))
