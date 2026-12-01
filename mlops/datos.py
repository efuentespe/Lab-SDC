"""Datos del laboratorio: el simulador del negocio y el contrato de datos.

CrediYa es una fintech ficticia. El simulador genera solicitudes de crédito realistas y
siempre las mismas (misma semilla = mismos datos). Con ``shock=1`` simula una crisis:
cambian los clientes (data drift) y cambia la relación con el default (concept drift).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import CONFIG, columnas

# =============================================================================
# 1. Simulador del negocio
# =============================================================================
EMPLEOS = ["dependiente", "independiente", "informal"]
CANALES = ["app", "web", "agencia"]
REGIONES = ["lima", "norte", "sur", "centro", "oriente"]
PLAZOS = [6, 12, 18, 24, 36]


def _random_dates(rng: np.random.Generator, n: int, start: str, end: str) -> pd.Series:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    span = (end_ts - start_ts).days + 1
    offsets = rng.integers(0, span, size=n)
    return pd.Series(start_ts + pd.to_timedelta(offsets, unit="D")).sort_values(ignore_index=True)


def generar_solicitudes(
    n: int,
    fecha_inicio: str,
    fecha_fin: str,
    shock: float = 0.0,
    seed: int = 42,
    id_offset: int = 0,
) -> pd.DataFrame:
    """Genera ``n`` solicitudes con su resultado (``default_90d``).

    ``shock`` va de 0 (economía normal) a 1 (shock completo).
    """
    rng = np.random.default_rng(seed)
    s = float(shock)

    fechas = _random_dates(rng, n, fecha_inicio, fecha_fin)
    edad = np.clip(rng.normal(38, 11, n), 21, 70).round().astype(int)

    p_empleo = np.array([0.55, 0.30, 0.15]) * (1 - s) + np.array([0.43, 0.30, 0.27]) * s
    tipo_empleo = rng.choice(EMPLEOS, size=n, p=p_empleo)

    mult_empleo = np.select(
        [tipo_empleo == "dependiente", tipo_empleo == "independiente"], [1.0, 0.95], 0.70
    )
    ingreso = rng.lognormal(np.log(3200), 0.55, n) * mult_empleo * (1 - 0.18 * s)
    ingreso = np.clip(ingreso, 600, 60000).round(0)

    antig = rng.gamma(2.0, 30.0, n) * np.where(tipo_empleo == "informal", 0.5, 1.0)
    antig = np.clip(antig, 0, 480).round().astype(int)

    score = np.clip(rng.normal(640 - 30 * s, 75, n), 300, 850).round().astype(int)
    lam_atrasos = np.exp((650 - score) / 120.0) * 0.6 * (1 + 0.5 * s)
    atrasos = np.clip(rng.poisson(lam_atrasos), 0, 24)
    n_creditos = np.clip(rng.poisson(1.6 + 0.4 * s, n), 0, 20)

    monto = np.clip(ingreso * rng.uniform(0.8, 4.0, n), 500, 50000).round(-2)
    plazo = rng.choice(PLAZOS, size=n, p=[0.10, 0.30, 0.20, 0.25, 0.15])
    cuota = monto * (1 + 0.025 * plazo) / plazo
    deuda_existente = n_creditos * np.clip(rng.normal(320, 110, n), 50, None)
    dti = np.clip((deuda_existente + cuota) / ingreso, 0.01, 4.9).round(3)

    p_canal = np.array([0.45, 0.30, 0.25]) * (1 - s) + np.array([0.62, 0.25, 0.13]) * s
    canal = rng.choice(CANALES, size=n, p=p_canal)
    region = rng.choice(REGIONES, size=n, p=[0.45, 0.18, 0.15, 0.12, 0.10])

    # --- Mecanismo "real" de default (desconocido para el modelo) -------------
    logit = (
        -1.85
        - 1.0 * s
        - 0.0125 * (1 - 0.7 * s) * (score - 640)  # concept drift: el buró pierde poder
        + 2.0 * (dti - 0.35) * (1 + 1.2 * s)  # concept drift: deuda pesa más
        + 0.32 * atrasos
        + 0.55 * (tipo_empleo == "informal")
        + 0.15 * (tipo_empleo == "independiente")
        - 0.004 * np.minimum(antig, 120)
        + 0.02 * (plazo - 18)
        + 0.30 * (edad < 25)
        + 2.6 * s * (canal == "app") * (antig < 24)  # concept drift: patrón nuevo
        + rng.normal(0, 0.55, n)
    )
    pd_real = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, pd_real)

    # Variable con FUGA: solo se conoce meses después de otorgar el crédito
    dias_mora = np.where(
        default == 1,
        rng.integers(45, 181, n),
        np.where(rng.random(n) < 0.15, rng.integers(1, 75, n), 0),
    )

    return pd.DataFrame(
        {
            "id_solicitud": np.arange(id_offset + 1, id_offset + n + 1),
            "fecha_solicitud": fechas.dt.strftime("%Y-%m-%d"),
            "edad": edad,
            "tipo_empleo": tipo_empleo,
            "ingreso_mensual": ingreso,
            "antiguedad_laboral_meses": antig,
            "score_buro": score,
            "atrasos_ult_12m": atrasos,
            "num_creditos_activos": n_creditos,
            "monto_solicitado": monto,
            "plazo_meses": plazo,
            "ratio_deuda_ingreso": dti,
            "canal": canal,
            "region": region,
            "dias_mora_actual": dias_mora,
            "default_90d": default,
        }
    )


def ensuciar(df: pd.DataFrame, rate: float, seed: int = 7) -> pd.DataFrame:
    """Simula errores reales de origen: nulos, edades imposibles, ingresos negativos."""
    if rate <= 0:
        return df
    rng = np.random.default_rng(seed)
    out = df.copy()
    n_dirty = int(len(out) * rate)
    idx = rng.choice(out.index, size=n_dirty, replace=False)
    thirds = np.array_split(idx, 3)
    out["ingreso_mensual"] = out["ingreso_mensual"].astype(float)
    out.loc[thirds[0], "ingreso_mensual"] = np.nan
    out.loc[thirds[1], "edad"] = 150
    out.loc[thirds[2], "ingreso_mensual"] = -1.0
    return out


# =============================================================================
# 2. Contrato de datos
# =============================================================================
class ContratoRoto(Exception):
    """Los datos no cumplen el contrato: el pipeline se detiene."""


def auc_individual(df: pd.DataFrame, target: str = "default_90d") -> dict[str, float]:
    """¿Qué tan bien predice cada variable numérica, ella sola, el default?"""
    resultado = {}
    for col in df.select_dtypes("number").columns:
        if col == target or df[col].nunique() < 2:
            continue
        auc = roc_auc_score(df[target], df[col])
        resultado[col] = round(max(auc, 1 - auc), 3)
    return dict(sorted(resultado.items(), key=lambda kv: -kv[1]))


def validar_contrato(df: pd.DataFrame, cfg: dict = CONFIG) -> tuple[pd.DataFrame, dict]:
    """Aplica el contrato. Devuelve (datos limpios solo con columnas permitidas, reporte)."""
    c = cfg["contrato"]
    numericas, categoricas = columnas(cfg)

    # Regla 1: rangos válidos y sin nulos
    invalida = df[numericas + categoricas].isna().any(axis=1)
    for col, (minimo, maximo) in c["rangos"].items():
        invalida |= ~df[col].between(minimo, maximo)
    # Regla 2: solo categorías conocidas
    for col, valores in c["categorias"].items():
        invalida |= ~df[col].isin(valores)

    fraccion = invalida.mean()
    if fraccion > c["max_filas_invalidas"]:
        raise ContratoRoto(f"{fraccion:.1%} de filas inválidas (máximo {c['max_filas_invalidas']:.0%})")
    validos = df[~invalida]

    # Regla 3: detector de fuga de información
    aucs = auc_individual(validos)
    sospechosas = {col: auc for col, auc in aucs.items() if auc > c["auc_sospechoso"]}
    fuga_en_features = [col for col in sospechosas if col in numericas]
    if fuga_en_features:
        raise ContratoRoto(f"posible fuga de información en {fuga_en_features}")

    reporte = {
        "filas": len(df),
        "cuarentena": int(invalida.sum()),
        "bloqueadas": [col for col in c["prohibidas"] if col in df.columns],
        "sospechosas_de_fuga": sospechosas,
    }
    limpio = validos[["fecha_solicitud", *numericas, *categoricas, "default_90d"]].copy()
    limpio[numericas] = limpio[numericas].astype(float)
    return limpio.reset_index(drop=True), reporte


# =============================================================================
# 3. Split fuera de tiempo
# =============================================================================
def split_temporal(df: pd.DataFrame, cfg: dict = CONFIG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entrena con el pasado y evalúa con los últimos meses (como se usará en la vida real)."""
    fechas = pd.to_datetime(df["fecha_solicitud"])
    ultima = fechas.max()
    inicio = ultima - pd.DateOffset(months=cfg["split"]["ventana_meses"])
    corte = ultima - pd.DateOffset(months=cfg["split"]["meses_test"])
    train = df[(fechas > inicio) & (fechas <= corte)]
    test = df[fechas > corte]
    return train.reset_index(drop=True), test.reset_index(drop=True)


# =============================================================================
# 4. Atajos usados por los pasos del laboratorio
# =============================================================================
def historia(cfg: dict = CONFIG) -> pd.DataFrame:
    """Extracción 'del data warehouse': solicitudes 2024-2025, con sus errores de origen."""
    d = cfg["datos"]
    df = generar_solicitudes(d["n_historico"], d["desde"], d["hasta"], seed=cfg["semilla"])
    return ensuciar(df, d["tasa_errores"])


TRIMESTRES = {
    # nombre: (n solicitudes, desde, hasta, intensidad del shock, semilla)
    "estable": (3000, "2026-01-01", "2026-03-31", 0.0, 1001),
    "shock": (9000, "2026-04-01", "2026-06-30", 1.0, 2002),
}


def trimestre(nombre: str) -> pd.DataFrame:
    """Solicitudes nuevas que llegan a producción (y su resultado real, 90 días después)."""
    n, desde, hasta, shock, semilla = TRIMESTRES[nombre]
    return generar_solicitudes(n, desde, hasta, shock=shock, seed=semilla, id_offset=semilla * 100_000)
