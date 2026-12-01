"""Modelos: entrenar, medir en soles y registrar TODO en MLflow."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import skops.io as sio  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from .config import CONFIG, TRACKING_URI, columnas  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ALGORITMOS = {
    "regresion_logistica": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": HistGradientBoostingClassifier,
}


# ----------------------------------------------------------------------------- modelo
def crear_modelo(algoritmo: str, params: dict) -> Pipeline:
    """El preprocesamiento viaja DENTRO del modelo: producción transforma igual que el entrenamiento."""
    numericas, categoricas = columnas()
    params = dict(params)
    if algoritmo != "regresion_logistica":
        params.setdefault("random_state", CONFIG["semilla"])
    preparar = ColumnTransformer([
        ("numericas", StandardScaler(), numericas),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), categoricas),
    ])
    return Pipeline([("preparar", preparar), ("modelo", ALGORITMOS[algoritmo](**params))])


# ----------------------------------------------------------------------------- métricas
def ks(y, p) -> float:
    """Kolmogorov-Smirnov: separación entre buenos y malos pagadores (estándar en banca)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def utilidad(y, aprobados, monto, cfg: dict = CONFIG) -> float:
    """Soles ganados: margen si el cliente paga, pérdida si cae en default."""
    n = cfg["negocio"]
    y, aprobados, monto = np.asarray(y), np.asarray(aprobados, bool), np.asarray(monto, float)
    ganancia = np.where(y == 0, n["margen"] * monto, -n["perdida"] * monto)
    return float(ganancia[aprobados].sum())


def mejor_umbral(y, p, monto) -> float:
    """Umbral que maximiza la utilidad (se aprueba si la probabilidad de default < umbral)."""
    umbrales = np.round(np.arange(0.05, 0.61, 0.01), 2)
    return float(max(umbrales, key=lambda u: utilidad(y, np.asarray(p) < u, monto)))


def evaluar(modelo, umbral: float, df: pd.DataFrame, cfg: dict = CONFIG) -> dict:
    """Métricas técnicas y de negocio de un modelo sobre un conjunto de datos."""
    numericas, categoricas = columnas(cfg)
    y, monto = df["default_90d"].values, df["monto_solicitado"].values
    p = modelo.predict_proba(df[numericas + categoricas])[:, 1]
    aprobados = p < umbral
    regla = df["score_buro"].values >= cfg["negocio"]["regla_actual_score"]
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "ks": round(ks(y, p), 4),
        "utilidad": round(utilidad(y, aprobados, monto, cfg)),
        "utilidad_regla_actual": round(utilidad(y, regla, monto, cfg)),
        "utilidad_aprobar_todos": round(utilidad(y, np.ones_like(y, bool), monto, cfg)),
        "tasa_aprobacion": round(float(aprobados.mean()), 4),
        "default_real": round(float(y.mean()), 4),
        "default_predicho": round(float(p.mean()), 4),
    }


# ----------------------------------------------------------------------------- MLflow
def conectar_mlflow() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(CONFIG["mlflow"]["experimento"])


def _grafico_utilidad(y, p, monto, umbral):
    umbrales = np.round(np.arange(0.05, 0.61, 0.01), 2)
    valores = [utilidad(y, np.asarray(p) < u, monto) / 1000 for u in umbrales]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(umbrales, valores, color="#0A7EA4", lw=2.5)
    ax.axvline(umbral, color="#F59E0B", ls="--", label=f"umbral óptimo {umbral:.2f}")
    ax.set(xlabel="Umbral de probabilidad de default", ylabel="Utilidad (miles de S/)",
           title="¿Dónde cortar? La curva de utilidad")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def entrenar(nombre: str, algoritmo: str, params: dict, train: pd.DataFrame,
             test: pd.DataFrame, candidato: bool = True) -> dict:
    """Entrena un modelo y deja en MLflow toda la evidencia: datos, parámetros, métricas y modelo."""
    numericas, categoricas = columnas()
    X, y, monto = train[numericas + categoricas], train["default_90d"], train["monto_solicitado"]

    with mlflow.start_run(run_name=nombre) as run:
        # 1. Qué datos exactos se usaron
        mlflow.log_input(mlflow.data.from_pandas(train, name="train", targets="default_90d"), "training")
        mlflow.log_input(mlflow.data.from_pandas(test, name="test", targets="default_90d"), "testing")
        # 2. Con qué configuración
        mlflow.log_params({"algoritmo": algoritmo, **params})
        mlflow.set_tags({"candidato": str(candidato).lower(), "n_train": len(train)})

        # 3. Entrenar y elegir el umbral de NEGOCIO con validación cruzada (sin mirar test)
        modelo = crear_modelo(algoritmo, params)
        p_cv = cross_val_predict(modelo, X, y, cv=5, method="predict_proba")[:, 1]
        umbral = mejor_umbral(y, p_cv, monto)
        modelo.fit(X, y)

        # 4. Métricas técnicas y de negocio sobre datos que el modelo nunca vio
        metricas = {**evaluar(modelo, umbral, test), "umbral": umbral,
                    "auc_validacion_cruzada": round(float(roc_auc_score(y, p_cv)), 4)}
        mlflow.log_metrics(metricas)
        mlflow.set_tag("umbral", f"{umbral:.2f}")

        # 5. Gráfico y modelo empaquetado (con su firma de entrada/salida)
        p_test = modelo.predict_proba(test[numericas + categoricas])[:, 1]
        mlflow.log_figure(_grafico_utilidad(test["default_90d"], p_test,
                                            test["monto_solicitado"], umbral), "utilidad.png")
        plt.close("all")
        ejemplo = test[numericas + categoricas].head(3)
        info = mlflow.sklearn.log_model(
            modelo, name="modelo", input_example=ejemplo,
            signature=infer_signature(ejemplo, modelo.predict_proba(ejemplo)[:, 1]),
            serialization_format="skops",  # formato seguro (no pickle)
            skops_trusted_types=[t for t in sio.get_untrusted_types(data=sio.dumps(modelo))
                                 if t.startswith(("sklearn.", "numpy."))],
        )
        mlflow.set_tag("model_uri", info.model_uri)
    return {"nombre": nombre, "run_id": run.info.run_id, "model_uri": info.model_uri, **metricas}
