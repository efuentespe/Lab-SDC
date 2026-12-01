"""PASO 1 · Autopsia de un modelo que nunca llegó a producción.

Reproduce lo que hace el notebook notebooks/el_modelo_que_nunca_llego.ipynb y luego
enfrenta ese modelo a solicitudes NUEVAS, como pasaría en producción.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from mlops.config import CONFIG, DATOS, titulo
from mlops.datos import historia, trimestre
from mlops.modelos import utilidad

titulo("PASO 1 · El modelo del notebook")
DATOS.mkdir(exist_ok=True)
datos = historia()
datos.to_csv(DATOS / "solicitudes.csv", index=False)
print(f"  {len(datos):,} solicitudes históricas guardadas en data/solicitudes.csv")

# --- Así se hizo en el notebook (todo "funciona") -------------------------------------
df = datos.dropna()                                          # nulos borrados sin preguntar
X = pd.get_dummies(df.drop(columns=["default_90d", "fecha_solicitud"]), dtype=float)
y = df["default_90d"]                                        # ...incluye dias_mora_actual
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)  # split aleatorio
modelo = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=1).fit(X_tr, y_tr)
p = modelo.predict_proba(X_te)[:, 1]
importancia = pd.Series(modelo.feature_importances_, index=X.columns).nlargest(3)

# --- Llega a producción: 3,000 solicitudes nuevas ---------------------------------------
nuevas = trimestre("estable")
y_real = nuevas["default_90d"].values
entrada = nuevas.assign(dias_mora_actual=0)      # al decidir, la mora todavía NO existe
p_prod = modelo.predict_proba(pd.get_dummies(entrada.drop(columns=["default_90d", "fecha_solicitud"]),
                                             dtype=float).reindex(columns=X.columns, fill_value=0))[:, 1]
aprobados = p_prod < 0.5
regla = nuevas["score_buro"] >= CONFIG["negocio"]["regla_actual_score"]

print("\n  Variables más importantes del modelo:")
for nombre, valor in importancia.items():
    print(f"    {nombre:<26} {valor:.3f}")
print(f"\n  {'':<28}{'NOTEBOOK':>12}{'PRODUCCIÓN':>16}")
print(f"  {'Accuracy':<28}{accuracy_score(y_te, p >= .5):>12.3f}{accuracy_score(y_real, p_prod >= .5):>16.3f}")
print(f"  {'AUC':<28}{roc_auc_score(y_te, p):>12.3f}{roc_auc_score(y_real, p_prod):>16.3f}")
print(f"  {'Tasa de aprobación':<28}{'-':>12}{aprobados.mean():>16.1%}")
print(f"  {'Default en aprobados':<28}{'-':>12}{y_real[aprobados].mean():>16.1%}")
print(f"  {'Utilidad del trimestre':<28}{'-':>12}{'S/ ' + format(round(utilidad(y_real, aprobados, nuevas['monto_solicitado'])), ','):>16}")
print(f"  {'Regla actual (score ≥ 600)':<28}{'-':>12}{'S/ ' + format(round(utilidad(y_real, regla, nuevas['monto_solicitado'])), ','):>16}")
print("\n  ☠️  Causa de muerte: dias_mora_actual solo existe DESPUÉS de dar el crédito (fuga de")
print("      información), split aleatorio y accuracy como métrica. Siguiente: make paso2\n")
