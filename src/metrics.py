"""Métricas y gráficas compartidas (Integrante 2).

Una sola función de métricas para TODOS los modelos:

    from metrics import evaluar
    r = evaluar(y_val, modelo.predict(X_val), modelo="RandomForest",
                variante="con_z", particion="val")

`y_pred` puede ser un vector de clases (0/1/2 o "GALAXY"/...) o una matriz de
probabilidades (`predict_proba`) o de logits (salida de la red en PyTorch, como
arreglo de NumPy): en ese caso se toma el argmax de cada fila.

Cada llamada guarda (sin duplicar) una fila en resultados/metricas.csv y tres
en resultados/metricas_por_clase.csv, para que el Integrante 5 arme la tabla
final con `leer_resultados()`.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

try:
    from preprocess import CLASES, DIR_RESULTADOS
except ImportError:  # si se importa como paquete: from src.metrics import ...
    from .preprocess import CLASES, DIR_RESULTADOS

# --- Estilo común: mismo color y mismo orden de clases en TODAS las gráficas ---
ORDEN_CLASES = list(CLASES)  # GALAXY, QSO, STAR
COLORES_CLASE = {
    "GALAXY": "#3B6FB6",  # azul
    "QSO": "#B2456E",     # magenta
    "STAR": "#E8A33D",    # ámbar
}
NOMBRES_ES = {"GALAXY": "Galaxia", "QSO": "Cuásar", "STAR": "Estrella"}

_CLAVE = ["modelo", "variante", "particion"]


def _a_enteros(y) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 2:  # probabilidades o one-hot
        return y.argmax(axis=1)
    if y.dtype.kind in "OUS":  # etiquetas de texto
        mapa = {c: i for i, c in enumerate(CLASES)}
        return np.array([mapa[v] for v in y])
    return y.astype(int)


def especificidad_por_clase(cm: np.ndarray) -> np.ndarray:
    """Uno contra el resto: TN / (TN + FP) para cada clase."""
    cm = np.asarray(cm)
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    return tn / (tn + fp)


def evaluar(y_true, y_pred, modelo: str, variante: str, particion: str,
            guardar: bool = True, mostrar: bool = True) -> dict:
    """Calcula todas las métricas de la actividad.

    Parámetros
    ----------
    modelo    : nombre corto, p. ej. "MLP", "RandomForest", "LogReg".
    variante  : "con_z" o "sin_z" (con o sin redshift).
    particion : "train", "val" o "test".

    Devuelve dict con:
      resumen   -> pd.Series: accuracy, balanced_accuracy, precision/recall/
                   specificity/f1 macro
      por_clase -> pd.DataFrame: precision, recall, specificity, f1, soporte
      matriz    -> np.ndarray 3x3 (filas = real, columnas = predicho)
    """
    yt, yp = _a_enteros(y_true), _a_enteros(y_pred)
    etiquetas = np.arange(len(CLASES))

    cm = confusion_matrix(yt, yp, labels=etiquetas)
    prec, rec, f1, sop = precision_recall_fscore_support(
        yt, yp, labels=etiquetas, zero_division=0)
    espec = especificidad_por_clase(cm)

    por_clase = pd.DataFrame({
        "precision": prec, "recall": rec, "specificity": espec, "f1": f1, "soporte": sop,
    }, index=pd.Index(CLASES, name="clase"))

    resumen = pd.Series({
        "accuracy": accuracy_score(yt, yp),
        "balanced_accuracy": balanced_accuracy_score(yt, yp),
        "precision_macro": prec.mean(),
        "recall_macro": rec.mean(),
        "specificity_macro": espec.mean(),
        "f1_macro": f1.mean(),
    }, name=f"{modelo} | {variante} | {particion}")

    if guardar:
        _guardar(resumen, por_clase, modelo, variante, particion)
    if mostrar:
        print(f"== {resumen.name} ==")
        print(resumen.round(4).to_string())
        print(por_clase.round(4).to_string())
    return {"resumen": resumen, "por_clase": por_clase, "matriz": cm}


def _upsert(ruta, nuevo: pd.DataFrame) -> None:
    if ruta.exists():
        viejo = pd.read_csv(ruta)
        clave_nueva = nuevo[_CLAVE].drop_duplicates()
        viejo = viejo.merge(clave_nueva, on=_CLAVE, how="left", indicator=True)
        viejo = viejo[viejo["_merge"] == "left_only"].drop(columns="_merge")
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo.to_csv(ruta, index=False)


def _guardar(resumen, por_clase, modelo, variante, particion) -> None:
    DIR_RESULTADOS.mkdir(exist_ok=True)
    clave = {"modelo": modelo, "variante": variante, "particion": particion}
    fila = pd.DataFrame([{**clave, **resumen.to_dict()}])
    _upsert(DIR_RESULTADOS / "metricas.csv", fila)
    pc = por_clase.reset_index()
    for k, v in reversed(clave.items()):
        pc.insert(0, k, v)
    _upsert(DIR_RESULTADOS / "metricas_por_clase.csv", pc)


def leer_resultados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metricas, metricas_por_clase) acumuladas en resultados/."""
    return (pd.read_csv(DIR_RESULTADOS / "metricas.csv"),
            pd.read_csv(DIR_RESULTADOS / "metricas_por_clase.csv"))


def graficar_matriz_confusion(cm, titulo: str = "", normalizar: bool = True,
                              ax=None, ruta=None):
    """Matriz de confusión con el orden de clases común.

    normalizar=True muestra el % por fila (recall de cada clase) y el conteo debajo.
    """
    cm = np.asarray(cm)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4))
    mostrar = cm / cm.sum(axis=1, keepdims=True) if normalizar else cm
    ax.imshow(mostrar, cmap="Blues", vmin=0, vmax=1 if normalizar else None)
    nombres = [NOMBRES_ES[c] for c in CLASES]
    ax.set_xticks(range(len(CLASES)), nombres)
    ax.set_yticks(range(len(CLASES)), nombres)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    ax.grid(False)
    umbral = mostrar.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            texto = f"{mostrar[i, j]:.1%}\n({cm[i, j]:,})" if normalizar else f"{cm[i, j]:,}"
            ax.text(j, i, texto, ha="center", va="center", fontsize=9,
                    color="white" if mostrar[i, j] > umbral else "black")
    ax.set_title(titulo)
    if ruta is not None:
        plt.tight_layout(); plt.savefig(ruta, dpi=150)
    return ax
