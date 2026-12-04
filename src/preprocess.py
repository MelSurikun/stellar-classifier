"""Pipeline de preprocesamiento compartido (Integrante 2).

Uso típico (Integrantes 3 y 4):

    from preprocess import preparar_datos
    d = preparar_datos(con_redshift=True, escalar=True)   # red neuronal
    d = preparar_datos(con_redshift=False, escalar=False) # árboles, sin redshift
    d["X_train"], d["y_train"], d["pesos"]  # pesos -> class_weight

Reglas que garantiza este módulo:
- Una sola partición 70/15/15 estratificada (semilla 42), guardada en splits/.
  Nadie vuelve a partir los datos: todos cargan los mismos índices.
- El escalador se ajusta SOLO con train y se aplica igual a val y test.
- Con y sin redshift usan exactamente los mismos índices; solo cambian las columnas.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# --- Rutas (relativas a la raíz del repo, funcionan en local y en Colab) ---
RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RAIZ / "data" / "star_classification.csv"
DIR_SPLITS = RAIZ / "splits"
DIR_FIGS = RAIZ / "figs"
DIR_RESULTADOS = RAIZ / "resultados"

# --- Constantes del proyecto ---
SEMILLA = 42
CLASES = ["GALAXY", "QSO", "STAR"]           # codificación fija: GALAXY=0, QSO=1, STAR=2
CLASE_A_ENTERO = {c: i for i, c in enumerate(CLASES)}

COLS_ID = ["obj_ID", "run_ID", "rerun_ID", "cam_col", "field_ID",
           "spec_obj_ID", "plate", "MJD", "fiber_ID"]
COLS_POS = ["alpha", "delta"]
MAGS = ["u", "g", "r", "i", "z"]
COLORES = ["u_g", "g_r", "r_i", "i_z"]       # u−g, g−r, r−i, i−z
FEATURES_CON_Z = MAGS + COLORES + ["redshift"]
FEATURES_SIN_Z = MAGS + COLORES

UMBRAL_CENTINELA = -1000  # magnitudes reales ~10–33; −9999 = dato faltante


def cargar_crudo() -> pd.DataFrame:
    """Lee el CSV original. Usa data/ y, si no está, lo baja con kagglehub."""
    if RUTA_CSV.exists():
        return pd.read_csv(RUTA_CSV)
    import kagglehub  # en Colab: !pip -q install kagglehub
    ruta = kagglehub.dataset_download("fedesoriano/stellar-classification-dataset-sdss17")
    return pd.read_csv(os.path.join(ruta, "star_classification.csv"))


def filas_centinela(df: pd.DataFrame) -> pd.Series:
    """Máscara booleana de filas con alguna magnitud centinela (< −1000)."""
    return (df[MAGS] < UMBRAL_CENTINELA).any(axis=1)


def agregar_colores(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega los colores astronómicos (restas de magnitudes de filtros vecinos)."""
    df = df.copy()
    df["u_g"] = df["u"] - df["g"]
    df["g_r"] = df["g"] - df["r"]
    df["r_i"] = df["r"] - df["i"]
    df["i_z"] = df["i"] - df["z"]
    return df


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina centinelas, IDs y posición; agrega colores y la etiqueta entera `y`.

    Conserva el índice original del CSV (los archivos de splits/ lo usan).
    """
    df = df.loc[~filas_centinela(df)]
    df = df.drop(columns=COLS_ID + COLS_POS)
    df = agregar_colores(df)
    df["y"] = df["class"].map(CLASE_A_ENTERO).astype(int)
    return df[FEATURES_CON_Z + ["class", "y"]]


def cargar_limpio() -> pd.DataFrame:
    """Atajo: CSV crudo -> limpio."""
    return limpiar(cargar_crudo())


def crear_particion(df: pd.DataFrame, guardar: bool = True) -> dict[str, np.ndarray]:
    """Partición 70/15/15 estratificada por clase con semilla 42.

    Devuelve (y guarda en splits/) los índices ORIGINALES del CSV de cada parte.
    """
    idx = df.index.to_numpy()
    idx_train, idx_resto = train_test_split(
        idx, test_size=0.30, stratify=df["y"], random_state=SEMILLA)
    idx_val, idx_test = train_test_split(
        idx_resto, test_size=0.50, stratify=df.loc[idx_resto, "y"], random_state=SEMILLA)
    particion = {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}

    if guardar:
        DIR_SPLITS.mkdir(exist_ok=True)
        for nombre, ids in particion.items():
            np.save(DIR_SPLITS / f"idx_{nombre}.npy", ids)
        resumen = {
            "semilla": SEMILLA,
            "filas_totales": int(len(df)),
            "clases": CLASES,
            "particiones": {
                nombre: {
                    "n": int(len(ids)),
                    "por_clase": {c: int(n) for c, n in
                                  df.loc[ids, "class"].value_counts().reindex(CLASES).items()},
                }
                for nombre, ids in particion.items()
            },
        }
        with open(DIR_SPLITS / "resumen.json", "w", encoding="utf-8") as f:
            json.dump(resumen, f, indent=2, ensure_ascii=False)
    return particion


def cargar_particion() -> dict[str, np.ndarray]:
    """Lee los índices guardados en splits/."""
    faltan = [n for n in ("train", "val", "test") if not (DIR_SPLITS / f"idx_{n}.npy").exists()]
    if faltan:
        raise FileNotFoundError(
            f"No existen splits/idx_{faltan}.npy. Clona de nuevo el repo; "
            "la partición la crea solo notebooks/02_preprocesamiento.ipynb.")
    return {n: np.load(DIR_SPLITS / f"idx_{n}.npy") for n in ("train", "val", "test")}


def pesos_clase(y: np.ndarray) -> dict[int, float]:
    """class_weight 'balanced' calculado con train: n / (k * n_clase)."""
    clases = np.arange(len(CLASES))
    w = compute_class_weight("balanced", classes=clases, y=np.asarray(y))
    return {int(c): float(p) for c, p in zip(clases, w)}


def preparar_datos(con_redshift: bool = True, escalar: bool = True) -> dict:
    """Punto de entrada único para entrenar modelos.

    Parámetros
    ----------
    con_redshift : True usa las 10 variables; False solo fotometría (9).
    escalar      : True ajusta StandardScaler SOLO con train (necesario para la red).
                   Para árboles no hace falta (cortan por umbrales).

    Devuelve un dict con X_train, X_val, X_test (DataFrames), y_train, y_val,
    y_test (enteros 0/1/2 en el orden de CLASES), features, scaler (o None),
    pesos (class_weight) e idx (índices originales de cada parte).
    """
    df = cargar_limpio()
    idx = cargar_particion()
    features = FEATURES_CON_Z if con_redshift else FEATURES_SIN_Z

    X = {n: df.loc[ids, features] for n, ids in idx.items()}
    y = {n: df.loc[ids, "y"].to_numpy() for n, ids in idx.items()}

    scaler = None
    if escalar:
        scaler = StandardScaler().fit(X["train"])  # solo train
        X = {n: pd.DataFrame(scaler.transform(x), index=x.index, columns=features)
             for n, x in X.items()}

    return {
        "X_train": X["train"], "X_val": X["val"], "X_test": X["test"],
        "y_train": y["train"], "y_val": y["val"], "y_test": y["test"],
        "features": features,
        "scaler": scaler,
        "pesos": pesos_clase(y["train"]),
        "idx": idx,
        "clases": CLASES,
    }
