"""Thin, import-safe scoring engine extracted from the production script."""

from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ARTEFACT_PATH = BASE_DIR / "artefacto_pipeline.pkl"

with ARTEFACT_PATH.open("rb") as stream:
    ARTEFACT = cloudpickle.load(stream)


NUMERIC_COLUMNS = [
    "ingresos", "dti", "num_lineas_credito", "porc_uso_revolving",
    "principal", "tipo_interes", "imp_cuota", "num_derogatorios",
]


def to_training_format(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the number types and the term spelling the models were trained with.

    The encoder ignores unknown categories, so "60 months" without the leading space of the
    source data would be scored as 36 months without any error.
    """
    result = df.copy()
    result[NUMERIC_COLUMNS] = result[NUMERIC_COLUMNS].astype(float)
    result["num_cuotas"] = " " + result["num_cuotas"].str.strip()
    if (result["tipo_interes"] < 1).any():
        raise ValueError("tipo_interes must be a percentage (15 for 15%), not a fraction (0.15).")
    return result


def scoring_df(df: pd.DataFrame) -> pd.DataFrame:
    """Score raw records and always return a DataFrame."""
    models = ARTEFACT["models"]
    df = to_training_format(df)
    result = pd.DataFrame(index=df.index)
    if "id_cliente" in df.columns:
        result["id_cliente"] = df["id_cliente"].values
    result["score_pd"] = models["pd"].predict_proba(df)[:, 1]
    result["score_ead"] = np.clip(models["ead"].predict(df), 0, 1)
    result["score_lgd"] = np.clip(models["lgd"].predict(df), 0, 1)
    result["perdida_esperada_relativa"] = result["score_pd"] * result["score_ead"] * result["score_lgd"]
    return result.reset_index(drop=True)
