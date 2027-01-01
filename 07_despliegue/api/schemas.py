from typing import Annotated, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _strip(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


# The source data writes the term with a leading space (" 36 months"); both spellings are accepted
# here and scoring_df converts them to the one the model was trained with.
Plazo = Annotated[Literal["36 months", "60 months"], BeforeValidator(_strip)]


class RegistroEntrada(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id_cliente: Optional[int] = None
    ingresos_verificados: Literal["Not Verified", "Source Verified", "Verified"]
    vivienda: Literal["MORTGAGE", "RENT", "OWN", "ANY", "NONE", "OTHER"]
    finalidad: Literal[
        "car", "credit_card", "debt_consolidation", "educational", "home_improvement", "house", "major_purchase",
        "medical", "moving", "other", "renewable_energy", "small_business", "vacation", "wedding",
    ]
    num_cuotas: Plazo
    antiguedad_empleo: Literal[
        "desconocido", "< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years",
        "6 years", "7 years", "8 years", "9 years", "10+ years",
    ] = Field(alias="antigüedad_empleo")
    rating: Literal["A", "B", "C", "D", "E", "F", "G"]
    ingresos: float = Field(ge=0)
    dti: float = Field(ge=0)
    num_lineas_credito: float = Field(ge=0)
    porc_uso_revolving: float = Field(ge=0)
    principal: float = Field(gt=0)
    # Annual rate in percentage points, as in training (5.31 to 30.99): 15 means 15%. 0.15 is rejected.
    tipo_interes: float = Field(ge=5, le=31)
    imp_cuota: float = Field(gt=0)
    num_derogatorios: float = Field(ge=0)
    # Employment sector (see 04_scripts/sector_empleo.py); required, never null: send "desconocido" when unknown.
    sector_empleo: Literal[
        "legal", "salud", "educacion", "finanzas", "seguridad_publica", "tecnologia", "transporte",
        "hosteleria", "oficios", "ventas", "administrativo", "direccion", "otros", "desconocido",
    ]


class ScoringSalida(BaseModel):
    id_cliente: Optional[int] = None
    score_pd: float
    score_ead: float
    score_lgd: float
    perdida_esperada_relativa: float
