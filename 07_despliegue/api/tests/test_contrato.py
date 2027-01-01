"""Contrato de la API contra el artefacto real, con los valores que envía el dashboard."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

DEPLOY_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEPLOY_DIR))

from api.main import debug, predict  # noqa: E402
from api.schemas import RegistroEntrada  # noqa: E402
from api.scoring import scoring_df  # noqa: E402

SPEC = json.loads((DEPLOY_DIR / "app" / "idea" / "design_spec.json").read_text(encoding="utf-8"))


def dashboard_record(**changes: object) -> dict[str, object]:
    visible = {name: config["default"] for name, config in SPEC["visible_fields"].items()}
    return {**SPEC["hidden_fields"], **visible, **changes}


def score(**changes: object) -> dict[str, float]:
    return predict([RegistroEntrada.model_validate(dashboard_record(**changes))])[0]


class ContratoTests(unittest.TestCase):
    def test_term_changes_the_score(self) -> None:
        self.assertGreater(score(num_cuotas="60 months")["score_pd"], score(num_cuotas="36 months")["score_pd"])

    def test_term_spelling_does_not_change_the_score(self) -> None:
        self.assertEqual(score(num_cuotas=" 60 months"), score(num_cuotas="60 months"))

    def test_higher_rate_raises_pd(self) -> None:
        self.assertGreater(score(tipo_interes=20)["score_pd"], score(tipo_interes=7)["score_pd"])

    def test_dashboard_range_and_options_are_accepted(self) -> None:
        for name, config in SPEC["visible_fields"].items():
            for value in config.get("options") or [config["min"], config["max"]]:
                with self.subTest(field=name, value=value):
                    RegistroEntrada.model_validate(dashboard_record(**{name: value}))

    def test_invalid_values_are_rejected(self) -> None:
        invalid = {"tipo_interes": 0.15, "rating": "Z", "num_cuotas": "48 months", "ingresos": -5, "vivienda": "CASA", "principal": 0}
        for name, value in invalid.items():
            with self.subTest(field=name), self.assertRaises(ValidationError):
                RegistroEntrada.model_validate(dashboard_record(**{name: value}))

    def test_batch_accepts_integers_and_rejects_fraction_rates(self) -> None:
        whole = dashboard_record(dti=15, porc_uso_revolving=40, tipo_interes=15)
        self.assertEqual(scoring_df(pd.DataFrame([whole])).loc[0, "score_pd"], score()["score_pd"])
        with self.assertRaises(ValueError):
            scoring_df(pd.DataFrame([dashboard_record(tipo_interes=0.15)]))

    def test_published_payloads_are_valid(self) -> None:
        self.assertEqual(debug()["status"], "OK")
        payload = json.loads((DEPLOY_DIR / "api" / "cliente_api" / "payload.json").read_text(encoding="utf-8-sig"))
        self.assertTrue(predict([RegistroEntrada.model_validate(item) for item in payload]))


if __name__ == "__main__":
    unittest.main()
