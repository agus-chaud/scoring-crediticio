"""Score raw loan applications using the released PD, EAD and LGD artefact."""

import argparse

import pandas as pd

from api.scoring import scoring_df


parser = argparse.ArgumentParser(description="Score raw credit-risk records.")
parser.add_argument("--input", required=True, help="CSV with raw loan records")
parser.add_argument("--output", required=True, help="CSV path for scoring results")
args = parser.parse_args()

input_df = pd.read_csv(args.input)
scoring_df(input_df).to_csv(args.output, index=False)
