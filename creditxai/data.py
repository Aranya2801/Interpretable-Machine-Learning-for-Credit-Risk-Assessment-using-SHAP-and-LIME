"""Loading and encoding the Statlog German Credit data.

Everything downstream works on the 20 original attributes, not on one-hot
columns. Reason codes on an adverse action notice talk about "checking
account status", not about "status_A12", so the explanations have to live
at that level too.

`X` is a float matrix with one column per attribute. Categorical attributes
hold an integer code (index into `CATEGORIES[name]`), numeric attributes
hold the raw value. LightGBM and LIME both take this matrix directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "german.data"

# column order of german.data
ATTRIBUTES = [
    "checking",
    "duration",
    "credit_history",
    "purpose",
    "amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_plans",
    "housing",
    "n_credits",
    "job",
    "n_dependents",
    "telephone",
    "foreign_worker",
]

NUMERIC = [
    "duration",
    "amount",
    "installment_rate",
    "residence_since",
    "age",
    "n_credits",
    "n_dependents",
]

# Short readable labels for the UCI codes. Used for reason codes and plots.
CODE_LABELS = {
    "checking": {
        "A11": "< 0 DM",
        "A12": "0-200 DM",
        "A13": ">= 200 DM",
        "A14": "no account",
    },
    "credit_history": {
        "A30": "no credits / all paid",
        "A31": "all paid at this bank",
        "A32": "existing paid so far",
        "A33": "past delays",
        "A34": "critical account",
    },
    "purpose": {
        "A40": "new car",
        "A41": "used car",
        "A42": "furniture",
        "A43": "radio/TV",
        "A44": "appliances",
        "A45": "repairs",
        "A46": "education",
        "A48": "retraining",
        "A49": "business",
        "A410": "other",
    },
    "savings": {
        "A61": "< 100 DM",
        "A62": "100-500 DM",
        "A63": "500-1000 DM",
        "A64": ">= 1000 DM",
        "A65": "unknown / none",
    },
    "employment": {
        "A71": "unemployed",
        "A72": "< 1 yr",
        "A73": "1-4 yrs",
        "A74": "4-7 yrs",
        "A75": ">= 7 yrs",
    },
    "personal_status": {
        "A91": "male div/sep",
        "A92": "female div/sep/mar",
        "A93": "male single",
        "A94": "male mar/wid",
        "A95": "female single",
    },
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {
        "A121": "real estate",
        "A122": "savings/insurance",
        "A123": "car/other",
        "A124": "none known",
    },
    "other_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "free"},
    "job": {
        "A171": "unskilled non-res",
        "A172": "unskilled res",
        "A173": "skilled",
        "A174": "management/self-emp",
    },
    "telephone": {"A191": "no", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

PRETTY_NAMES = {
    "checking": "checking account",
    "duration": "loan duration",
    "credit_history": "credit history",
    "purpose": "loan purpose",
    "amount": "loan amount",
    "savings": "savings",
    "employment": "employment length",
    "installment_rate": "installment rate",
    "personal_status": "personal status/sex",
    "other_debtors": "other debtors",
    "residence_since": "years at residence",
    "property": "property",
    "age": "age",
    "other_plans": "other installment plans",
    "housing": "housing",
    "n_credits": "existing credits",
    "job": "job",
    "n_dependents": "dependents",
    "telephone": "telephone",
    "foreign_worker": "foreign worker",
}

CATEGORICAL = [a for a in ATTRIBUTES if a not in NUMERIC]
CATEGORIES = {a: list(CODE_LABELS[a].keys()) for a in CATEGORICAL}
CAT_IDX = [ATTRIBUTES.index(a) for a in CATEGORICAL]
NUM_IDX = [ATTRIBUTES.index(a) for a in NUMERIC]

# Cost matrix that ships with the dataset: calling a bad loan good costs 5,
# calling a good loan bad costs 1. Under calibrated probabilities the
# cost-minimising rule is "decline if P(bad) > 1/6".
COST_FN = 5.0
COST_FP = 1.0
COST_THRESHOLD = COST_FP / (COST_FP + COST_FN)


@dataclass
class Dataset:
    X: np.ndarray  # (n, 20) encoded attributes
    y: np.ndarray  # 1 = bad credit (default), 0 = good
    raw: pd.DataFrame  # the original codes, for display

    @property
    def n(self) -> int:
        return len(self.y)


def load(path: str | Path = DATA_PATH) -> Dataset:
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=ATTRIBUTES + ["target"])
    if len(raw) != 1000:
        raise ValueError(f"expected 1000 rows in {path}, got {len(raw)}")
    y = (raw.pop("target") == 2).astype(int).to_numpy()
    return Dataset(X=encode(raw), y=y, raw=raw)


def encode(raw: pd.DataFrame) -> np.ndarray:
    X = np.empty((len(raw), len(ATTRIBUTES)), dtype=float)
    for j, a in enumerate(ATTRIBUTES):
        if a in NUMERIC:
            X[:, j] = raw[a].astype(float).to_numpy()
        else:
            lookup = {c: i for i, c in enumerate(CATEGORIES[a])}
            try:
                X[:, j] = raw[a].map(lookup).astype(float).to_numpy()
            except (TypeError, ValueError) as err:
                raise ValueError(f"unknown code in column {a}") from err
            if np.isnan(X[:, j]).any():
                raise ValueError(f"unknown code in column {a}")
    return X


def describe_value(attr: str, value: float) -> str:
    """Human readable value of one attribute, e.g. 'checking account: < 0 DM'."""
    if attr in NUMERIC:
        v = int(value) if float(value).is_integer() else round(value, 2)
        unit = {"duration": " months", "amount": " DM", "age": " years"}.get(attr, "")
        return f"{PRETTY_NAMES[attr]}: {v}{unit}"
    code = CATEGORIES[attr][int(value)]
    return f"{PRETTY_NAMES[attr]}: {CODE_LABELS[attr][code]}"


def age_group(X: np.ndarray, cutoff: int = 25) -> np.ndarray:
    """1 for applicants aged <= cutoff. 25 is the usual split in the fairness
    literature for this dataset (Kamiran & Calders 2009)."""
    return (X[:, ATTRIBUTES.index("age")] <= cutoff).astype(int)
