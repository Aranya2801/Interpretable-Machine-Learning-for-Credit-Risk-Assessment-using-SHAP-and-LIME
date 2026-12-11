"""The models compared in the experiments.

All of them take the encoded attribute matrix from `data.encode` and return
P(bad). Keeping one input format means LIME, the SHAP explainers and the
deletion test can treat every model as the same kind of black box.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import data


def _logreg(C: float) -> LogisticRegression:
    # scikit-learn 1.10 renamed C to alpha = 1/C
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, max_iter=5000)
    return LogisticRegression(C=C, max_iter=5000)


class Logit:
    """L2 logistic regression on one-hot categoricals and scaled numerics."""

    name = "logit"

    def __init__(self, C: float = 0.1):
        self.C = C

    def fit(self, X, y, sample_weight=None):
        onehot = OneHotEncoder(
            categories=[list(range(len(data.CATEGORIES[a]))) for a in data.CATEGORICAL],
            handle_unknown="ignore",
            sparse_output=False,
        )
        self.pre_ = ColumnTransformer(
            [("cat", onehot, data.CAT_IDX), ("num", StandardScaler(), data.NUM_IDX)]
        )
        Z = self.pre_.fit_transform(X)
        self.clf_ = _logreg(self.C)
        self.clf_.fit(Z, y, sample_weight=sample_weight)

        # which attribute each transformed column came from
        groups = []
        for a in data.CATEGORICAL:
            groups += [data.ATTRIBUTES.index(a)] * len(data.CATEGORIES[a])
        groups += data.NUM_IDX
        self.col_attr_ = np.array(groups)
        return self

    def transform(self, X):
        return self.pre_.transform(X)

    def decision_function(self, X):
        return self.clf_.decision_function(self.transform(X))

    def predict_proba(self, X):
        return self.clf_.predict_proba(self.transform(X))[:, 1]


class GBM:
    """LightGBM with native categorical splits.

    Small, slow-learning trees. 1000 rows is not much: with LightGBM's
    defaults the cross-validated AUC drops from about 0.80 to 0.77.
    """

    name = "gbm"

    def __init__(self, seed: int = 0, **overrides):
        self.params = dict(
            n_estimators=400,
            learning_rate=0.02,
            num_leaves=6,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=2.0,
            cat_smooth=20,
            min_data_per_group=25,
            max_cat_threshold=8,
            n_jobs=1,
            verbose=-1,
            random_state=seed,
        )
        self.params.update(overrides)

    def fit(self, X, y, sample_weight=None):
        self.clf_ = LGBMClassifier(**self.params)
        self.clf_.fit(X, y, sample_weight=sample_weight, categorical_feature=data.CAT_IDX)
        return self

    @property
    def booster(self):
        return self.clf_.booster_

    def decision_function(self, X):
        return self.booster.predict(np.asarray(X, dtype=float), raw_score=True)

    def predict_proba(self, X):
        return 1.0 / (1.0 + np.exp(-self.decision_function(X)))


class Forest:
    """Random forest on the integer codes. Only used as an extra baseline in e1."""

    name = "forest"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        self.clf_ = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features=0.3,
            n_jobs=1,
            random_state=self.seed,
        )
        self.clf_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(X)[:, 1]

    def decision_function(self, X):
        p = np.clip(self.predict_proba(X), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


MODELS = {"logit": Logit, "gbm": GBM, "forest": Forest}


def make(name: str, seed: int = 0):
    if name == "logit":
        return Logit()
    return MODELS[name](seed=seed)
