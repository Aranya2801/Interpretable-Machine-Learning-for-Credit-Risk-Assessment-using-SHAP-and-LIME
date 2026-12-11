"""Attribution methods, all returning one value per original attribute.

Conventions:
- positive = pushes towards default (bad credit), i.e. towards a decline
- SHAP values are in log-odds, LIME weights are in probability units.
  Only rankings and signs are compared across methods, never raw sizes.

Methods
-------
linear_shap      exact interventional SHAP for `models.Logit`. For a model
                 that is additive in the attributes, the Shapley value of an
                 attribute is just its own term minus its average over the
                 background data, so no sampling is needed. This is the
                 ground truth used in e2.
tree_shap        TreeSHAP (path-dependent) for `models.GBM`, via LightGBM's
                 own pred_contrib. Same numbers as shap.TreeExplainer.
permutation_shap interventional SHAP for any model, sampled with
                 shap.PermutationExplainer. Note: shap's interventional
                 TreeExplainer fails its additivity check on LightGBM models
                 with categorical splits (shap 0.54), so this is how we get
                 interventional values for the GBM.
lime             LIME tabular explainer on the same 20 attributes.
"""

from __future__ import annotations

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import data


def linear_shap(model, X, background) -> np.ndarray:
    Z = model.transform(X)
    Zbg = model.transform(background)
    w = model.clf_.coef_.ravel()
    contrib = (Z - Zbg.mean(axis=0)) * w
    out = np.zeros((len(X), len(data.ATTRIBUTES)))
    for j in range(len(data.ATTRIBUTES)):
        out[:, j] = contrib[:, model.col_attr_ == j].sum(axis=1)
    return out


def tree_shap(model, X) -> np.ndarray:
    contrib = model.booster.predict(np.asarray(X, dtype=float), pred_contrib=True)
    return contrib[:, :-1]


def permutation_shap(model, X, background, seed: int = 0, max_evals: int = 500):
    explainer = shap.PermutationExplainer(
        model.decision_function,
        shap.maskers.Independent(background, max_samples=len(background)),
        seed=seed,
    )
    return explainer(np.atleast_2d(X), max_evals=max_evals, silent=True).values


class Lime:
    """Thin wrapper so that every call returns a dense (20,) vector.

    LIME only reports the features it selected, so we ask for all 20.
    `score` is the R^2 of LIME's weighted linear surrogate on its own samples,
    which LIME calls the explanation score.
    """

    def __init__(
        self,
        X_train,
        discretize: bool = True,
        kernel_width: float | None = None,
        seed: int = 0,
    ):
        self.explainer = LimeTabularExplainer(
            np.asarray(X_train, dtype=float),
            mode="classification",
            feature_names=data.ATTRIBUTES,
            categorical_features=data.CAT_IDX,
            discretize_continuous=discretize,
            discretizer="quartile",
            kernel_width=kernel_width,
            random_state=seed,
        )
        self.discretize = discretize

    def reseed(self, seed: int):
        # LIME keeps three generators: the explainer's (sampling categories
        # and normals), the discretizer's (sampling values inside a bin) and
        # LimeBase's. Resetting only the first is not enough to reproduce a run.
        ex = self.explainer
        ex.random_state = np.random.RandomState(seed)
        ex.base.random_state = ex.random_state
        if ex.discretizer is not None:
            ex.discretizer.random_state = ex.random_state

    def explain(self, model, x, num_samples: int = 5000):
        def proba(Z):
            p = model.predict_proba(Z)
            return np.c_[1 - p, p]

        exp = self.explainer.explain_instance(
            np.asarray(x, dtype=float),
            proba,
            num_features=len(data.ATTRIBUTES),
            labels=(1,),
            num_samples=num_samples,
        )
        w = np.zeros(len(data.ATTRIBUTES))
        for j, weight in exp.local_exp[1]:
            w[j] = weight
        if not self.discretize:
            # Without discretisation the surrogate is linear in the scaled
            # numeric value, so the contribution is weight * scaled value
            # (relative to the training mean, like SHAP). Categorical
            # features stay as "is the applicant's category" indicators.
            sc = self.explainer.scaler
            for j in data.NUM_IDX:
                w[j] *= (x[j] - sc.mean_[j]) / sc.scale_[j]
        self.last_score = exp.score
        return w
