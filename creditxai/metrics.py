"""Agreement and stability measures for attribution vectors.

The agreement metrics follow Krishna et al. (2022), "The Disagreement
Problem in Explainable Machine Learning". Features are ranked by absolute
attribution; k is the number of top features compared.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import data


def top_k(a, k: int) -> np.ndarray:
    # stable sort so ties break the same way every time
    return np.argsort(-np.abs(a), kind="stable")[:k]


def feature_agreement(a, b, k: int) -> float:
    """Share of the top-k features that both explanations have in their top-k."""
    return len(set(top_k(a, k)) & set(top_k(b, k))) / k


def rank_agreement(a, b, k: int) -> float:
    """Share of top-k positions holding the same feature in both."""
    return float(np.mean(top_k(a, k) == top_k(b, k)))


def sign_agreement(a, b, k: int) -> float:
    """Share of top-k features that are in both top-k sets with the same sign."""
    common = set(top_k(a, k)) & set(top_k(b, k))
    return sum(np.sign(a[j]) == np.sign(b[j]) for j in common) / k


def rank_correlation(a, b) -> float:
    """Spearman correlation of the |attribution| rankings over all features."""
    rho = spearmanr(np.abs(a), np.abs(b)).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def reason_codes(a, k: int = 4) -> list[int]:
    """The k attributes pushing hardest towards a decline.

    Under ECOA / Regulation B a declined applicant gets the principal reasons
    for the decision, and the official commentary says more than four is not
    meaningful, hence k = 4. Only positive attributions count: a feature that
    helped the applicant is not a reason for declining them.
    """
    order = np.argsort(-np.asarray(a), kind="stable")
    return [int(j) for j in order[:k] if a[j] > 0]


def jaccard(s, t) -> float:
    s, t = set(s), set(t)
    if not s and not t:
        return 1.0
    return len(s & t) / len(s | t)


def expected_cost(y, p, threshold: float = data.COST_THRESHOLD) -> float:
    """Average misclassification cost per applicant with the German credit
    cost matrix (bad accepted = 5, good declined = 1)."""
    decline = p > threshold
    fn = np.sum((y == 1) & ~decline)
    fp = np.sum((y == 0) & decline)
    return float((data.COST_FN * fn + data.COST_FP * fp) / len(y))


def scores(y, p) -> dict:
    return {
        "auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "cost": expected_cost(y, p),
        "decline_rate": float(np.mean(p > data.COST_THRESHOLD)),
    }


def corrected_ttest(diffs, n_train: int, n_test: int):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV.

    The plain paired t-test is far too optimistic with repeated k-fold
    because the training sets overlap. Returns (t, two-sided p).
    """
    from scipy.stats import t as t_dist

    d = np.asarray(diffs, dtype=float)
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / n + n_test / n_train) * var)
    p = 2 * t_dist.sf(abs(t), df=n - 1)
    return float(t), float(p)
