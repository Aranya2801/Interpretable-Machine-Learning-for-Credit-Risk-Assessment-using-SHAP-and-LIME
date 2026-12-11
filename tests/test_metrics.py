import numpy as np
import pytest

from creditxai import metrics


def test_top_k_and_agreement():
    a = np.array([0.5, -0.4, 0.1, 0.0])
    b = np.array([0.6, 0.0, -0.3, 0.2])
    assert list(metrics.top_k(a, 2)) == [0, 1]
    assert metrics.feature_agreement(a, b, 2) == 0.5
    assert metrics.rank_agreement(a, b, 2) == 0.5
    assert metrics.sign_agreement(a, b, 2) == 0.5
    assert metrics.feature_agreement(a, a, 3) == 1.0


def test_sign_disagreement_counts():
    a = np.array([1.0, 0.5, 0.0])
    b = np.array([-1.0, 0.5, 0.0])
    assert metrics.feature_agreement(a, b, 2) == 1.0
    assert metrics.sign_agreement(a, b, 2) == 0.5


def test_reason_codes_only_positive():
    a = np.array([0.3, -2.0, 0.1, 0.0, 0.5])
    assert metrics.reason_codes(a, 4) == [4, 0, 2]
    assert metrics.reason_codes(-np.abs(a), 4) == []


def test_jaccard():
    assert metrics.jaccard([], []) == 1.0
    assert metrics.jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)


def test_expected_cost():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.5, 0.05])
    # one bad accepted (5) and one good declined (1)
    assert metrics.expected_cost(y, p) == pytest.approx(6 / 4)


def test_corrected_ttest_is_more_conservative():
    from scipy.stats import ttest_1samp

    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.02, 50)
    _, p_naive = ttest_1samp(d, 0)
    _, p_corr = metrics.corrected_ttest(d, 800, 200)
    assert p_corr > p_naive
