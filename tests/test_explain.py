import numpy as np
import pytest

from creditxai import data, explain


def test_linear_shap_is_additive(dataset, split, logit):
    tr, te = split
    bg = dataset.X[tr][:100]
    X = dataset.X[te][:20]
    phi = explain.linear_shap(logit, X, bg)
    base = logit.decision_function(bg).mean()
    np.testing.assert_allclose(phi.sum(axis=1) + base, logit.decision_function(X), atol=1e-8)


def test_permutation_shap_matches_exact_on_logit(dataset, split, logit):
    # the logit is additive in the attributes, so sampled interventional
    # SHAP has to land on the closed form exactly
    tr, te = split
    bg = dataset.X[tr][:50]
    X = dataset.X[te][:5]
    exact = explain.linear_shap(logit, X, bg)
    sampled = explain.permutation_shap(logit, X, bg, seed=3, max_evals=200)
    np.testing.assert_allclose(sampled, exact, atol=1e-8)


def test_tree_shap_is_additive(dataset, split, gbm):
    _, te = split
    X = dataset.X[te][:30]
    phi = explain.tree_shap(gbm, X)
    contrib = gbm.booster.predict(X, pred_contrib=True)
    np.testing.assert_allclose(phi.sum(axis=1) + contrib[:, -1], gbm.decision_function(X), atol=1e-8)


def test_tree_shap_matches_shap_library(dataset, split, gbm):
    shap = pytest.importorskip("shap")
    _, te = split
    X = dataset.X[te][:10]
    ours = explain.tree_shap(gbm, X)
    theirs = np.asarray(shap.TreeExplainer(gbm.booster).shap_values(X))
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_lime_shape_and_seed(dataset, split, gbm):
    tr, te = split
    lime = explain.Lime(dataset.X[tr], seed=0)
    x = dataset.X[te][0]
    lime.reseed(5)
    a = lime.explain(gbm, x, num_samples=500)
    assert a.shape == (len(data.ATTRIBUTES),)
    lime.explain(gbm, dataset.X[te][1], num_samples=500)  # move the generators on
    lime.reseed(5)
    b = lime.explain(gbm, x, num_samples=500)
    np.testing.assert_allclose(a, b)
    lime.reseed(6)
    c = lime.explain(gbm, x, num_samples=500)
    assert not np.allclose(a, c)


def test_lime_nodisc_runs(dataset, split, logit):
    tr, te = split
    lime = explain.Lime(dataset.X[tr], discretize=False, seed=1)
    a = lime.explain(logit, dataset.X[te][3], num_samples=500)
    assert np.isfinite(a).all()
