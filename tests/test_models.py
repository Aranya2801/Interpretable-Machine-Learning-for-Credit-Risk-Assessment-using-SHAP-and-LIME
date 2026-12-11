import numpy as np
from sklearn.metrics import roc_auc_score

from creditxai import models


def test_models_beat_chance(dataset, split, logit, gbm):
    _, te = split
    for m in (logit, gbm):
        p = m.predict_proba(dataset.X[te])
        assert p.shape == (len(te),)
        assert ((p > 0) & (p < 1)).all()
        assert roc_auc_score(dataset.y[te], p) > 0.7


def test_logit_column_groups(logit):
    # every transformed column belongs to exactly one of the 20 attributes
    assert set(logit.col_attr_) == set(range(20))


def test_gbm_deterministic(dataset, split):
    tr, te = split
    a = models.GBM(seed=1, n_estimators=50).fit(dataset.X[tr], dataset.y[tr])
    b = models.GBM(seed=1, n_estimators=50).fit(dataset.X[tr], dataset.y[tr])
    np.testing.assert_array_equal(a.predict_proba(dataset.X[te]), b.predict_proba(dataset.X[te]))
