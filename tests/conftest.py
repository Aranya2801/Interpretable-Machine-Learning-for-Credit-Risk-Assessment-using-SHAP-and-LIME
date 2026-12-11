import numpy as np
import pytest

from creditxai import data, models


@pytest.fixture(scope="session")
def dataset():
    return data.load()


@pytest.fixture(scope="session")
def split(dataset):
    rng = np.random.default_rng(0)
    idx = rng.permutation(dataset.n)
    return idx[:800], idx[800:]


@pytest.fixture(scope="session")
def logit(dataset, split):
    tr, _ = split
    return models.Logit().fit(dataset.X[tr], dataset.y[tr])


@pytest.fixture(scope="session")
def gbm(dataset, split):
    tr, _ = split
    return models.GBM(n_estimators=150).fit(dataset.X[tr], dataset.y[tr])
