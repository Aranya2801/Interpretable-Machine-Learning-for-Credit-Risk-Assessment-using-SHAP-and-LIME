import numpy as np
import pandas as pd
import pytest

from creditxai import data


def test_shape_and_target(dataset):
    assert dataset.X.shape == (1000, 20)
    # 300 bad loans, 700 good ones
    assert dataset.y.sum() == 300


def test_codes_round_trip(dataset):
    for j, a in enumerate(data.ATTRIBUTES):
        if a in data.CATEGORICAL:
            codes = [data.CATEGORIES[a][int(v)] for v in dataset.X[:, j]]
            assert codes == dataset.raw[a].tolist()


def test_unknown_code_rejected(dataset):
    raw = dataset.raw.head(3).copy()
    raw.loc[0, "purpose"] = "A47"  # documented but never used in the data
    with pytest.raises(ValueError):
        data.encode(raw)


def test_describe_value():
    j = data.ATTRIBUTES.index("checking")
    assert data.describe_value("checking", 0) == "checking account: < 0 DM"
    assert data.describe_value("duration", 24.0) == "loan duration: 24 months"
    assert j == 0


def test_cost_threshold():
    assert data.COST_THRESHOLD == pytest.approx(1 / 6)


def test_age_group(dataset):
    g = data.age_group(dataset.X)
    age = dataset.X[:, data.ATTRIBUTES.index("age")]
    assert np.all(g == (age <= 25))
    assert isinstance(pd.Series(g).sum(), (int, np.integer))
