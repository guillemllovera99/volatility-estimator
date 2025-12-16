import numpy as np
import pandas as pd
import pytest

from volest.features.returns import ReturnsConfig, compute_returns


def test_log_returns_basic():
    s = pd.Series([100.0, 101.0, 99.0], index=pd.date_range("2020-01-01", periods=3))
    r = compute_returns(s, ReturnsConfig(method="log", dropna=False))
    assert len(r) == 3
    assert np.isnan(r.iloc[0])
    # log(101/100), log(99/101)
    assert np.isclose(r.iloc[1], np.log(101.0 / 100.0))
    assert np.isclose(r.iloc[2], np.log(99.0 / 101.0))


def test_simple_returns_basic():
    s = pd.Series([100.0, 101.0, 99.0], index=pd.date_range("2020-01-01", periods=3))
    r = compute_returns(s, ReturnsConfig(method="simple", dropna=False))
    assert np.isnan(r.iloc[0])
    assert np.isclose(r.iloc[1], 0.01)
    assert np.isclose(r.iloc[2], (99.0 / 101.0) - 1.0)


def test_non_positive_prices_rejected():
    s = pd.Series([100.0, 0.0, 101.0], index=pd.date_range("2020-01-01", periods=3))
    with pytest.raises(ValueError):
        compute_returns(s, ReturnsConfig(method="log"))


def test_method_validation():
    s = pd.Series([100.0, 101.0], index=pd.date_range("2020-01-01", periods=2))
    with pytest.raises(ValueError):
        compute_returns(s, ReturnsConfig(method="wat"))
