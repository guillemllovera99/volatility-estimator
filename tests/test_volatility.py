import numpy as np
import pandas as pd
import pytest

from volest.features.volatility import ewma_volatility, rolling_volatility, realized_volatility


def test_rolling_vol_columns_exist():
    r = pd.Series(np.random.randn(300) / 100, index=pd.date_range("2020-01-01", periods=300))
    vol = rolling_volatility(r, windows=(20, 60, 120))
    assert set(vol.columns) == {"vol_20", "vol_60", "vol_120"}


def test_rolling_vol_has_nans_at_start():
    r = pd.Series(np.random.randn(50) / 100, index=pd.date_range("2020-01-01", periods=50))
    vol20 = rolling_volatility(r, windows=(20,))["vol_20"]
    assert vol20.isna().sum() >= 19


def test_ewma_vol_is_positive():
    r = pd.Series(np.random.randn(200) / 100, index=pd.date_range("2020-01-01", periods=200))
    v = ewma_volatility(r, lam=0.94)
    assert (v > 0).all()


def test_ewma_lambda_validation():
    r = pd.Series(np.random.randn(50) / 100, index=pd.date_range("2020-01-01", periods=50))
    with pytest.raises(ValueError):
        ewma_volatility(r, lam=1.0)
    with pytest.raises(ValueError):
        ewma_volatility(r, lam=0.0)


def test_realized_vol_window_validation():
    r = pd.Series(np.random.randn(10) / 100, index=pd.date_range("2020-01-01", periods=10))
    with pytest.raises(ValueError):
        realized_volatility(r, window=1)
