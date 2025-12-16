from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VolatilityConfig:
    """
    Configuration for realized volatility estimation from returns.
    """
    annualization_factor: int = 252  # trading days per year
    ddof: int = 1                    # sample std by default
    min_periods: Optional[int] = None


def annualize_sigma(sigma: pd.Series, annualization_factor: int = 252) -> pd.Series:
    """
    Convert daily volatility (std of daily returns) to annualized volatility.
    """
    out = sigma * np.sqrt(annualization_factor)
    out.name = sigma.name
    return out


def rolling_volatility(
    returns: pd.Series,
    windows: Iterable[int] = (20, 60, 120),
    config: Optional[VolatilityConfig] = None,
    prefix: str = "vol",
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Compute rolling realized volatility from a return series for multiple windows.

    Parameters
    ----------
    returns:
        Return series (typically log returns).
    windows:
        Rolling window sizes in observations (trading days).
    config:
        VolatilityConfig.
    prefix:
        Prefix for column names.
    annualize:
        If True, multiplies by sqrt(annualization_factor).

    Returns
    -------
    pd.DataFrame:
        Columns like vol_20, vol_60, vol_120 aligned to returns index.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if returns.empty:
        raise ValueError("returns is empty")

    cfg = config or VolatilityConfig()
    r = pd.to_numeric(returns.sort_index(), errors="coerce")

    out = {}
    for w in windows:
        minp = cfg.min_periods if cfg.min_periods is not None else w
        sig = r.rolling(window=w, min_periods=minp).std(ddof=cfg.ddof)
        if annualize:
            sig = annualize_sigma(sig, cfg.annualization_factor)
        sig.name = f"{prefix}_{w}"
        out[sig.name] = sig

    return pd.DataFrame(out)


def ewma_volatility(
    returns: pd.Series,
    lam: float = 0.94,
    config: Optional[VolatilityConfig] = None,
    name: str = "vol_ewma",
    annualize: bool = True,
) -> pd.Series:
    """
    EWMA volatility (RiskMetrics-style) from returns.

    Uses exponentially weighted variance recursion:
        v_t = lam * v_{t-1} + (1-lam) * r_t^2
        sigma_t = sqrt(v_t)

    Parameters
    ----------
    returns:
        Return series (typically log returns).
    lam:
        Decay factor in (0,1). Higher = slower decay.
    config:
        VolatilityConfig (annualization_factor used if annualize=True).
    name:
        Output series name.
    annualize:
        If True, multiplies by sqrt(annualization_factor).

    Returns
    -------
    pd.Series:
        EWMA volatility series aligned to returns index.
    """
    if not (0.0 < lam < 1.0):
        raise ValueError("lam must be in (0,1)")
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if returns.empty:
        raise ValueError("returns is empty")

    cfg = config or VolatilityConfig()
    r = pd.to_numeric(returns.sort_index(), errors="coerce").dropna()

    # initialize variance with unconditional sample variance (simple, robust)
    v0 = float(r.var(ddof=cfg.ddof))
    v = np.empty(len(r), dtype=float)
    v[0] = v0

    r2 = (r.values ** 2)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1.0 - lam) * r2[i]

    sigma = pd.Series(np.sqrt(v), index=r.index, name=name)
    if annualize:
        sigma = annualize_sigma(sigma, cfg.annualization_factor)
        sigma.name = name
    return sigma


def realized_volatility(
    returns: pd.Series,
    window: int,
    config: Optional[VolatilityConfig] = None,
    annualize: bool = True,
    name: str = "rv",
) -> pd.Series:
    """
    Realized volatility as sqrt(sum r_t^2) over a rolling window.
    Often used as a realized vol proxy (especially for intraday returns; for daily it's similar scale).

    Parameters
    ----------
    returns:
        Return series.
    window:
        Window length.
    config:
        VolatilityConfig.
    annualize:
        If True, scales by sqrt(annualization_factor).
    name:
        Output series name.

    Returns
    -------
    pd.Series
    """
    if window <= 1:
        raise ValueError("window must be > 1")
    cfg = config or VolatilityConfig()
    r = pd.to_numeric(returns.sort_index(), errors="coerce")
    rv = np.sqrt((r ** 2).rolling(window=window, min_periods=window).sum())
    rv.name = name
    if annualize:
        rv = rv * np.sqrt(cfg.annualization_factor)
        rv.name = name
    return rv
