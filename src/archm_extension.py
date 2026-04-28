from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .pairs_trading import total_least_squares


def build_spread_series(
    prices: pd.DataFrame,
    left_symbol: str,
    right_symbol: str,
    alpha: float,
    beta: float,
) -> pd.Series:
    """Build the cointegration residual series for a pair."""
    frame = prices[[left_symbol, right_symbol]].dropna()
    spread = frame[left_symbol] - (alpha + beta * frame[right_symbol])
    spread.name = f"{left_symbol}__{right_symbol}_spread"
    return spread


def build_static_spread_from_window(
    prices: pd.DataFrame,
    left_symbol: str,
    right_symbol: str,
    end_date: str | pd.Timestamp,
    formation_window: int = 52,
) -> dict[str, Any]:
    """Estimate a fixed TLS hedge ratio over a window and return the spread."""
    end_timestamp = pd.Timestamp(end_date)
    window = prices.loc[:end_timestamp, [left_symbol, right_symbol]].tail(formation_window).dropna()
    tls = total_least_squares(window[left_symbol], window[right_symbol])
    spread = build_spread_series(
        prices=window,
        left_symbol=left_symbol,
        right_symbol=right_symbol,
        alpha=float(tls["alpha"]),
        beta=float(tls["beta"]),
    )
    return {
        "alpha": float(tls["alpha"]),
        "beta": float(tls["beta"]),
        "spread": spread,
    }


def fit_arch_in_mean(
    series: pd.Series,
    lags: int = 1,
    arch_lags: int = 1,
    form: str = "vol",
) -> Any:
    """
    Fit an ARCH-in-Mean model.

    The implementation uses the `arch` package and keeps the import inside the
    function so the rest of the project remains importable even if the optional
    dependency has not been installed yet.
    """
    try:
        from arch.univariate import ARCH, ARCHInMean, Normal
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError(
            "The optional dependency 'arch' is required for the ARCH-M notebook. "
            "Run `uv sync` to install the project dependencies."
        ) from exc

    clean = series.dropna().astype(float)
    model = ARCHInMean(
        y=100.0 * clean,
        lags=lags,
        volatility=ARCH(p=arch_lags),
        distribution=Normal(),
        rescale=False,
        form=form,
    )
    return model.fit(disp="off")
