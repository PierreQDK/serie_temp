from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from .pairs_trading import (
    BacktestConfig,
    compute_performance_metrics,
    pair_return_from_signal,
    precompute_signal_history,
)

DEFAULT_ML_FEATURES = [
    "adf_stat",
    "asr",
    "d_value",
    "positive_d_value",
    "power_stat",
    "log_asr",
    "log_power_stat",
    "residual_last",
    "residual_std",
    "beta",
    "abs_beta",
    "asr_times_positive_d",
    "left_return_4w",
    "right_return_4w",
    "spread_return_gap_4w",
    "left_vol_13w",
    "right_vol_13w",
    "pair_vol_13w",
    "market_return_13w",
    "market_vol_13w",
    "market_drawdown_52w",
]


@dataclass(frozen=True)
class MLRankingConfig:
    """Configuration for the walk-forward ML ranking extension."""

    adf_threshold: float = -2.0
    asr_threshold: float = 2.0
    training_window: int = 156
    min_train_observations: int = 300
    ridge_alpha: float = 10.0
    target_column: str = "target_return"
    feature_columns: tuple[str, ...] = tuple(DEFAULT_ML_FEATURES)


def build_market_regime_features(
    prices: pd.DataFrame,
    weekly_periods_per_year: int = 52,
) -> pd.DataFrame:
    """Build market-level features known at each signal date."""
    returns = prices.pct_change()
    equal_weight_return = returns.mean(axis=1, skipna=True)
    nav = (1.0 + equal_weight_return.fillna(0.0)).cumprod()
    running_peak = nav.rolling(weekly_periods_per_year, min_periods=4).max()

    features = pd.DataFrame(index=prices.index)
    features["market_return_13w"] = nav / nav.shift(13) - 1.0
    features["market_vol_13w"] = equal_weight_return.rolling(13, min_periods=4).std()
    features["market_drawdown_52w"] = nav / running_peak - 1.0
    return features


def _rolling_asset_features(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    returns = prices.pct_change()
    return {
        "return_4w": prices / prices.shift(4) - 1.0,
        "vol_13w": returns.rolling(13, min_periods=4).std() * sqrt(52),
    }


def _safe_scalar(frame: pd.DataFrame, date: pd.Timestamp, column: str) -> float:
    try:
        value = frame.at[date, column]
    except KeyError:
        return np.nan
    return float(value) if pd.notna(value) else np.nan


def add_ml_features(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    market_features: pd.DataFrame,
    asset_features: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Add cross-sectional and regime features to a signal table."""
    if signals.empty:
        return signals.copy()

    output = signals.copy()
    signal_date = pd.Timestamp(output["as_of_date"].iloc[0])

    output["positive_d_value"] = output["d_value"].clip(lower=0.0)
    output["abs_beta"] = output["beta"].abs()
    output["log_asr"] = np.log(output["asr"].clip(lower=1e-12))
    output["log_power_stat"] = np.log(output["power_stat"].replace([np.inf, -np.inf], np.nan).clip(lower=1e-12))
    output["asr_times_positive_d"] = output["asr"] * output["positive_d_value"]

    left_return_4w: list[float] = []
    right_return_4w: list[float] = []
    left_vol_13w: list[float] = []
    right_vol_13w: list[float] = []
    pair_vol_13w: list[float] = []

    returns = prices.pct_change()
    for row in output.itertuples(index=False):
        left = row.left_symbol
        right = row.right_symbol
        left_return_4w.append(_safe_scalar(asset_features["return_4w"], signal_date, left))
        right_return_4w.append(_safe_scalar(asset_features["return_4w"], signal_date, right))
        left_vol_13w.append(_safe_scalar(asset_features["vol_13w"], signal_date, left))
        right_vol_13w.append(_safe_scalar(asset_features["vol_13w"], signal_date, right))

        if left in returns.columns and right in returns.columns:
            pair_diff = returns[left] - returns[right]
            value = pair_diff.rolling(13, min_periods=4).std().at[signal_date]
            pair_vol_13w.append(float(value * sqrt(52)) if pd.notna(value) else np.nan)
        else:
            pair_vol_13w.append(np.nan)

    output["left_return_4w"] = left_return_4w
    output["right_return_4w"] = right_return_4w
    output["spread_return_gap_4w"] = output["left_return_4w"] - output["right_return_4w"]
    output["left_vol_13w"] = left_vol_13w
    output["right_vol_13w"] = right_vol_13w
    output["pair_vol_13w"] = pair_vol_13w

    for column in market_features.columns:
        output[column] = _safe_scalar(market_features, signal_date, column)

    return output


def build_ml_training_panel(
    prices: pd.DataFrame,
    mapping: pd.DataFrame,
    adf_threshold: float = -2.0,
    formation_window: int = 52,
    sector_column: str = "gics_level_2",
    signal_history: dict[pd.Timestamp, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    Build a date-pair panel for the ML extension.

    Each row contains only information known at the signal date, plus the
    realized one-week pair return used as the supervised target.
    """
    dates = prices.index.to_list()
    if len(dates) <= formation_window:
        raise ValueError("Not enough price observations for the requested formation window.")

    signals_by_date = signal_history or precompute_signal_history(
        prices=prices,
        mapping=mapping,
        formation_window=formation_window,
        adf_threshold=adf_threshold,
        sector_column=sector_column,
    )
    market_features = build_market_regime_features(prices)
    asset_features = _rolling_asset_features(prices)

    rows: list[pd.DataFrame] = []
    current_dates = dates[formation_window - 1 : -1]
    next_dates = dates[formation_window :]

    for current_date, next_date in zip(current_dates, next_dates):
        signal_date = pd.Timestamp(current_date)
        signals = signals_by_date.get(signal_date, pd.DataFrame())
        if signals.empty:
            continue

        enriched = add_ml_features(signals, prices, market_features, asset_features)
        current_prices = prices.loc[current_date]
        next_prices = prices.loc[next_date]

        target_returns: list[float] = []
        valid_rows: list[bool] = []
        for signal in enriched.to_dict(orient="records"):
            left = signal["left_symbol"]
            right = signal["right_symbol"]
            is_valid = (
                left in current_prices.index
                and right in current_prices.index
                and pd.notna(current_prices[left])
                and pd.notna(current_prices[right])
                and pd.notna(next_prices[left])
                and pd.notna(next_prices[right])
            )
            valid_rows.append(bool(is_valid))
            if is_valid:
                target_returns.append(
                    pair_return_from_signal(pd.Series(signal), current_prices, next_prices)
                )
            else:
                target_returns.append(np.nan)

        enriched["signal_date"] = signal_date
        enriched["realized_date"] = pd.Timestamp(next_date)
        enriched["target_return"] = target_returns
        enriched["target_positive"] = (enriched["target_return"] > 0.0).astype(float)
        valid_mask = pd.Series(valid_rows, index=enriched.index)
        enriched["eligible"] = (
            (enriched["adf_stat"] <= adf_threshold)
            & (enriched["asr"] >= 0.0)
            & valid_mask
        )
        rows.append(enriched)

    if not rows:
        return pd.DataFrame()

    panel = pd.concat(rows, ignore_index=True)
    panel.replace([np.inf, -np.inf], np.nan, inplace=True)
    return panel


def fit_standardized_ridge(
    train: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    target_column: str,
    ridge_alpha: float,
) -> dict[str, Any]:
    """Fit a small standardized ridge model using NumPy only."""
    clean = train.loc[:, [*feature_columns, target_column]].replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        raise ValueError("Cannot fit ridge model on an empty training set.")

    x = clean.loc[:, feature_columns].to_numpy(dtype=float)
    y = clean[target_column].to_numpy(dtype=float)

    feature_mean = x.mean(axis=0)
    feature_scale = x.std(axis=0, ddof=0)
    feature_scale = np.where(np.isclose(feature_scale, 0.0), 1.0, feature_scale)
    x_scaled = (x - feature_mean) / feature_scale
    x_design = np.column_stack([np.ones(len(x_scaled)), x_scaled])

    penalty = np.eye(x_design.shape[1]) * ridge_alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x_design.T @ x_design + penalty, x_design.T @ y)

    return {
        "intercept": float(coefficients[0]),
        "coefficients": coefficients[1:],
        "feature_columns": list(feature_columns),
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
        "training_observations": int(len(clean)),
    }


def score_standardized_ridge(model: dict[str, Any], frame: pd.DataFrame) -> pd.Series:
    """Score a frame using a model returned by fit_standardized_ridge."""
    feature_columns = model["feature_columns"]
    x = frame.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
    x = x.fillna(pd.Series(model["feature_mean"], index=feature_columns))
    x_values = x.to_numpy(dtype=float)
    x_scaled = (x_values - model["feature_mean"]) / model["feature_scale"]
    scores = model["intercept"] + x_scaled @ model["coefficients"]
    return pd.Series(scores, index=frame.index, name="ml_score")


def coefficient_table(model: dict[str, Any]) -> pd.DataFrame:
    """Return a sorted coefficient table for interpretation."""
    table = pd.DataFrame(
        {
            "feature": model["feature_columns"],
            "coefficient": model["coefficients"],
        }
    )
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def backtest_ml_ranker(
    panel: pd.DataFrame,
    ml_config: MLRankingConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    risk_free_rates: pd.Series | pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Backtest a walk-forward ridge ranker on a precomputed ML panel."""
    ml_cfg = ml_config or MLRankingConfig()
    bt_cfg = backtest_config or BacktestConfig()
    if panel.empty:
        raise ValueError("The ML panel is empty.")

    clean_panel = panel.copy()
    clean_panel["signal_date"] = pd.to_datetime(clean_panel["signal_date"])
    clean_panel["realized_date"] = pd.to_datetime(clean_panel["realized_date"])
    clean_panel["eligible_ml"] = (
        clean_panel["eligible"]
        & (clean_panel["adf_stat"] <= ml_cfg.adf_threshold)
        & (clean_panel["asr"] >= ml_cfg.asr_threshold)
    )

    signal_dates = sorted(clean_panel["signal_date"].dropna().unique())
    active_pairs: dict[str, dict[str, Any]] = {}
    portfolio_rows: list[dict[str, Any]] = []
    holdings_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    latest_model: dict[str, Any] | None = None
    transaction_cost = bt_cfg.transaction_cost_bps / 10_000.0

    for current_date in signal_dates:
        previous_dates = [date for date in signal_dates if date < current_date]
        training_dates = previous_dates[-ml_cfg.training_window :]
        if not training_dates:
            continue

        train = clean_panel[
            clean_panel["signal_date"].isin(training_dates)
            & clean_panel["eligible_ml"]
        ].copy()
        train = train.dropna(subset=[ml_cfg.target_column])
        current = clean_panel[
            (clean_panel["signal_date"] == current_date)
            & clean_panel["eligible_ml"]
        ].copy()

        if len(train) < ml_cfg.min_train_observations:
            continue

        if current.empty:
            selected = current.head(0)
        else:
            latest_model = fit_standardized_ridge(
                train=train,
                feature_columns=list(ml_cfg.feature_columns),
                target_column=ml_cfg.target_column,
                ridge_alpha=ml_cfg.ridge_alpha,
            )
            current["ml_score"] = score_standardized_ridge(latest_model, current)
            selected = current.sort_values("ml_score", ascending=False).head(bt_cfg.top_n)
            model_rows.append(
                {
                    "signal_date": pd.Timestamp(current_date),
                    "training_observations": latest_model["training_observations"],
                    "selected_pairs": int(len(selected)),
                    "mean_selected_score": float(selected["ml_score"].mean()) if not selected.empty else np.nan,
                }
            )

        previous_pair_ids = set(active_pairs)
        selected_pair_ids = set(selected["pair_id"].tolist()) if not selected.empty else set()
        selected_states: dict[str, dict[str, Any]] = {}
        sign_flips = 0

        for row in selected.itertuples(index=False):
            entry_sign = int(np.sign(row.residual_last))
            if entry_sign == 0:
                entry_sign = 1

            if (
                row.pair_id in active_pairs
                and entry_sign != active_pairs[row.pair_id]["entry_residual_sign"]
            ):
                sign_flips += 1

            selected_states[row.pair_id] = {
                "entry_residual_sign": entry_sign,
                "signal": row._asdict(),
            }

        closed_pairs = len(previous_pair_ids - selected_pair_ids) + sign_flips
        opened_pairs = len(selected_pair_ids - previous_pair_ids) + sign_flips
        active_pairs = selected_states

        gross_return = float(selected[ml_cfg.target_column].mean()) if not selected.empty else 0.0
        opening_cost = (opened_pairs * 2.0 * transaction_cost) / max(len(active_pairs), 1)
        base_for_closing_cost = max(len(active_pairs) + closed_pairs - opened_pairs, 1)
        closing_cost = (closed_pairs * 2.0 * transaction_cost) / base_for_closing_cost
        net_return = gross_return - opening_cost - closing_cost

        realized_date = pd.Timestamp(selected["realized_date"].iloc[0]) if not selected.empty else pd.NaT
        if pd.isna(realized_date):
            matching_dates = clean_panel.loc[clean_panel["signal_date"] == current_date, "realized_date"]
            if matching_dates.empty:
                continue
            realized_date = pd.Timestamp(matching_dates.iloc[0])

        portfolio_rows.append(
            {
                "date": realized_date,
                "signal_date": pd.Timestamp(current_date),
                "gross_return": gross_return,
                "net_return": net_return,
                "active_pairs": len(active_pairs),
                "opened_pairs": opened_pairs,
                "closed_pairs": closed_pairs,
                "opening_cost": opening_cost,
                "closing_cost": closing_cost,
                "strategy": "ml_ridge_ranker",
                "portfolio_mode": "weekly_rebalance",
                "adf_threshold": ml_cfg.adf_threshold,
                "asr_threshold": ml_cfg.asr_threshold,
                "training_window": ml_cfg.training_window,
                "ridge_alpha": ml_cfg.ridge_alpha,
            }
        )

        for row in selected.itertuples(index=False):
            holdings_rows.append(
                {
                    "date": realized_date,
                    "signal_date": pd.Timestamp(current_date),
                    "pair_id": row.pair_id,
                    "left_symbol": row.left_symbol,
                    "right_symbol": row.right_symbol,
                    "gics_level_2": row.gics_level_2,
                    "beta": row.beta,
                    "adf_stat": row.adf_stat,
                    "asr": row.asr,
                    "power_stat": row.power_stat,
                    "ml_score": getattr(row, "ml_score", np.nan),
                    "target_return": row.target_return,
                }
            )

    portfolio = pd.DataFrame(portfolio_rows).set_index("date")
    holdings = pd.DataFrame(holdings_rows)
    returns = portfolio["net_return"] if not portfolio.empty else pd.Series(dtype=float)
    metrics = compute_performance_metrics(
        returns,
        weekly_periods_per_year=bt_cfg.weekly_periods_per_year,
        risk_free_rates=risk_free_rates,
    )

    return {
        "portfolio": portfolio,
        "holdings": holdings,
        "returns": returns,
        "metrics": metrics,
        "model_history": pd.DataFrame(model_rows),
        "latest_model": latest_model,
        "ml_config": ml_cfg,
        "backtest_config": bt_cfg,
    }
