"""Reproducible model evaluation for RevWave.

Evaluates a seasonal-naive baseline, SARIMA, and Holt-Winters on a chronological
train/test split of daily store-level retail sales and writes measured metrics
and comparison charts to ``--output``.

Usage:
    python scripts/evaluate.py --data-dir data
    python scripts/evaluate.py --smoke            # synthetic data, fast CI check
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent


def metric_dict(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE and MAPE, ignoring non-finite values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "mape": float("nan")}
    errors = y_true - y_pred
    nonzero = y_true != 0
    mape = float(np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100) if nonzero.any() else float("nan")
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "mape": mape,
    }


def load_series(
    data_dir: Path,
    store: int,
    family: str,
    seasonal_period: int,
) -> pd.Series:
    """Load daily sales for one (store_nbr, family) pair from Kaggle CSVs."""
    train = pd.read_csv(data_dir / "train.csv", usecols=["date", "store_nbr", "family", "sales"])
    train["date"] = pd.to_datetime(train["date"])
    subset = train[(train["store_nbr"] == store) & (train["family"] == family)]
    if subset.empty:
        raise ValueError(f"No rows for store={store}, family={family!r} in {data_dir / 'train.csv'}")
    series = subset.groupby("date")["sales"].sum().sort_index().asfreq("D")
    return series.interpolate("time").ffill().bfill()


def synthetic_series(days: int = 730, seasonal_period: int = 7, seed: int = 42) -> pd.Series:
    """Deterministic daily series with weekly seasonality, trend and noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days, freq="D")
    t = np.arange(days, dtype=float)
    trend = 120 + 0.08 * t
    weekly = 25 * np.sin(2 * np.pi * t / seasonal_period)
    noise = rng.normal(0, 12, days)
    return pd.Series(trend + weekly + noise, index=idx, name="sales")


def seasonal_naive(train: pd.Series, steps: int, period: int) -> np.ndarray:
    """Repeat the last full seasonal cycle."""
    return np.tile(train.iloc[-period:].to_numpy(), int(np.ceil(steps / period)))[:steps]


def fit_sarima(
    train: pd.Series,
    steps: int,
    seasonal_period: int,
    fast: bool,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fit SARIMA with AIC-based selection over a small parameter grid."""
    grid = (
        [(1, 1, 1)]
        if fast
        else [(p, d, q) for p in (0, 1) for d in (0, 1) for q in (0, 1)]
    )
    seasonal_grid = (
        [(1, 1, 1, seasonal_period)]
        if fast
        else [(P, D, Q, seasonal_period) for P in (0, 1) for D in (0, 1) for Q in (0, 1)]
    )
    best_aic = float("inf")
    best_order: tuple[int, int, int] | None = None
    best_seasonal: tuple[int, int, int, int] | None = None
    best_fit = None

    for order in grid:
        for seasonal_order in seasonal_grid:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = SARIMAX(
                        train,
                        order=order,
                        seasonal_order=seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False, maxiter=80)
                if np.isfinite(fit.aic) and fit.aic < best_aic:
                    best_aic, best_order, best_seasonal, best_fit = (
                        float(fit.aic), order, seasonal_order, fit
                    )
            except Exception:
                continue

    if best_fit is None:
        raise RuntimeError("No SARIMA model converged")
    return np.asarray(best_fit.forecast(steps=steps), dtype=float), {
        "order": list(best_order),
        "seasonal_order": list(best_seasonal),
        "aic": best_aic,
    }


def fit_holt_winters(train: pd.Series, steps: int, seasonal_period: int) -> np.ndarray:
    fit = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_period,
    ).fit(optimized=True)
    return np.asarray(fit.forecast(steps), dtype=float)


def make_charts(
    out_dir: Path,
    train: pd.Series,
    test: pd.Series,
    forecasts: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
) -> None:
    """Save a metrics bar chart and a train/test/forecast comparison chart."""
    names = list(metrics)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=140)
    x = np.arange(len(names))
    width = 0.36
    rmse = [metrics[n]["rmse"] for n in names]
    mae = [metrics[n]["mae"] for n in names]
    ax.bar(x - width / 2, rmse, width, label="RMSE")
    ax.bar(x + width / 2, mae, width, label="MAE")
    ax.set_xticks(x, names)
    ax.set_ylabel("Daily sales units")
    ax.set_title("Forecast error by model (lower is better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=140)
    ax.plot(train.index, train.values, label="Train", color="#2b5c8a", linewidth=1.1)
    ax.plot(test.index, test.values, label="Test (actual)", color="#111111", linewidth=1.4)
    style = {"Seasonal Naive": "--", "SARIMA": "-", "Holt-Winters": "-."}
    color = {"Seasonal Naive": "#999999", "SARIMA": "#0a3871", "Holt-Winters": "#d97706"}
    for name, pred in forecasts.items():
        ax.plot(
            test.index,
            pred,
            label=name,
            linestyle=style.get(name, "-"),
            color=color.get(name, "#555555"),
            linewidth=1.3,
        )
    ax.set_title("Holdout forecast comparison")
    ax.set_ylabel("Daily sales units")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_comparison.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--store", type=int, default=1)
    parser.add_argument("--family", default="GROCERY I")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seasonal-period", type=int, default=7)
    parser.add_argument("--forecast-steps", type=int, default=180)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke", action="store_true", help="Use deterministic synthetic data")
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        series = synthetic_series(seasonal_period=args.seasonal_period)
        data_label = "synthetic smoke-test series (730 days, seed=42)"
        fast = True
    else:
        series = load_series(args.data_dir, args.store, args.family, args.seasonal_period)
        data_label = f"Kaggle train.csv, store={args.store}, family={args.family}"
        fast = False

    split = int(len(series) * (1 - args.test_fraction))
    train, test = series.iloc[:split], series.iloc[split:]
    steps = len(test)
    if steps < args.seasonal_period + 2:
        raise ValueError("Test split is too short for seasonal modeling")

    naive_pred = seasonal_naive(train, steps, args.seasonal_period)
    sarima_pred, sarima_meta = fit_sarima(train, steps, args.seasonal_period, fast=fast)
    hw_pred = fit_holt_winters(train, steps, args.seasonal_period)
    forecasts = {
        "Seasonal Naive": naive_pred,
        "SARIMA": sarima_pred,
        "Holt-Winters": hw_pred,
    }
    metrics = {name: metric_dict(test.values, pred) for name, pred in forecasts.items()}

    best_name = min(metrics, key=lambda n: metrics[n]["rmse"])
    future_train = pd.concat([train, test])
    if best_name == "SARIMA":
        future_pred, _ = fit_sarima(future_train, args.forecast_steps, args.seasonal_period, fast=True)
    elif best_name == "Holt-Winters":
        future_pred = fit_holt_winters(future_train, args.forecast_steps, args.seasonal_period)
    else:
        future_pred = seasonal_naive(future_train, args.forecast_steps, args.seasonal_period)
    future_dates = pd.date_range(test.index[-1] + pd.Timedelta(days=1), periods=args.forecast_steps)
    pd.DataFrame({"date": future_dates, "forecast": future_pred, "model": best_name}).to_csv(
        out_dir / "future_forecast.csv", index=False
    )

    rows = [
        {"model": name, **values, "selected": name == best_name}
        for name, values in metrics.items()
    ]
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    report = {
        "dataset": data_label,
        "smoke": args.smoke,
        "train_days": len(train),
        "test_days": len(test),
        "seasonal_period": args.seasonal_period,
        "best_model": best_name,
        "sarima_params": sarima_meta,
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_charts(out_dir, train, test, forecasts, metrics)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
