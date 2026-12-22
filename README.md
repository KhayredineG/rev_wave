# RevWave — Retail Sales Analysis & Forecasting

[![CI](https://github.com/KhayredineG/rev_wave/actions/workflows/ci.yml/badge.svg)](https://github.com/KhayredineG/rev_wave/actions/workflows/ci.yml)

Time-series analysis and demand forecasting for Ecuadorian retail sales, comparing a seasonal-naive baseline, SARIMA, and Holt-Winters on a chronological holdout split.

**Interactive report:** https://khayredineg.github.io/rev_wave/

## What it does

- Loads daily sales from the [Kaggle Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) dataset (`train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`) and joins store, oil-price, and holiday context.
- Explores seasonality, store-type performance, product-family demand, and time-series decomposition (`notebooks/sales_analysis.ipynb`).
- Trains and compares **Seasonal Naive**, **SARIMA** (AIC-selected), and **Holt-Winters** exponential smoothing in a reproducible script (`scripts/evaluate.py`), reporting RMSE, MAE, and MAPE and generating a 180-day forecast from the best model.

## Stack

Python · Pandas · NumPy · statsmodels · scikit-learn (metrics) · Matplotlib · Seaborn · Plotly · Jupyter · pytest

## Results

### Real Kaggle dataset (committed)

`python scripts/evaluate.py --data-dir data --store 1 --family "GROCERY I" --output results/kaggle`
— 1,350 training days / 338 holdout days, seasonal period 7.

| Model | RMSE | MAE | MAPE (%) |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 662.78 | 478.17 | 19.69 |
| **SARIMA (1,1,1)(0,1,1,7)** | **590.35** | **371.96** | **17.27** |
| Holt-Winters | 624.97 | 404.17 | 17.28 |

SARIMA reduced holdout RMSE by **10.9%** and MAE by **22.2%** versus the seasonal-naive baseline (MAPE down 2.42 pp).
Artifacts: [`results/kaggle/metrics.json`](results/kaggle/metrics.json), `metrics.csv`, `model_comparison.png`, `forecast_comparison.png`, `future_forecast.csv`.

### Reproducible synthetic smoke test (CI)

`python scripts/evaluate.py --smoke` runs on a deterministic 730-day synthetic series (weekly seasonality + trend + noise, seed 42), 584 training days / 146 holdout days, seasonal period 7. These numbers validate the pipeline in CI — **they are not Kaggle dataset results**.

| Model | RMSE | MAE | MAPE (%) |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 21.06 | 16.82 | 9.88 |
| **SARIMA (1,1,1)(1,1,1,7)** | **12.64** | 10.36 | 6.20 |
| Holt-Winters | 12.68 | 10.32 | 6.17 |

Artifacts: [`results/smoke/metrics.json`](results/smoke/metrics.json), `metrics.csv`, `model_comparison.png`, `forecast_comparison.png`, `future_forecast.csv`.

### Running on the real Kaggle dataset

The Kaggle CSVs are not bundled (dataset size/license); results for `store=1`, `family="GROCERY I"` are committed in `results/kaggle/`. To reproduce them or evaluate another store/family:

1. Accept the competition rules and download the dataset from the Kaggle link above.
2. Place `train.csv`, `stores.csv`, `oil.csv`, and `holidays_events.csv` in `data/` (gitignored).
3. Run:

```bash
python scripts/evaluate.py --data-dir data --store 1 --family "GROCERY I" --output results/kaggle
```

This prints and writes `results/kaggle/metrics.json`, `metrics.csv`, comparison charts, and `future_forecast.csv` for the selected store/product family. Change `--store` / `--family` to evaluate other series.

## Charts

### Exploratory analysis
| Weekly sales | SARIMA forecast | 95% confidence interval |
| :---: | :---: | :---: |
| ![Weekly sales](weekly_sales.png) | ![SARIMA forecast](forecast_SARIMA.png) | ![Confidence intervals](confidence_intervals_forecast.png) |

### Store-type performance
| Type A | Type B | Type C | Type D | Type E |
| :---: | :---: | :---: | :---: | :---: |
| ![A](a_stores.png) | ![B](b_stores.png) | ![C](c_stores.png) | ![D](d_stores.png) | ![E](e_stores.png) |

### Model comparison
| Kaggle: error metrics | Kaggle: train / test / forecasts |
| :---: | :---: |
| ![Metrics](results/kaggle/model_comparison.png) | ![Forecasts](results/kaggle/forecast_comparison.png) |

| Synthetic smoke: error metrics | Synthetic smoke: train / test / forecasts |
| :---: | :---: |
| ![Metrics](results/smoke/model_comparison.png) | ![Forecasts](results/smoke/forecast_comparison.png) |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
pytest -q                       # unit + smoke tests
```

## Project layout

```
scripts/evaluate.py            # CLI: load, split, fit, evaluate, chart
scripts/build_report.py        # Generates the interactive GitHub Pages report
tests/test_evaluate.py         # pytest suite
notebooks/sales_analysis.ipynb # EDA, decomposition, interactive Plotly charts
results/kaggle/                # committed real Kaggle metrics + derived series
results/smoke/                 # committed synthetic CI smoke-test artifacts
docs/index.html                # GitHub Pages interactive report
data/                          # Kaggle CSVs (not committed)
```

## Limitations

- The automated evaluation models one `(store_nbr, family)` daily series at a time; the notebook's EDA covers the full dataset.
- SARIMA uses a small parameter grid with an iteration cap to keep runs tractable; a wider grid or auto-ARIMA can improve accuracy at higher compute cost.
- exogenous oil-price and holiday signals are used in the EDA joins but not as regressors in `evaluate.py`.
