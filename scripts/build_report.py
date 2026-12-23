"""Build the standalone interactive GitHub Pages report in docs/index.html.

Uses only committed artifacts (derived series + metrics JSON), so it runs in CI
without the Kaggle CSVs or any API credentials.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def fig_html(fig: go.Figure, div_id: str) -> str:
    return to_html(fig, include_plotlyjs=False, full_html=False, div_id=div_id)


def main() -> None:
    report = json.loads((RESULTS / "kaggle" / "metrics.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    series = pd.read_csv(RESULTS / "kaggle" / "series_preview.csv", index_col="date", parse_dates=True)["sales"]
    future = pd.read_csv(RESULTS / "kaggle" / "future_forecast.csv", parse_dates=["date"])
    best = report["best_model"]
    params = report["sarima_params"]

    test_days = int(report["test_days"])
    train, test = series.iloc[:-test_days], series.iloc[-test_days:]
    steps = len(test)

    naive = pd.Series(
        train.iloc[-7:].to_numpy()[[i % 7 for i in range(steps)]],
        index=test.index,
    )
    sarima_fit = SARIMAX(
        train,
        order=tuple(params["order"]),
        seasonal_order=tuple(params["seasonal_order"]),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=80)
    sarima = pd.Series(sarima_fit.forecast(steps=steps), index=test.index)
    hw_fit = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
    hw = pd.Series(hw_fit.forecast(steps), index=test.index)
    preds = {"Seasonal Naive": naive, "SARIMA": sarima, "Holt-Winters": hw}

    template = "plotly_white"
    font = dict(family="Inter, system-ui, sans-serif", color="#1a1a1a")
    accent = "#0a3871"

    # 1. Full series with train/test boundary
    fig_series = go.Figure()
    fig_series.add_trace(go.Scatter(x=train.index, y=train.values, name="Train (1,350 days)",
                                    line=dict(color=accent, width=1.2)))
    fig_series.add_trace(go.Scatter(x=test.index, y=test.values, name="Holdout (338 days)",
                                    line=dict(color="#111111", width=1.5)))
    fig_series.add_vrect(x0=test.index[0], x1=test.index[-1], fillcolor="#0a3871", opacity=0.06,
                         layer="below", line_width=0, annotation_text="Holdout window")
    fig_series.update_layout(template=template, font=font, height=300,
                             title="Daily sales — store 1 / GROCERY I (Kaggle Store Sales)",
                             yaxis_title="Units sold", margin=dict(l=45, r=20, t=50, b=30))

    # 2. Holdout forecast comparison
    fig_holdout = go.Figure()
    fig_holdout.add_trace(go.Scatter(x=test.index, y=test.values, name="Actual",
                                     line=dict(color="#111111", width=2)))
    for name, color, dash in [("Seasonal Naive", "#9ca3af", "dot"),
                              ("SARIMA", accent, "solid"),
                              ("Holt-Winters", "#d97706", "dash")]:
        fig_holdout.add_trace(go.Scatter(x=test.index, y=preds[name].values, name=name,
                                         line=dict(color=color, width=1.5, dash=dash)))
    fig_holdout.update_layout(template=template, font=font, height=360,
                              title="Holdout: actual vs forecasts",
                              yaxis_title="Units sold", margin=dict(l=45, r=20, t=50, b=30))

    # 3. Metrics comparison
    fig_metrics = go.Figure()
    names = list(metrics)
    for key, color in [("rmse", accent), ("mae", "#d97706")]:
        fig_metrics.add_trace(go.Bar(name=key.upper(), x=names, y=[metrics[n][key] for n in names],
                                     marker_color=color, text=[f"{metrics[n][key]:.2f}" for n in names],
                                     textposition="outside"))
    fig_metrics.update_layout(template=template, font=font, height=320, barmode="group",
                              title="Holdout error by model (lower is better)",
                              yaxis_title="Daily sales units (MAPE in table below)",
                              margin=dict(l=45, r=20, t=50, b=30))

    # 4. 180-day future forecast
    fig_future = go.Figure()
    fig_future.add_trace(go.Scatter(x=series.index[-180:], y=series.values[-180:],
                                    name="Observed (last 180 days)", line=dict(color=accent, width=1.5)))
    fig_future.add_trace(go.Scatter(x=future["date"], y=future["forecast"],
                                    name=f"180-day forecast ({best})",
                                    line=dict(color="#d97706", width=2, dash="dash")))
    fig_future.update_layout(template=template, font=font, height=300,
                             title=f"Next 180 days — projected with {best}",
                             yaxis_title="Units sold", margin=dict(l=45, r=20, t=50, b=30))

    naive_rmse, best_rmse = metrics["Seasonal Naive"]["rmse"], metrics[best]["rmse"]
    naive_mae, best_mae = metrics["Seasonal Naive"]["mae"], metrics[best]["mae"]
    rmse_gain = (naive_rmse - best_rmse) / naive_rmse * 100
    mae_gain = (naive_mae - best_mae) / naive_mae * 100
    smoke_path = RESULTS / "smoke" / "metrics.json"
    smoke = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.exists() else None

    rows = "".join(
        f"<tr{' class=\"best\"' if n == best else ''}><td>{n}</td>"
        f"<td>{m['rmse']:.2f}</td><td>{m['mae']:.2f}</td><td>{m['mape']:.2f}%</td></tr>"
        for n, m in metrics.items()
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RevWave — Retail Sales Forecasting Report</title>
<meta name="description" content="Interactive evaluation of SARIMA, Holt-Winters and seasonal-naive forecasting on the Kaggle Store Sales dataset.">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --ink:#111; --muted:#5b6470; --accent:#0a3871; --bg:#fbfaf6; --line:#e5e3dc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; line-height:1.6; }}
  header {{ background:var(--accent); color:#fff; padding:48px 24px 40px; }}
  .wrap {{ max-width:1040px; margin:0 auto; padding:0 24px; }}
  header .wrap {{ padding:0; }}
  .eyebrow {{ font-size:11px; letter-spacing:.2em; text-transform:uppercase; opacity:.7; }}
  h1 {{ font-size:clamp(2rem,5vw,3.2rem); margin:10px 0 8px; letter-spacing:-.03em; line-height:1.1; }}
  header p {{ max-width:66ch; opacity:.88; margin:0 0 20px; }}
  .links {{ display:flex; gap:10px; flex-wrap:wrap; }}
  .btn {{ display:inline-block; padding:9px 16px; border-radius:999px; text-decoration:none;
          font-size:13px; font-weight:600; border:1px solid rgba(255,255,255,.45); color:#fff; }}
  .btn.solid {{ background:#fff; color:var(--accent); border-color:#fff; }}
  main {{ padding:36px 0 60px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:30px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:18px 20px; }}
  .card .k {{ font-size:11px; text-transform:uppercase; letter-spacing:.12em; color:var(--muted); }}
  .card .v {{ font-size:1.8rem; font-weight:700; color:var(--accent); letter-spacing:-.02em; }}
  .card .s {{ font-size:12px; color:var(--muted); }}
  section {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:22px 24px; margin-bottom:18px; }}
  h2 {{ font-size:1.15rem; margin:0 0 6px; letter-spacing:-.01em; }}
  .hint {{ color:var(--muted); font-size:13px; margin:0 0 14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; margin-top:6px; }}
  th,td {{ text-align:right; padding:10px 12px; border-bottom:1px solid var(--line); }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ font-size:11px; text-transform:uppercase; letter-spacing:.1em; color:var(--muted); }}
  tr.best {{ background:#eef4fb; font-weight:600; }}
  code {{ background:#f2f1ec; padding:2px 6px; border-radius:4px; font-size:12px; }}
  footer {{ color:var(--muted); font-size:12px; border-top:1px solid var(--line); padding:20px 0 40px; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="eyebrow">Retail demand forecasting · Kaggle Store Sales</div>
    <h1>RevWave</h1>
    <p>Comparing SARIMA, Holt-Winters and a seasonal-naive baseline on daily store-level sales — with a reproducible evaluation pipeline and measured holdout error.</p>
    <div class="links">
      <a class="btn solid" href="https://github.com/KhayredineG/rev_wave">View source on GitHub</a>
      <a class="btn" href="https://github.com/KhayredineG/rev_wave#results">Reproduction guide</a>
    </div>
  </div>
</header>
<main class="wrap">
  <div class="cards">
    <div class="card"><div class="k">Best model</div><div class="v">{best}</div><div class="s">{params['order']} × {params['seasonal_order']}</div></div>
    <div class="card"><div class="k">RMSE reduction</div><div class="v">−{rmse_gain:.1f}%</div><div class="s">{best_rmse:.2f} vs {naive_rmse:.2f} (naive)</div></div>
    <div class="card"><div class="k">MAE reduction</div><div class="v">−{mae_gain:.1f}%</div><div class="s">{best_mae:.2f} vs {naive_mae:.2f} (naive)</div></div>
    <div class="card"><div class="k">Holdout window</div><div class="v">{test_days} days</div><div class="s">{report['train_days']} training days</div></div>
  </div>

  <section>
    <h2>Holdout error by model</h2>
    <p class="hint">Chronological 80/20 split of daily sales for store 1 / GROCERY I (2013-01-01 → 2017-08-15). Lower is better.</p>
    {fig_html(fig_metrics, 'chart-metrics')}
    <table>
      <thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>MAPE</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Actual vs forecast on the holdout</h2>
    <p class="hint">Hover to inspect daily values. The seasonal-naive baseline repeats the last 7-day cycle; SARIMA uses AIC-selected weekly seasonality.</p>
    {fig_html(fig_holdout, 'chart-holdout')}
  </section>

  <section>
    <h2>Series overview and 180-day projection</h2>
    <p class="hint">Full daily series with the evaluation window highlighted, followed by the 180-day forecast from the selected model.</p>
    {fig_html(fig_series, 'chart-series')}
    {fig_html(fig_future, 'chart-future')}
  </section>

  <section>
    <h2>Method &amp; reproducibility</h2>
    <p class="hint">Built with Python, Pandas, statsmodels, scikit-learn (metrics), Plotly and pytest.</p>
    <p>Download the <a href="https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data">Kaggle Store Sales dataset</a>, place the CSVs in <code>data/</code>, then run:</p>
    <p><code>python scripts/evaluate.py --data-dir data --store 1 --family "GROCERY I" --output results/kaggle</code></p>
    {'<p>CI additionally runs a deterministic synthetic smoke check: best model <strong>' + smoke['best_model'] + '</strong>, RMSE ' + f"{smoke['metrics'][smoke['best_model']]['rmse']:.2f}" + ' on 146 synthetic holdout days — validating the pipeline without redistributing Kaggle data.</p>' if smoke else '<p>CI additionally runs a deterministic synthetic smoke check to validate the pipeline without redistributing Kaggle data.</p>'}
    <p class="hint" style="margin-top:14px"><strong>Limitations:</strong> automated evaluation models one store/product-family series at a time; exogenous oil-price and holiday signals are explored in the notebook but not used as SARIMA regressors; SARIMA uses a capped parameter grid for tractable runtime.</p>
  </section>
</main>
<footer class="wrap">Mohamed Khayredine Gabsi · RevWave · Generated from committed evaluation artifacts via <code>scripts/build_report.py</code></footer>
</body>
</html>
"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {DOCS / 'index.html'} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
