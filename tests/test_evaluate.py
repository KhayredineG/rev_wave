"""Smoke and unit tests for scripts/evaluate.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evaluate  # noqa: E402


def test_metric_dict_exact():
    m = evaluate.metric_dict([100.0, 200.0], [110.0, 180.0])
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["mae"] == pytest.approx(15.0)
    assert m["mape"] == pytest.approx(10.0)


def test_metric_dict_handles_zeros():
    m = evaluate.metric_dict([0.0, 100.0], [0.0, 110.0])
    assert m["mape"] == pytest.approx(10.0)


def test_synthetic_series_is_deterministic():
    a = evaluate.synthetic_series(days=120)
    b = evaluate.synthetic_series(days=120)
    pd.testing.assert_series_equal(a, b)
    assert len(a) == 120


def test_cli_smoke_writes_artifacts(tmp_path: Path):
    import subprocess

    out = tmp_path / "results"
    proc = subprocess.run(
        [sys.executable, str(evaluate.ROOT / "scripts" / "evaluate.py"), "--smoke", "--output", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["smoke"] is True
    assert set(report["metrics"]) == {"Seasonal Naive", "SARIMA", "Holt-Winters"}
    assert all(np.isfinite(m["rmse"]) for m in report["metrics"].values())
    assert (out / "metrics.csv").exists()
    assert (out / "model_comparison.png").exists()
    assert (out / "forecast_comparison.png").exists()
    assert (out / "future_forecast.csv").exists()
    assert "best_model" in proc.stdout
