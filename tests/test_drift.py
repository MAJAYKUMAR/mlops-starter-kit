import numpy as np
import pandas as pd
import pytest

from src.domain.drift import drift_report, population_stability_index

rng = np.random.default_rng(42)


def frame(n=500, shift=0.0):
    return pd.DataFrame(
        {
            "a": rng.normal(0 + shift, 1, n),
            "b": rng.normal(10, 2, n),
        }
    )


def test_same_distribution_is_stable():
    report = drift_report(frame(), frame())
    assert not report.drifted
    assert all(f.level == "stable" for f in report.features)


def test_shifted_feature_is_significant():
    report = drift_report(frame(), frame(shift=2.0))
    by_name = {f.feature: f for f in report.features}
    assert by_name["a"].level == "significant"
    assert by_name["a"].ks_pvalue < 0.001
    assert by_name["b"].level == "stable"
    assert report.drifted


def test_psi_zero_for_identical_samples():
    x = rng.normal(0, 1, 1000)
    assert population_stability_index(x, x) == pytest.approx(0.0, abs=1e-9)


def test_missing_column_raises():
    with pytest.raises(ValueError, match="missing columns"):
        drift_report(frame(), frame().drop(columns=["b"]))


def test_report_serializes():
    payload = drift_report(frame(), frame(shift=2.0)).to_dict()
    assert payload["drifted"] is True
    assert {f["feature"] for f in payload["features"]} == {"a", "b"}
