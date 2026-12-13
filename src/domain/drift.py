"""Data-drift checks (domain layer, no tracking imports).

Two complementary signals per feature:

- PSI (Population Stability Index) over quantile bins of the
  reference distribution. < 0.1 stable, 0.1-0.25 moderate shift,
  > 0.25 significant shift (the usual credit-scoring bands).
- Two-sample Kolmogorov-Smirnov statistic with its p-value; small
  p-values say the two samples are unlikely to share a distribution.

Neither proves the model is wrong -- they say the inputs moved,
which is the trigger to look, retrain, or roll back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float

    @property
    def level(self) -> str:
        if self.psi >= PSI_SIGNIFICANT:
            return "significant"
        if self.psi >= PSI_MODERATE:
            return "moderate"
        return "stable"


@dataclass
class DriftReport:
    features: list[FeatureDrift]

    @property
    def drifted(self) -> bool:
        """True when a feature shifted significantly *and* the KS
        test agrees. PSI alone is noisy on small windows (a 30-row
        evaluation split can cross 0.25 by chance); requiring
        p < 0.05 keeps the gate from firing on sampling noise."""
        return any(
            f.level == "significant" and f.ks_pvalue < 0.05
            for f in self.features
        )

    def to_dict(self) -> dict:
        return {
            "drifted": self.drifted,
            "features": [
                {
                    "feature": f.feature,
                    "psi": round(f.psi, 4),
                    "ks_statistic": round(f.ks_statistic, 4),
                    "ks_pvalue": float(f.ks_pvalue),
                    "level": f.level,
                }
                for f in self.features
            ],
        }


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, bins: int = 10
) -> float:
    """PSI of ``current`` against the ``reference`` distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant reference: no meaningful bins
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    # Laplace smoothing keeps empty bins from blowing up the log.
    ref_pct = (ref_counts + 0.5) / (ref_counts.sum() + 0.5 * len(ref_counts))
    cur_pct = (cur_counts + 0.5) / (cur_counts.sum() + 0.5 * len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> DriftReport:
    """Per-feature drift of ``current`` against ``reference``."""
    missing = [c for c in reference.columns if c not in current.columns]
    if missing:
        raise ValueError(f"current data is missing columns: {missing}")
    features = []
    for column in reference.columns:
        ref = reference[column].to_numpy(dtype=float)
        cur = current[column].to_numpy(dtype=float)
        ks = stats.ks_2samp(ref, cur)
        features.append(
            FeatureDrift(
                feature=str(column),
                psi=population_stability_index(ref, cur),
                ks_statistic=float(ks.statistic),
                ks_pvalue=float(ks.pvalue),
            )
        )
    return DriftReport(features=features)
