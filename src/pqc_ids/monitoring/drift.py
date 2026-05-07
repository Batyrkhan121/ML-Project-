"""Data drift detection for PQC-IDS.

Calculates drift between a reference dataset (e.g., train.parquet) and
a current batch of incoming requests using KS-test for continuous features,
Chi-square for binary features, and PSI (Population Stability Index).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from typing import Literal

from pqc_ids.serving.schemas import DriftFeature, DriftReport


def _calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Calculate Population Stability Index (PSI)."""
    # Define buckets based on expected percentiles
    breakpoints = np.arange(0, buckets + 1) / buckets * 100
    try:
        bins = np.unique(np.percentile(expected, breakpoints))
        # Ensure first bin includes min, last includes max
        bins[0] = -np.inf
        bins[-1] = np.inf
    except Exception:
        # fallback if percentiles fail
        bins = np.linspace(expected.min(), expected.max(), buckets + 1)
        bins[0] = -np.inf
        bins[-1] = np.inf

    expected_percents = np.histogram(expected, bins)[0] / len(expected)
    actual_percents = np.histogram(actual, bins)[0] / len(actual)

    # Avoid zero division
    expected_percents = np.clip(expected_percents, 0.0001, 1.0)
    actual_percents = np.clip(actual_percents, 0.0001, 1.0)

    psi = np.sum(
        (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    )
    return float(psi)


class DriftDetector:
    def __init__(self, reference_df_path: str = "data/processed/train.parquet") -> None:
        """Initialize detector with reference data statistics."""
        self.ref_df = pd.read_parquet(reference_df_path)

        # Only consider feature columns (drop label, split, ID, etc.)
        self.feature_cols = [
            c for c in self.ref_df.columns if c not in ("label", "split", "taxonomy", "ID")
        ]

        self.continuous_cols = [
            c
            for c in self.feature_cols
            if c.startswith("na_imputed__") or c.startswith("cont_rest__")
        ]
        self.binary_cols = [
            c
            for c in self.feature_cols
            if c.startswith("na_indicator__") or c.startswith("binary__")
        ]

        self.ref_stats = {}

        # Precompute reference statistics for faster detect()
        for col in self.continuous_cols:
            vals = self.ref_df[col].dropna().values
            self.ref_stats[col] = {"values": vals}

        for col in self.binary_cols:
            # P(X=1)
            prop = self.ref_df[col].mean()
            self.ref_stats[col] = {"proportion": prop}

    def detect(self, current_df: pd.DataFrame) -> DriftReport:
        drifted_features = []

        for col in self.continuous_cols:
            if col not in current_df.columns:
                continue

            ref_vals = self.ref_stats[col]["values"]
            cur_vals = current_df[col].dropna().values

            if len(cur_vals) == 0:
                continue

            # KS test
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, p_value = stats.ks_2samp(ref_vals, cur_vals)

            # PSI
            psi = _calculate_psi(ref_vals, cur_vals)

            # Drift conditions
            is_drifted = bool(p_value < 0.01 and psi > 0.2)

            if is_drifted:
                drifted_features.append(
                    DriftFeature(name=col, p_value=round(float(p_value), 4), psi=round(psi, 4))
                )

        for col in self.binary_cols:
            if col not in current_df.columns:
                continue

            ref_prop = self.ref_stats[col]["proportion"]
            cur_vals = current_df[col].dropna()

            if len(cur_vals) == 0:
                continue

            cur_prop = cur_vals.mean()

            # Chi-square test (using absolute counts)
            n_ref = len(self.ref_df)
            n_cur = len(cur_vals)

            ref_counts = [int(n_ref * (1 - ref_prop)), int(n_ref * ref_prop)]
            cur_counts = [int(n_cur * (1 - cur_prop)), int(n_cur * cur_prop)]

            # Normalize ref to cur size for chisquare comparison
            f_exp = [max(ref_counts[0] * n_cur / n_ref, 1), max(ref_counts[1] * n_cur / n_ref, 1)]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, p_value = stats.chisquare(f_obs=cur_counts, f_exp=f_exp)

            is_drifted = bool(p_value < 0.01)

            if is_drifted:
                # Calculate PSI for binary feature (2 buckets)
                # Ensure we handle edge cases (e.g. 0 prop)
                e_p = max(min(ref_prop, 0.9999), 0.0001)
                a_p = max(min(cur_prop, 0.9999), 0.0001)

                psi_1 = (a_p - e_p) * np.log(a_p / e_p)
                psi_0 = ((1 - a_p) - (1 - e_p)) * np.log((1 - a_p) / (1 - e_p))
                psi = psi_0 + psi_1

                if psi > 0.2:
                    drifted_features.append(
                        DriftFeature(
                            name=col, p_value=round(float(p_value), 4), psi=round(float(psi), 4)
                        )
                    )

        total_features = len(self.continuous_cols) + len(self.binary_cols)
        drift_score = len(drifted_features) / total_features if total_features > 0 else 0.0

        if drift_score > 0.25:
            severity: Literal["low", "medium", "high"] = "high"
        elif drift_score >= 0.10:
            severity = "medium"
        else:
            severity = "low"

        return DriftReport(
            drifted_features=drifted_features, drift_score=round(drift_score, 4), severity=severity
        )
