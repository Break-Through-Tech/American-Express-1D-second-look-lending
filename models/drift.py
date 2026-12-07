"""Thin-file default risk falls steadily over time; established applicants' risk stays flat.

Second-look models are calibrated on weeks 70-72, so on later weeks they overestimate
thin-file risk. fit_thin_file_drift learns the weekly trend in thin-file default log-odds
from labeled weeks, and drift_adjust moves calibrated probabilities from the calibration
weeks to each applicant's own week.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT = "is_thin_file"
PROBABILITY_CLIP = 1e-4
# calibration uses weeks 70-72, so calibrated probabilities describe week 71
REFERENCE_WEEK = 71


def logit(probabilities) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=float), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return np.log(p / (1 - p))


def fit_thin_file_drift(frame: pd.DataFrame, reference_week: int = REFERENCE_WEEK) -> dict:
    """Linear trend in weekly thin-file default log-odds. Pass labeled weeks only."""
    weekly = frame.loc[frame[SEGMENT] == 1].groupby("WEEK_NUM")["target"].mean()
    slope, _ = np.polyfit(weekly.index.to_numpy(dtype=float), logit(weekly), 1)
    return {"slope": float(slope), "reference_week": reference_week}


def drift_adjust(probabilities, weeks, drift: dict) -> np.ndarray:
    """Shift calibrated probabilities by the trend between the reference week and each week."""
    shift = drift["slope"] * (np.asarray(weeks, dtype=float) - drift["reference_week"])
    return 1 / (1 + np.exp(-(logit(probabilities) + shift)))
