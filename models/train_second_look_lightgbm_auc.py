"""Tune a separate second-look LightGBM artifact for thin-file ROC AUC.

Run from the repository root with:
    python models/train_second_look_lightgbm_auc.py

Candidate selection uses weeks 68-69, probability calibration uses weeks 70-72,
and final evaluation uses the untouched weeks 76-91 holdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.splits import SEGMENT, make_splits
from models.train_second_look_lightgbm import (
    ARTIFACTS_DIR,
    FEATURES_DIR,
    LOGISTIC_ARTIFACT_PATH,
    PREDICTIONS_DIR,
    STAGE1_PATH,
    STAGE1_SCORE_PATH,
    apply_prep,
    attach_stage1_routes,
    load_stage1_predictions,
    make_time_forward_train_routes,
    metrics_for_group,
    model_data,
)
from notebooks.train_lightgbm import DEFAULT_PARAMS, fit_prep, train_lgbm


ARTIFACT_PATH = ARTIFACTS_DIR / "second_look_lightgbm_auc_tuned.joblib"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "second_look_lightgbm_auc_tuned"
HOLDOUT_PREDICTIONS_PATH = PREDICTIONS_DIR / "second_look_lightgbm_auc_tuned_holdout.csv"
SCORE_PREDICTIONS_PATH = PREDICTIONS_DIR / "second_look_lightgbm_auc_tuned_score.csv"
EARLY_STOP_END_WEEK = 67
SELECTION_START_WEEK = 68
SELECTION_END_WEEK = 69
CALIBRATION_END_WEEK = 72
SECOND_LOOK_CUTOFF = 0.20

CANDIDATES = (
    {},
    {"num_leaves": 7, "min_child_samples": 50},
    {"num_leaves": 15, "min_child_samples": 100},
    {"num_leaves": 31, "min_child_samples": 100},
    {"num_leaves": 63, "min_child_samples": 200},
    {"max_depth": 5, "num_leaves": 15, "min_child_samples": 100},
    {"max_depth": 7, "num_leaves": 31, "min_child_samples": 100},
    {"num_leaves": 15, "min_child_samples": 100, "feature_fraction": 0.7},
    {"num_leaves": 15, "min_child_samples": 100, "feature_fraction": 0.9},
    {"num_leaves": 15, "min_child_samples": 100, "lambda_l1": 0.5},
    {"num_leaves": 15, "min_child_samples": 100, "lambda_l2": 10.0},
    {"num_leaves": 15, "min_child_samples": 100, "min_split_gain": 0.05},
    {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 100},
)


def referred_thin(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[(frame[SEGMENT] == 1) & ~frame["first_pass_approve"]].copy()


def run() -> None:
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv", low_memory=False)
    test_df = pd.read_csv(FEATURES_DIR / "test_features.csv", low_memory=False)
    splits = make_splits(train_df, test_df)

    for path in (LOGISTIC_ARTIFACT_PATH, STAGE1_PATH, STAGE1_SCORE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    logistic_artifact = joblib.load(LOGISTIC_ARTIFACT_PATH)
    stage1_predictions = load_stage1_predictions(STAGE1_PATH)
    train_routes = make_time_forward_train_routes(splits["train"], logistic_artifact)
    train_referrals = train_routes.loc[
        (train_routes[SEGMENT] == 1) & ~train_routes["first_pass_approve"]
    ]
    train_referral_frame = splits["train"].loc[
        splits["train"]["case_id"].isin(train_referrals["case_id"])
    ].copy()

    tune_routes = attach_stage1_routes(splits["tune"], stage1_predictions)
    early_stop_frame = tune_routes.loc[tune_routes["WEEK_NUM"] <= EARLY_STOP_END_WEEK]
    selection_frame = tune_routes.loc[
        tune_routes["WEEK_NUM"].between(SELECTION_START_WEEK, SELECTION_END_WEEK)
    ]
    calibration_frame = tune_routes.loc[
        (tune_routes["WEEK_NUM"] > SELECTION_END_WEEK)
        & (tune_routes["WEEK_NUM"] <= CALIBRATION_END_WEEK)
    ]
    early_referrals = referred_thin(early_stop_frame)
    selection_referrals = referred_thin(selection_frame)
    calibration_referrals = referred_thin(calibration_frame)

    if not len(train_referral_frame) or not len(early_referrals):
        raise ValueError("No routed thin-file applicants are available for model fitting")
    if selection_referrals["target"].nunique() < 2:
        raise ValueError("Candidate-selection weeks need both repayment and default referrals")
    if calibration_referrals["target"].nunique() < 2:
        raise ValueError("Calibration weeks need both repayment and default outcomes")

    X_train, y_train = model_data(train_referral_frame)
    X_early, y_early = model_data(early_referrals)
    X_selection, y_selection = model_data(selection_referrals)
    X_calibration, y_calibration = model_data(calibration_referrals)
    prep_rules = fit_prep(X_train)
    X_train = apply_prep(X_train, prep_rules)
    X_early = apply_prep(X_early, prep_rules)
    X_selection = apply_prep(X_selection, prep_rules)
    X_calibration = apply_prep(X_calibration, prep_rules)

    tuning_rows = []
    best_candidate = None
    best_model = None
    best_auc = float("-inf")
    print(
        f"Routed thin-file applicants: train={len(y_train):,}, "
        f"early-stop={len(y_early):,}, selection={len(y_selection):,}, "
        f"calibration={len(y_calibration):,}"
    )
    for candidate_id, candidate in enumerate(CANDIDATES):
        model = train_lgbm(
            X_train,
            y_train,
            X_early,
            y_early,
            params=candidate,
            num_boost_round=3000,
            early_stopping=100,
            log_every=0,
        )
        probabilities = model.predict(X_selection, num_iteration=model.best_iteration)
        selection_auc = roc_auc_score(y_selection, probabilities)
        tuning_rows.append(
            {
                "candidate": candidate_id,
                "params": repr(candidate),
                "best_iteration": model.best_iteration,
                "selection_roc_auc": selection_auc,
            }
        )
        print(
            f"Candidate {candidate_id}: best_iteration={model.best_iteration}, "
            f"selection ROC AUC={selection_auc:.5f}"
        )
        if selection_auc > best_auc:
            best_auc = selection_auc
            best_candidate = candidate.copy()
            best_model = model

    if best_model is None or best_candidate is None:
        raise RuntimeError("LightGBM tuning did not select a model")

    final_training_frame = pd.concat(
        [train_referral_frame, early_referrals, selection_referrals],
        ignore_index=True,
    )
    X_final, y_final = model_data(final_training_frame)
    X_final = apply_prep(X_final, prep_rules)
    final_model = lgb.train(
        {**DEFAULT_PARAMS, **best_candidate},
        lgb.Dataset(X_final, y_final),
        num_boost_round=max(1, int(best_model.best_iteration)),
    )
    best_iteration = final_model.current_iteration()
    calibration_raw = final_model.predict(X_calibration, num_iteration=best_iteration)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        calibration_raw,
        y_calibration,
    )

    holdout_routes = attach_stage1_routes(splits["holdout"], stage1_predictions)
    holdout_referrals = referred_thin(holdout_routes)
    X_holdout, y_holdout = model_data(holdout_referrals)
    X_holdout = apply_prep(X_holdout, prep_rules)
    holdout_raw = final_model.predict(X_holdout, num_iteration=best_iteration)
    holdout_calibrated = calibrator.predict(holdout_raw)
    metrics = pd.DataFrame(
        [
            metrics_for_group(
                y_holdout.reset_index(drop=True),
                holdout_raw,
                "stage1_rejected_thin_file_holdout",
                "raw",
                SECOND_LOOK_CUTOFF,
            ),
            metrics_for_group(
                y_holdout.reset_index(drop=True),
                holdout_calibrated,
                "stage1_rejected_thin_file_holdout",
                "calibrated",
                SECOND_LOOK_CUTOFF,
            ),
        ]
    )

    score_stage1 = load_stage1_predictions(STAGE1_SCORE_PATH)
    score_routes = attach_stage1_routes(splits["score"], score_stage1)
    score_referrals = referred_thin(score_routes)
    X_score, _ = model_data(score_referrals)
    X_score = apply_prep(X_score, prep_rules)
    score_raw = final_model.predict(X_score, num_iteration=best_iteration)
    score_predictions = score_referrals[["case_id"]].copy()
    score_predictions["p_default_raw"] = score_raw
    score_predictions["p_default"] = calibrator.predict(score_raw)
    score_predictions["score"] = 1 - score_predictions["p_default"]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "prep_rules": prep_rules,
            "calibrator": calibrator,
            "best_iteration": best_iteration,
            "best_params": best_candidate,
            "selection_metric": "roc_auc",
            "selection_roc_auc": best_auc,
            "second_look_cutoff": SECOND_LOOK_CUTOFF,
            "excluded_features": [SEGMENT, "external_coverage"],
            "holdout_weeks": "76-91",
            "training_population": "time-forward stage1-rejected thin-file applicants",
        },
        ARTIFACT_PATH,
    )
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).assign(
        selected=lambda frame: frame["candidate"].eq(
            min(tuning_rows, key=lambda row: -row["selection_roc_auc"])["candidate"]
        )
    ).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    holdout_referrals.assign(
        p_default_raw=holdout_raw,
        p_default=holdout_calibrated,
    ).to_csv(HOLDOUT_PREDICTIONS_PATH, index=False)
    score_predictions.to_csv(SCORE_PREDICTIONS_PATH, index=False)

    print(f"\nSelected parameters: {best_candidate}")
    print(f"Selection ROC AUC: {best_auc:.5f}")
    print(f"Best iteration: {best_iteration}")
    print("\nUntouched holdout metrics:")
    print(metrics.round(4).to_string(index=False))
    print(f"\nSaved model: {ARTIFACT_PATH}")
    print(f"Saved reports: {REPORTS_DIR}")


if __name__ == "__main__":
    run()