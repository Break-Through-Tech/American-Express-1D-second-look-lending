"""Tune LightGBM for ROC AUC across all thin-file applicants.

Run from the repository root with:
    python models/train_thin_file_lightgbm_auc.py

Candidate selection uses weeks 68-69, calibration uses weeks 70-72, and final
evaluation uses the untouched weeks 76-91 holdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from models.splits import SEGMENT, get_features_target_segment, make_splits
from models.train_second_look_lightgbm_auc import CANDIDATES
from notebooks.train_lightgbm import DEFAULT_PARAMS, apply_prep, fit_prep, train_lgbm


FEATURES_DIR = ROOT_DIR / "data" / "features"
ARTIFACT_PATH = ROOT_DIR / "models" / "artifacts" / "thin_file_lightgbm_auc_tuned.joblib"
REPORTS_DIR = ROOT_DIR / "reports" / "thin_file_lightgbm_auc_tuned"
PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
HOLDOUT_PREDICTIONS_PATH = PREDICTIONS_DIR / "thin_file_lightgbm_auc_tuned_holdout.csv"
SCORE_PREDICTIONS_PATH = PREDICTIONS_DIR / "thin_file_lightgbm_auc_tuned_score.csv"
EXCLUDED_FEATURES = [SEGMENT, "external_coverage"]
EARLY_STOP_END_WEEK = 67
SELECTION_START_WEEK = 68
SELECTION_END_WEEK = 69
CALIBRATION_END_WEEK = 72


def model_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features, target, _ = get_features_target_segment(frame)
    return features.drop(columns=EXCLUDED_FEATURES, errors="ignore"), target


def run() -> None:
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv", low_memory=False)
    test_df = pd.read_csv(FEATURES_DIR / "test_features.csv", low_memory=False)
    splits = make_splits(train_df, test_df)

    thin_train = splits["train"].loc[splits["train"][SEGMENT] == 1]
    thin_tune = splits["tune"].loc[splits["tune"][SEGMENT] == 1]
    early = thin_tune.loc[thin_tune["WEEK_NUM"] <= EARLY_STOP_END_WEEK]
    selection = thin_tune.loc[
        thin_tune["WEEK_NUM"].between(SELECTION_START_WEEK, SELECTION_END_WEEK)
    ]
    calibration = thin_tune.loc[
        (thin_tune["WEEK_NUM"] > SELECTION_END_WEEK)
        & (thin_tune["WEEK_NUM"] <= CALIBRATION_END_WEEK)
    ]
    if selection["target"].nunique() < 2 or calibration["target"].nunique() < 2:
        raise ValueError("Selection and calibration windows need both target classes")

    X_train, y_train = model_data(thin_train)
    X_early, y_early = model_data(early)
    X_selection, y_selection = model_data(selection)
    X_calibration, y_calibration = model_data(calibration)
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
        f"Thin-file applicants: train={len(y_train):,}, early-stop={len(y_early):,}, "
        f"selection={len(y_selection):,}, calibration={len(y_calibration):,}"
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
        selection_probability = model.predict(
            X_selection,
            num_iteration=model.best_iteration,
        )
        selection_auc = roc_auc_score(y_selection, selection_probability)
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

    if best_candidate is None or best_model is None:
        raise RuntimeError("LightGBM tuning did not select a model")

    final_training = pd.concat([thin_train, early, selection], ignore_index=True)
    X_final, y_final = model_data(final_training)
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

    holdout = splits["holdout"].loc[splits["holdout"][SEGMENT] == 1]
    X_holdout, y_holdout = model_data(holdout)
    X_holdout = apply_prep(X_holdout, prep_rules)
    holdout_raw = final_model.predict(X_holdout, num_iteration=best_iteration)
    holdout_calibrated = calibrator.predict(holdout_raw)
    holdout_metrics = pd.DataFrame(
        [
            {
                "population": "all_thin_file_holdout",
                "version": version,
                "rows": len(y_holdout),
                "roc_auc": roc_auc_score(y_holdout, probabilities),
            }
            for version, probabilities in (
                ("raw", holdout_raw),
                ("calibrated", holdout_calibrated),
            )
        ]
    )

    score = splits["score"].loc[splits["score"][SEGMENT] == 1]
    X_score, _ = model_data(score)
    X_score = apply_prep(X_score, prep_rules)
    score_raw = final_model.predict(X_score, num_iteration=best_iteration)
    score_predictions = score[["case_id"]].copy()
    score_predictions["p_default_raw"] = score_raw
    score_predictions["p_default"] = calibrator.predict(score_raw)
    score_predictions["score"] = 1 - score_predictions["p_default"]

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "prep_rules": prep_rules,
            "calibrator": calibrator,
            "best_iteration": best_iteration,
            "best_params": best_candidate,
            "selection_metric": "roc_auc",
            "selection_roc_auc": best_auc,
            "excluded_features": EXCLUDED_FEATURES,
            "training_population": "all thin-file applicants",
            "holdout_weeks": "76-91",
        },
        ARTIFACT_PATH,
    )
    holdout_metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    pd.DataFrame(tuning_rows).assign(
        selected=lambda frame: frame["candidate"].eq(
            min(tuning_rows, key=lambda row: -row["selection_roc_auc"])["candidate"]
        )
    ).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    holdout.assign(
        p_default_raw=holdout_raw,
        p_default=holdout_calibrated,
    ).to_csv(HOLDOUT_PREDICTIONS_PATH, index=False)
    score_predictions.to_csv(SCORE_PREDICTIONS_PATH, index=False)

    print(f"\nSelected parameters: {best_candidate}")
    print(f"Selection ROC AUC: {best_auc:.5f}")
    print(f"Best iteration: {best_iteration}")
    print("\nUntouched all-thin-file holdout metrics:")
    print(holdout_metrics.to_string(index=False))
    print(f"\nSaved model: {ARTIFACT_PATH}")


if __name__ == "__main__":
    run()