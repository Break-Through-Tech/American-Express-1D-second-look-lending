"""One model for every applicant, no second-look pipeline.

LightGBM and a random forest are each trained on all applicants (weeks 0-63) and make
every decision themselves. They use the same weeks, cost model, ceiling, Inclusive Profit
Score and thin-file drift correction as the two-stage pipelines, so the results line up:

    weeks 0-63    fit
    weeks 64-69   LightGBM early stopping and settings
    weeks 70-72   calibration, one sigmoid per segment
    weeks 73-75   cutoffs: highest Inclusive Profit Score with default rate <= 10.3%
                  and profit >= the baseline's
    weeks 76-91   holdout comparison with the baseline and both pipelines

Two policies per model:
- one cutoff for everyone (the plain single-model replacement of the baseline)
- separate cutoffs for established and thin-file applicants (one model, two cutoffs)
plus a control: the logistic baseline's own score with separate cutoffs.

Each model is saved, with its prep, per-segment calibrators, drift and chosen cutoffs, to
models/artifacts/all_applicant_<model>.joblib; score() turns raw feature rows into its
chance of default, for the app.

The test file (weeks 92-107) has already had its one-time evaluation, so this script
saves test-file scores but does not score them against solution.csv.

    python models/compare_all_applicant_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "models"))

from drift import drift_adjust, fit_thin_file_drift
from evaluate_test import BASELINE, decision_row, load_applicants
from evaluate_test import cutoffs as pipeline_cutoffs
from logistic_baseline import apply_calibrator, fit_calibrator
from notebooks.train_lightgbm import DEFAULT_PARAMS, apply_prep, fit_prep
from policy import DEFAULT_COST, REPAID_VALUE, SELECTION_DEFAULT_RATE, inclusive_profit_score
from splits import SEGMENT, get_features_target_segment, make_splits
from train_random_forest import BOOL_COLS, TEXT_COLS, fit_encoder

FEATURES_DIR = ROOT_DIR / "data" / "features"
PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
REPORTS_DIR = ROOT_DIR / "reports" / "all_applicant_models"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"
EXCLUDED_FEATURES = [SEGMENT, "external_coverage"]  # same as every other model
SETTINGS_END_WEEK = 69
CALIBRATION_END_WEEK = 72
CALIBRATION = "sigmoid"
CUTOFF_GRID = np.round(np.arange(0.10, 0.4001, 0.005), 3)

LGBM_PARAMS = {**DEFAULT_PARAMS, "metric": "binary_logloss", "learning_rate": 0.02, "verbose": -1}
LGBM_MAX_ROUNDS = 5_000
LGBM_EARLY_STOPPING = 200
# picked by weeks 64-69 LogLoss only; the holdout plays no part
_SAMPLED = {"feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}
LGBM_CANDIDATES = (
    {"num_leaves": 15, "min_child_samples": 300},
    {"num_leaves": 31, "min_child_samples": 300},
    {"num_leaves": 63, "min_child_samples": 500, "lambda_l2": 5.0},
    {"num_leaves": 15, "min_child_samples": 500, **_SAMPLED},
    {"num_leaves": 31, "min_child_samples": 500, **_SAMPLED},
    {"num_leaves": 31, "min_child_samples": 1000, **_SAMPLED, "lambda_l2": 10.0},
    {"num_leaves": 63, "min_child_samples": 1000, **_SAMPLED, "lambda_l2": 10.0},
    {"num_leaves": 31, "min_child_samples": 500, **_SAMPLED, "feature_fraction": 0.6},
    {"num_leaves": 63, "min_child_samples": 500, **_SAMPLED, "feature_fraction": 0.6, "lambda_l2": 10.0},
    {"num_leaves": 127, "min_child_samples": 1000, **_SAMPLED, "feature_fraction": 0.6, "lambda_l2": 10.0},
    {"num_leaves": 31, "min_child_samples": 300, "max_depth": 8, **_SAMPLED},
    {"num_leaves": 15, "min_child_samples": 1000, **_SAMPLED, "lambda_l2": 10.0},
)
# tuned on all applicants by train_random_forest.py (reports/random_forest/run_config.json)
FOREST_SETTINGS = {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 314, "max_features": 0.38}


# ------------- models --------------------------------
def train_lightgbm(X: dict, y: dict):
    rules = fit_prep(X["train"])
    data = {name: apply_prep(frame, rules) for name, frame in X.items()}
    best = None
    for candidate in LGBM_CANDIDATES:
        model = lgb.train(
            {**LGBM_PARAMS, **candidate},
            lgb.Dataset(data["train"], y["train"]),
            num_boost_round=LGBM_MAX_ROUNDS,
            valid_sets=[lgb.Dataset(data["settings"], y["settings"])],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
        )
        loss = log_loss(y["settings"], model.predict(data["settings"], num_iteration=model.best_iteration))
        print(f"  LightGBM {candidate}: {model.best_iteration} trees, weeks 64-69 LogLoss {loss:.4f}")
        if best is None or loss < best[0]:
            best = (loss, model, candidate)
    _, model, candidate = best
    print(f"  picked {candidate}")
    return {"kind": "lightgbm", "model": model, "prep_rules": rules,
            "best_iteration": model.best_iteration, "params": candidate}


def forest_prep(X: pd.DataFrame, encoder) -> pd.DataFrame:
    """train_random_forest.py's prep: one-hot text columns, booleans as 0/1, NaN left for the trees."""
    onehot = pd.DataFrame(
        np.asarray(encoder.transform(X[TEXT_COLS])), columns=encoder.get_feature_names_out(TEXT_COLS), index=X.index
    )
    X = X.drop(columns=TEXT_COLS).copy()
    for col in BOOL_COLS:
        X[col] = X[col].astype(int)
    return pd.concat([X, onehot], axis=1)


def train_forest(X: dict, y: dict):
    encoder = fit_encoder(X["train"])
    data = {name: forest_prep(frame, encoder) for name, frame in X.items()}
    model = RandomForestClassifier(**FOREST_SETTINGS, n_jobs=-1, random_state=42)
    model.fit(data["train"], y["train"])
    return {"kind": "random_forest", "model": model, "encoder": encoder,
            "feature_columns": list(data["train"].columns), "params": FOREST_SETTINGS}


def raw_scores(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Uncalibrated chance of default from model features (EXCLUDED_FEATURES already dropped)."""
    if bundle["kind"] == "lightgbm":
        return bundle["model"].predict(apply_prep(X, bundle["prep_rules"]), num_iteration=bundle["best_iteration"])
    prepared = forest_prep(X, bundle["encoder"]).reindex(columns=bundle["feature_columns"], fill_value=0)
    return bundle["model"].predict_proba(prepared)[:, 1]


def fit_segment_calibrators(raw: np.ndarray, y, seg: np.ndarray) -> dict:
    """One sigmoid per segment, fitted on weeks 70-72."""
    return {group: fit_calibrator(CALIBRATION, raw[seg == group], y[seg == group]) for group in (0, 1)}


def score(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Calibrated, drift-adjusted chance of default for raw feature rows (needs WEEK_NUM and
    is_thin_file). The app scores applicants with this too."""
    features = frame.drop(columns=["case_id", "date_decision", "WEEK_NUM", "MONTH", "target"], errors="ignore")
    raw = raw_scores(bundle, features.drop(columns=EXCLUDED_FEATURES, errors="ignore"))
    seg = frame[SEGMENT].to_numpy()
    p = np.empty_like(raw)
    for group, calibrator in bundle["calibrators"].items():
        rows = seg == group
        if rows.any():  # one applicant at a time leaves the other segment empty
            p[rows] = apply_calibrator(CALIBRATION, calibrator, raw[rows])
    return with_drift(p, frame, bundle["drift"])


def with_drift(p: np.ndarray, frame: pd.DataFrame, drift: dict) -> np.ndarray:
    """Thin-file risk falls over time; established risk is flat, so only thin-file rows move."""
    thin = frame[SEGMENT].to_numpy() == 1
    out = p.copy()
    out[thin] = drift_adjust(p[thin], frame["WEEK_NUM"].to_numpy()[thin], drift)
    return out


# ------------- policies --------------------------------
def sweep(p: np.ndarray, y: np.ndarray, thin: np.ndarray) -> pd.DataFrame:
    """Every (established cutoff, thin-file cutoff) pair on the grid."""
    rows = []
    repaid = y == 0
    for established in CUTOFF_GRID:
        for thin_cut in CUTOFF_GRID:
            approved = np.where(thin, p < thin_cut, p < established)
            profit = (approved & repaid).sum() * REPAID_VALUE + (approved & ~repaid).sum() * DEFAULT_COST
            gap = approved[repaid & ~thin].mean() - approved[repaid & thin].mean()
            rows.append({
                "established_cutoff": established, "thin_file_cutoff": thin_cut,
                "default_rate_of_approved": y[approved].mean() if approved.any() else 0.0,
                "expected_profit": profit, "inclusion_gap": gap,
                "inclusive_profit_score": inclusive_profit_score(profit, gap),
            })
    return pd.DataFrame(rows)


def pick(table: pd.DataFrame, baseline_profit: float):
    """Same rule as the pipelines: highest score, default <= 10.3%, profit >= baseline."""
    allowed = table[
        (table["default_rate_of_approved"] <= SELECTION_DEFAULT_RATE)
        & (table["expected_profit"] >= baseline_profit)
    ]
    if allowed.empty:
        return None
    best = allowed.sort_values(["inclusive_profit_score", "expected_profit"], ascending=False).iloc[0]
    return float(best["established_cutoff"]), float(best["thin_file_cutoff"])


def model_quality(name: str, p: np.ndarray, y: np.ndarray, group: str) -> dict:
    return {
        "model": name, "applicants": group, "rows": len(y),
        "roc_auc": roc_auc_score(y, p), "logloss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "actual_default_rate": y.mean(), "mean_predicted_default": p.mean(),
    }


def main() -> None:
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv", low_memory=False)
    test_df = pd.read_csv(FEATURES_DIR / "test_features.csv", low_memory=False)
    splits = make_splits(train_df, test_df, verbose=False)
    tune = splits["tune"]
    frames = {
        "train": splits["train"],
        "settings": tune[tune["WEEK_NUM"] <= SETTINGS_END_WEEK],
        "calibration": tune[tune["WEEK_NUM"].between(SETTINGS_END_WEEK + 1, CALIBRATION_END_WEEK)],
        "cutoff": tune[tune["WEEK_NUM"] > CALIBRATION_END_WEEK],
        "holdout": splits["holdout"],
        "score": splits["score"],
    }
    frames = {name: frame.reset_index(drop=True) for name, frame in frames.items()}
    X, y, seg = {}, {}, {}
    for name, frame in frames.items():
        features, target, segment = get_features_target_segment(frame)
        X[name] = features.drop(columns=EXCLUDED_FEATURES, errors="ignore")
        y[name], seg[name] = target, segment.to_numpy()

    drift = fit_thin_file_drift(pd.concat([frames["train"], frames["settings"]]))
    print(f"Thin-file default log-odds change per week: {drift['slope']:+.5f}")

    # baseline (logistic) decisions and score on weeks 73-75 and the holdout
    logistic = pd.concat([
        pd.read_csv(PREDICTIONS_DIR / "logistic_policy_validation_predictions.csv"),
        pd.read_csv(PREDICTIONS_DIR / "logistic_holdout_predictions.csv"),
    ])[["case_id", "predicted_default_probability", "first_pass_approve"]]
    cut = frames["cutoff"][["case_id", SEGMENT, "target"]].merge(logistic, on="case_id", validate="one_to_one")
    cut_y, cut_thin = cut["target"].to_numpy(), cut[SEGMENT].to_numpy() == 1
    base_approved = cut["first_pass_approve"].astype(bool).to_numpy()
    base_profit = ((base_approved & (cut_y == 0)).sum() * REPAID_VALUE
                   + (base_approved & (cut_y == 1)).sum() * DEFAULT_COST)

    # holdout: baseline, pipelines and these models on the same applicants
    holdout = load_applicants("holdout", Path())
    picked_pipelines = pipeline_cutoffs(holdout)
    hold_frame = frames["holdout"][["case_id", "WEEK_NUM"]]
    holdout = holdout.merge(hold_frame, on="case_id", validate="one_to_one")
    hold_y, hold_thin = holdout["target"].to_numpy(), holdout[SEGMENT].to_numpy() == 1
    baseline = holdout["first_pass_approve"]

    decisions = [decision_row(holdout, baseline, BASELINE, np.nan)]
    for model, cutoff in picked_pipelines.items():
        approved = baseline | (holdout["referred"] & (holdout[f"p_{model}"] < cutoff))
        decisions.append(decision_row(holdout, approved, f"Pipeline: baseline + {model} second look", cutoff))
    quality = [model_quality(BASELINE, holdout["p_baseline"].to_numpy(), hold_y, "all")]
    quality.append(model_quality(BASELINE, holdout.loc[hold_thin, "p_baseline"].to_numpy(), hold_y[hold_thin], "thin-file"))
    referred = holdout["referred"].to_numpy()
    quality.append(model_quality(BASELINE, holdout.loc[referred, "p_baseline"].to_numpy(), hold_y[referred], "referred"))
    chosen = []

    def add_policies(name: str, p_cut: np.ndarray, p_hold: np.ndarray) -> None:
        table = sweep(p_cut, cut_y, cut_thin)
        one = table[table["established_cutoff"] == table["thin_file_cutoff"]]
        for policy, candidates in (("one cutoff", one), ("separate thin-file cutoff", table)):
            picked = pick(candidates, base_profit)
            label = f"{name}, {policy}"
            if picked is None:
                print(f"  {label}: no cutoff meets the rule on weeks 73-75")
                continue
            established, thin_cut = picked
            approved = pd.Series(np.where(hold_thin, p_hold < thin_cut, p_hold < established), index=holdout.index)
            row = decision_row(holdout, approved, label, np.nan)
            row.update({"established_cutoff": established, "thin_file_cutoff": thin_cut})
            decisions.append(row)
            chosen.append({"policy": label, "established_cutoff": established, "thin_file_cutoff": thin_cut})

    # control: the logistic score itself with separate cutoffs
    hold_logistic = holdout["p_baseline"].to_numpy()
    add_policies("Logistic score", cut["predicted_default_probability"].to_numpy(), hold_logistic)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for name, trainer in (("LightGBM", train_lightgbm), ("Random forest", train_forest)):
        print(f"\nTraining {name} on all applicants, weeks 0-63 ...")
        bundle = trainer(X, y)
        bundle["calibrators"] = fit_segment_calibrators(
            raw_scores(bundle, X["calibration"]), y["calibration"], seg["calibration"]
        )
        bundle["drift"] = drift
        p = {split: score(bundle, frames[split]) for split in ("cutoff", "holdout", "score")}
        p_hold = holdout[["case_id"]].merge(
            pd.DataFrame({"case_id": frames["holdout"]["case_id"], "p": p["holdout"]}), on="case_id"
        )["p"].to_numpy()
        p_cut = cut[["case_id"]].merge(
            pd.DataFrame({"case_id": frames["cutoff"]["case_id"], "p": p["cutoff"]}), on="case_id"
        )["p"].to_numpy()
        label = f"All-applicant {name}"
        quality.append(model_quality(label, p_hold, hold_y, "all"))
        quality.append(model_quality(label, p_hold[hold_thin], hold_y[hold_thin], "thin-file"))
        quality.append(model_quality(label, p_hold[referred], hold_y[referred], "referred"))
        add_policies(label, p_cut, p_hold)
        slug = name.lower().replace(" ", "_")
        picked = {row["policy"].split(", ")[1]: row for row in chosen if row["policy"].startswith(label)}
        bundle.update({
            "cutoff": picked["one cutoff"]["established_cutoff"] if "one cutoff" in picked else None,
            "separate_cutoffs": picked.get("separate thin-file cutoff"),
            "calibration_method": CALIBRATION,
            "excluded_features": EXCLUDED_FEATURES,
        })
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, ARTIFACTS_DIR / f"all_applicant_{slug}.joblib", compress=3)
        for split in ("holdout", "score"):
            pd.DataFrame({"case_id": frames[split]["case_id"], SEGMENT: seg[split], "p_default": p[split]}).to_csv(
                PREDICTIONS_DIR / f"all_applicant_{slug}_{split}.csv", index=False
            )

    table = pd.DataFrame(decisions)
    first = table.iloc[0]
    for column in ("approved", "expected_profit", "inclusive_profit_score", "inclusion_gap"):
        table[f"{column}_vs_baseline"] = table[column] - first[column]
    quality_table = pd.DataFrame(quality)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "decision_quality.csv", index=False)
    quality_table.to_csv(REPORTS_DIR / "model_quality.csv", index=False)
    (REPORTS_DIR / "run_config.json").write_text(json.dumps({
        "weeks": {"fit": "0-63", "settings": "64-69", "calibration": "70-72", "cutoffs": "73-75", "holdout": "76-91"},
        "forest_settings": FOREST_SETTINGS, "lightgbm_candidates": LGBM_CANDIDATES,
        "thin_file_drift_per_week": drift["slope"], "chosen_cutoffs": chosen,
    }, indent=2, default=str))

    pd.set_option("display.width", 220)
    print("\nModel quality, holdout weeks 76-91:")
    print(quality_table.round(4).to_string(index=False))
    print("\nDecision quality, holdout weeks 76-91:")
    summary = table[["policy", "approved_vs_baseline", "default_rate_of_approved", "meets_ceiling",
                     "expected_profit_vs_baseline", "inclusion_gap", "inclusive_profit_score_vs_baseline"]].copy()
    summary["default_rate_of_approved"] = summary["default_rate_of_approved"].map("{:.2%}".format)
    summary["inclusion_gap"] = (summary["inclusion_gap"] * 100).map("{:.1f} pts".format)
    for column in ("expected_profit_vs_baseline", "inclusive_profit_score_vs_baseline"):
        summary[column] = summary[column].map("{:+,.0f}".format)
    print(summary.to_string(index=False))
    print(f"\nSaved to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
