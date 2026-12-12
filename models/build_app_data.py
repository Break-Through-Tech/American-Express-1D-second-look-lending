"""Package what the Streamlit app reads into app_data/, so the app runs right after cloning.

The app never reads data/ directly. Run this as the last pipeline step, after the models
are trained, and commit app_data/ (plus the model files in models/artifacts) whenever the
results should change for everyone:

    python models/build_app_data.py

Reads (local, gitignored):
    data/predictions/logistic_holdout_predictions.csv     baseline score + decision
    data/predictions/all_applicant_*_holdout.csv           compare_all_applicant_models.py
    data/predictions/second_look_lightgbm_holdout.csv      train_second_look_lightgbm.py (optional)
    data/predictions/two_stage_random_forest_holdout.csv   train_second_look_random_forest.py (optional)
    data/features/train_features.csv                       sample applicants, consumer template
    models/artifacts/*.joblib                              cutoffs and thresholds

Writes (committed):
    app_data/holdout_scores.parquet     one row per holdout applicant, one score column per model
    app_data/sample_applicants.parquet  raw feature rows for the "Score an applicant" page
    app_data/consumer_template.joblib   typical thin-file applicant for the eligibility form
    app_data/manifest.json              thresholds, cutoffs, models included, build date
and re-saves the random forest artifacts compressed.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "models"))

from models.consumer_profile import thin_file_template

PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
FEATURES_PATH = ROOT_DIR / "data" / "features" / "train_features.csv"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"
APP_DATA_DIR = ROOT_DIR / "app_data"

BASELINE = "logistic_regression"
# model name -> (prediction file, probability column, artifact, cutoff key in the artifact)
MAIN_MODELS = {
    "all_applicant_lightgbm": ("all_applicant_lightgbm_holdout.csv", "p_default",
                               "all_applicant_lightgbm.joblib", "cutoff"),
    "all_applicant_random_forest": ("all_applicant_random_forest_holdout.csv", "p_default",
                                    "all_applicant_random_forest.joblib", "cutoff"),
}
SECOND_LOOKS = {
    "second_look_lightgbm": ("second_look_lightgbm_holdout.csv", "p_default",
                             "second_look_lightgbm.joblib", "second_look_cutoff"),
    "second_look_random_forest": ("two_stage_random_forest_holdout.csv", "p_second_look",
                                  "second_look_random_forest.joblib", "second_look_cutoff"),
}
# the team's pick among the second looks, highlighted by the app; the reason shown with it
# is written from the bootstrap in reports/model_choice/bootstrap.csv (models/bootstrap_policy_gap.py)
CHOSEN_SECOND_LOOK = "second_look_lightgbm"
BOOTSTRAP = ROOT_DIR / "reports" / "model_choice" / "bootstrap.csv"
BOOTSTRAP_COMPARISON = "Second look (baseline + model)"
# random forests are large; the app loads these for live scoring
COMPRESS = ("all_applicant_random_forest.joblib", "second_look_random_forest.joblib")
# applicants offered on the "Score an applicant" page: this many per
# thin-file x baseline decision x outcome group
SAMPLE_PER_GROUP = 100


def cutoff_from(artifact: str, key: str) -> float | None:
    path = ARTIFACTS_DIR / artifact
    if not path.is_file():
        return None
    value = joblib.load(path).get(key)
    return None if value is None else float(value)


def choice_reason() -> list[str]:
    """Why the LightGBM second look, as short points, from the bootstrap's
    LightGBM-minus-forest intervals and the model file sizes."""
    def usd(value: float) -> str:
        return f"{'-' if value < 0 else ''}${abs(value):,.0f}"

    points = []
    if BOOTSTRAP.is_file():
        table = pd.read_csv(BOOTSTRAP).set_index(["comparison", "metric"])
        row = table.loc[(BOOTSTRAP_COMPARISON, "inclusive_profit_score")]
        gap, low, high = row["lightgbm_minus_forest"], row["ci_low"], row["ci_high"]
        if low > 0:
            points.append(f"**Higher Inclusive Profit Score:** LightGBM leads by {usd(gap)} on the holdout "
                          f"(95% bootstrap interval {usd(low)} to {usd(high)}).")
        else:
            leader = (f"the random forest scores {usd(-gap)} higher" if gap < 0
                      else f"LightGBM scores {usd(gap)} higher")
            points.append(f"**On par on Inclusive Profit Score:** {leader} on the holdout, but the 95% bootstrap "
                          f"interval ({usd(low)} to {usd(high)}) includes zero.")
        tied = [label for metric, label in (("profit", "profit"), ("roc_auc", "ROC AUC"))
                if table.loc[(BOOTSTRAP_COMPARISON, metric), "ci_low"] <= 0
                <= table.loc[(BOOTSTRAP_COMPARISON, metric), "ci_high"]]
        if tied:
            joined = " and ".join(tied)
            points.append(f"**Tied on {joined}:** the bootstrap intervals include zero.")
        gap_row = table.loc[(BOOTSTRAP_COMPARISON, "inclusion_gap")]
        if gap_row["ci_low"] > 0:   # LightGBM's fairness gap is reliably wider
            points.append(f"**Trade-off:** the random forest leaves a slightly smaller fairness gap "
                          f"({gap_row['lightgbm_minus_forest'] * 100:.1f} pts).")
        elif gap_row["ci_high"] < 0:
            points.append(f"**Smaller fairness gap:** by {-gap_row['lightgbm_minus_forest'] * 100:.1f} pts.")
    sizes = {name: (ARTIFACTS_DIR / f"{name}.joblib").stat().st_size / 1e6
             for name in ("second_look_lightgbm", "second_look_random_forest")
             if (ARTIFACTS_DIR / f"{name}.joblib").is_file()}
    if len(sizes) == 2:
        points.append(f"**Lighter and faster:** LightGBM's model file is {sizes['second_look_lightgbm']:.2f} MB "
                      f"against the random forest's {sizes['second_look_random_forest']:.1f} MB, so it loads "
                      "and scores applicants faster.")
    return points


def main() -> None:
    frame = pd.read_csv(
        PREDICTIONS_DIR / "logistic_holdout_predictions.csv",
        usecols=["case_id", "target", "is_thin_file", "predicted_default_probability", "first_pass_approve"],
    ).rename(columns={"predicted_default_probability": f"p_{BASELINE}"})
    frame["first_pass_approve"] = frame["first_pass_approve"].astype(bool)
    referred = (frame["is_thin_file"] == 1) & ~frame["first_pass_approve"]

    stage1 = joblib.load(ARTIFACTS_DIR / "logistic_pipeline.joblib")
    manifest = {"built": date.today().isoformat(), "stage1_threshold": float(stage1["stage1_threshold"]),
                "cutoffs": {}, "models": [], "second_looks": []}

    for kind, models in (("models", MAIN_MODELS), ("second_looks", SECOND_LOOKS)):
        for name, (filename, column, artifact, key) in models.items():
            path = PREDICTIONS_DIR / filename
            cutoff = cutoff_from(artifact, key)
            if not path.is_file() or cutoff is None:
                print(f"Skipping {name}: needs {filename} and a {key} in {artifact}")
                continue
            scores = pd.read_csv(path, usecols=["case_id", column]).rename(columns={column: f"p_{name}"})
            merged = frame.merge(scores, on="case_id", how="left", validate="one_to_one")
            # same coverage rules as the app: main models score everyone, second looks the referred
            needed = merged.index == merged.index if kind == "models" else referred
            if merged.loc[needed, f"p_{name}"].isna().any():
                print(f"Skipping {name}: {filename} does not cover every applicant it should. Retrain it.")
                continue
            if kind == "second_looks":
                merged.loc[~referred, f"p_{name}"] = float("nan")   # only referred applicants get a second look
            frame = merged
            manifest[kind].append(name)
            manifest["cutoffs"][name] = cutoff

    if CHOSEN_SECOND_LOOK in manifest["second_looks"]:
        manifest["chosen_second_look"] = CHOSEN_SECOND_LOOK
        manifest["choice_reason"] = choice_reason()

    APP_DATA_DIR.mkdir(exist_ok=True)
    frame.to_parquet(APP_DATA_DIR / "holdout_scores.parquet", index=False)

    features = pd.read_csv(FEATURES_PATH, low_memory=False)
    sample_ids = frame.groupby(["is_thin_file", "first_pass_approve", "target"]).head(SAMPLE_PER_GROUP)["case_id"]
    features[features["case_id"].isin(sample_ids)].to_parquet(APP_DATA_DIR / "sample_applicants.parquet", index=False)
    joblib.dump((thin_file_template(features), list(features.columns)), APP_DATA_DIR / "consumer_template.joblib")
    (APP_DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for filename in COMPRESS:
        path = ARTIFACTS_DIR / filename
        if path.is_file():
            joblib.dump(joblib.load(path), path, compress=3)

    print(f"Models: {manifest['models']}; second looks: {manifest['second_looks']}")
    for path in [*sorted(APP_DATA_DIR.iterdir()), *(ARTIFACTS_DIR / name for name in COMPRESS)]:
        if path.is_file():
            print(f"  {path.relative_to(ROOT_DIR)}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
