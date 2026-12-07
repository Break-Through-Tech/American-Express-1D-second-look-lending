"""Final, one-time evaluation of the baseline and both second-look pipelines.

Scores the saved decisions for the test file (weeks 92-107) against the answer key,
solution.csv, using the challenge overview's metrics:

- Model quality, on the thin-file applicants the baseline turns down (the only
  applicants the second looks score): ROC-AUC, LogLoss, Brier, mean predicted vs.
  actual default rate, and a reliability curve.
- Decision quality, on every applicant: default rate of approved loans vs. the
  ceiling, expected profit, thin-file inclusion gap and Inclusive Profit Score, each
  compared with the baseline (the single-threshold logistic policy). Also the
  benchmark: the baseline approving the same number of extra applicants by its own score.
- The all-applicant models (compare_all_applicant_models.py), which make every decision
  themselves, with the cutoffs that script picked on weeks 73-75, and its control: the
  logistic score with separate established / thin-file cutoffs. These were built after
  the first test run, so report them as a second look at the test file.

Nothing is trained, tuned or re-scored here: the script only reads the predictions
and cutoffs the training scripts already saved, so run it once, after committing.

    python models/evaluate_test.py --split holdout   # dry run on weeks 76-91 (already seen)
    python models/evaluate_test.py                   # the one-time test on weeks 92-107

solution.csv stays outside the repo; pass --solution if it is not in the default place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "models"))

from policy import DEFAULT_COST, MAX_APPROVED_DEFAULT_RATE, REPAID_VALUE, inclusive_profit_score

PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"
DEFAULT_SOLUTION = Path.home() / "Downloads" / "synth_home_credit" / "solution.csv"

BASELINE = "Baseline (logistic regression)"
# per split: Stage 1 file, then each second look's (file, probability column)
FILES = {
    "test": {
        "stage1": "logistic_score_predictions.csv",
        "LightGBM": ("second_look_lightgbm_score.csv", "p_default"),
        "Random forest": ("two_stage_random_forest_score.csv", "p_second_look"),
        "all_applicant": "score",
        "weeks": "92-107",
    },
    "holdout": {
        "stage1": "logistic_holdout_predictions.csv",
        "LightGBM": ("second_look_lightgbm_holdout.csv", "p_default"),
        "Random forest": ("two_stage_random_forest_holdout.csv", "p_second_look"),
        "all_applicant": "holdout",
        "weeks": "76-91",
    },
}
# models trained on every applicant: name -> prediction file prefix
ALL_APPLICANT = {
    "All-applicant LightGBM": "all_applicant_lightgbm",
    "All-applicant Random forest": "all_applicant_random_forest",
}
ALL_APPLICANT_CONFIG = ROOT_DIR / "reports" / "all_applicant_models" / "run_config.json"
ARTIFACTS = {
    "LightGBM": "second_look_lightgbm.joblib",
    "Random forest": "second_look_random_forest.joblib",
}


def load_applicants(split: str, solution_path: Path) -> pd.DataFrame:
    """One row per applicant: baseline decision and score, each second look's score, target."""
    files = FILES[split]
    stage1 = pd.read_csv(PREDICTIONS_DIR / files["stage1"]).rename(
        columns={"predicted_default_probability": "p_baseline"}
    )
    frame = stage1[["case_id", "is_thin_file", "p_baseline", "first_pass_approve"]].copy()
    frame["first_pass_approve"] = frame["first_pass_approve"].astype(bool)
    frame["referred"] = (frame["is_thin_file"] == 1) & ~frame["first_pass_approve"]

    if split == "test":
        if not solution_path.is_file():
            raise FileNotFoundError(f"Missing {solution_path}. Pass --solution with its path.")
        targets = pd.read_csv(solution_path)[["case_id", "target"]]
    else:
        targets = stage1[["case_id", "target"]]
    frame = frame.merge(targets, on="case_id", how="left", validate="one_to_one")
    if frame["target"].isna().any():
        raise ValueError(f"{int(frame['target'].isna().sum()):,} applicants have no target")
    frame["target"] = frame["target"].astype(int)

    # second looks are optional: skip any whose saved scores are missing or out of sync
    for model in ARTIFACTS:
        path, column = files[model]
        try:
            scores = pd.read_csv(PREDICTIONS_DIR / path, usecols=["case_id", column])
        except (OSError, ValueError) as error:
            print(f"Skipping the {model} second look: cannot read {path} ({error})")
            continue
        merged = frame.merge(
            scores.rename(columns={column: f"p_{model}"}), on="case_id", how="left", validate="one_to_one"
        )
        # every referred applicant must have a second-look score, or the files are out of sync
        missing = merged["referred"] & merged[f"p_{model}"].isna()
        if missing.any():
            print(
                f"Skipping the {model} second look: {int(missing.sum()):,} referred applicants have no "
                "score in its file. Rerun its training script so its routes match the current logistic model."
            )
            continue
        frame = merged
        # only referred applicants reach the second look
        frame.loc[~frame["referred"], f"p_{model}"] = np.nan

    for model, prefix in ALL_APPLICANT.items():
        path = PREDICTIONS_DIR / f"{prefix}_{files['all_applicant']}.csv"
        if not path.is_file():
            continue  # optional: written by compare_all_applicant_models.py
        scores = pd.read_csv(path, usecols=["case_id", "p_default"]).rename(columns={"p_default": f"p_{model}"})
        frame = frame.merge(scores, on="case_id", how="left", validate="one_to_one")
        if frame[f"p_{model}"].isna().any():
            raise ValueError(f"{model}: {path.name} does not cover every applicant. Rerun compare_all_applicant_models.py.")
    return frame


def all_applicant_policies() -> list[dict]:
    """Cutoffs compare_all_applicant_models.py picked on weeks 73-75, or [] if it has not run."""
    if not ALL_APPLICANT_CONFIG.is_file():
        return []
    return json.loads(ALL_APPLICANT_CONFIG.read_text())["chosen_cutoffs"]


def cutoffs(frame: pd.DataFrame) -> dict[str, float]:
    """The second-look cutoff each training script picked on weeks 73-75, for the second
    looks load_applicants kept and whose artifact records one."""
    picked = {}
    for model, filename in ARTIFACTS.items():
        path = ARTIFACTS_DIR / filename
        if f"p_{model}" not in frame or not path.is_file():
            continue
        cutoff = joblib.load(path).get("second_look_cutoff")
        if cutoff is None:
            print(f"Skipping the {model} second look: {filename} has no second_look_cutoff")
            continue
        picked[model] = float(cutoff)
    return picked


def decision_row(frame: pd.DataFrame, approved: pd.Series, policy: str, cutoff) -> dict:
    target = frame["target"]
    repaid = target == 0
    established = approved[repaid & (frame["is_thin_file"] == 0)].mean()
    thin_file = approved[repaid & (frame["is_thin_file"] == 1)].mean()
    profit = float((approved & repaid).sum() * REPAID_VALUE + (approved & ~repaid).sum() * DEFAULT_COST)
    default_rate = float(target[approved].mean())
    return {
        "policy": policy,
        "second_look_cutoff": cutoff,
        "approved": int(approved.sum()),
        "approval_rate": float(approved.mean()),
        "default_rate_of_approved": default_rate,
        "meets_ceiling": default_rate <= MAX_APPROVED_DEFAULT_RATE,
        "expected_profit": profit,
        "established_repayers_approved": float(established),
        "thin_file_repayers_approved": float(thin_file),
        "inclusion_gap": float(established - thin_file),
        "inclusive_profit_score": float(inclusive_profit_score(profit, established - thin_file)),
    }


def decision_quality(frame: pd.DataFrame, picked: dict[str, float]) -> pd.DataFrame:
    baseline = frame["first_pass_approve"]
    rows = [decision_row(frame, baseline, BASELINE, np.nan)]
    for model, cutoff in picked.items():
        approved = baseline | (frame["referred"] & (frame[f"p_{model}"] < cutoff))
        rows.append(decision_row(frame, approved, f"Baseline + {model} second look", cutoff))
        # benchmark: same number of extra approvals, picked by the baseline's own score
        extra = int((approved & ~baseline).sum())
        picks = frame.loc[frame["referred"], "p_baseline"].nsmallest(extra).index
        looser = baseline.copy()
        looser.loc[picks] = True
        rows.append(decision_row(frame, looser, f"Benchmark for {model}: baseline's own picks", np.nan))
    thin = frame["is_thin_file"] == 1
    for policy in all_applicant_policies():
        name = policy["policy"].split(",")[0]
        column = "p_baseline" if name == "Logistic score" else f"p_{name}"
        if column not in frame:
            continue
        approved = frame[column] < np.where(thin, policy["thin_file_cutoff"], policy["established_cutoff"])
        row = decision_row(frame, approved, policy["policy"], np.nan)
        row.update({"established_cutoff": policy["established_cutoff"], "thin_file_cutoff": policy["thin_file_cutoff"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    first = table.iloc[0]
    for column in ("expected_profit", "inclusive_profit_score", "approved"):
        table[f"{column}_vs_baseline"] = table[column] - first[column]
    table["inclusion_gap_vs_baseline"] = table["inclusion_gap"] - first["inclusion_gap"]
    return table


def model_quality(frame: pd.DataFrame) -> pd.DataFrame:
    """Every model on the referred applicants; the baseline and all-applicant models also on
    all applicants and on every thin-file applicant (the second looks only score the referred)."""
    groups = {
        "all": frame.index == frame.index,
        "thin-file": (frame["is_thin_file"] == 1).to_numpy(),
        "referred": frame["referred"].to_numpy(),
    }
    whole = {BASELINE: "p_baseline", **{m: f"p_{m}" for m in ALL_APPLICANT if f"p_{m}" in frame}}
    second = {f"Second-look {model}": f"p_{model}" for model in ARTIFACTS if f"p_{model}" in frame}
    rows = []
    for group, mask in groups.items():
        part = frame.loc[mask]
        target = part["target"]
        for name, column in {**whole, **(second if group == "referred" else {})}.items():
            rows.append({
                "model": name,
                "applicants": group,
                "rows": len(part),
                "roc_auc": roc_auc_score(target, part[column]),
                "logloss": log_loss(target, part[column], labels=[0, 1]),
                "brier": brier_score_loss(target, part[column]),
                "actual_default_rate": float(target.mean()),
                "mean_predicted_default": float(part[column].mean()),
            })
    return pd.DataFrame(rows)


def plot_reliability(frame: pd.DataFrame, weeks: str, path: Path) -> None:
    referred = frame.loc[frame["referred"]]
    figure, axis = plt.subplots(figsize=(5.5, 5))
    models = [(BASELINE, "p_baseline"), *[(f"{m} second look", f"p_{m}") for m in ARTIFACTS if f"p_{m}" in referred],
              *[(m, f"p_{m}") for m in ALL_APPLICANT if f"p_{m}" in referred]]
    for name, column in models:
        actual, predicted = calibration_curve(referred["target"], referred[column], n_bins=10, strategy="quantile")
        axis.plot(predicted, actual, marker="o", markersize=3, label=name)
    axis.plot([0, 0.7], [0, 0.7], "--", color="lightgray")
    axis.set(
        title=f"Referred thin-file applicants, weeks {weeks}",
        xlabel="Predicted chance of default",
        ylabel="Actual default rate",
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(split: str, solution_path: Path) -> None:
    weeks = FILES[split]["weeks"]
    frame = load_applicants(split, solution_path)
    picked = cutoffs(frame)
    quality = model_quality(frame)
    decisions = decision_quality(frame, picked)

    out_dir = ROOT_DIR / "reports" / ("final_test" if split == "test" else "final_holdout_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    quality.to_csv(out_dir / "model_quality.csv", index=False)
    decisions.to_csv(out_dir / "decision_quality.csv", index=False)
    plot_reliability(frame, weeks, out_dir / "reliability.png")

    pd.set_option("display.width", 200)
    print(f"Weeks {weeks}: {len(frame):,} applicants, {int(frame['referred'].sum()):,} referred to a second look")
    print(f"Default rate ceiling {MAX_APPROVED_DEFAULT_RATE:.1%}; cutoffs picked on weeks 73-75: "
          + ", ".join(f"{model} {cutoff:.1%}" for model, cutoff in picked.items()))
    print("\nModel quality (second looks score only the referred thin-file applicants):")
    print(quality.round(4).to_string(index=False))
    print("\nDecision quality (all applicants):")
    summary = decisions[[
        "policy", "approved_vs_baseline", "default_rate_of_approved", "meets_ceiling",
        "expected_profit_vs_baseline", "inclusion_gap", "inclusive_profit_score_vs_baseline",
    ]].copy()
    summary["default_rate_of_approved"] = summary["default_rate_of_approved"].map("{:.2%}".format)
    summary["inclusion_gap"] = (summary["inclusion_gap"] * 100).map("{:.1f} pts".format)
    for column in ("expected_profit_vs_baseline", "inclusive_profit_score_vs_baseline"):
        summary[column] = summary[column].map("{:+,.0f}".format)
    print(summary.to_string(index=False))
    print(f"\nSaved tables and reliability.png to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--split", choices=["test", "holdout"], default="test",
        help="test = the one-time final test on weeks 92-107; holdout = dry run on weeks 76-91",
    )
    parser.add_argument("--solution", type=Path, default=DEFAULT_SOLUTION, help="path to solution.csv")
    args = parser.parse_args()
    main(args.split, args.solution)
