"""How sure are we that one model beats the other? Bootstrap the holdout (weeks 76-91).

Resamples the holdout applicants with replacement and recomputes, for LightGBM and the
random forest, each policy's Inclusive Profit Score, profit, inclusion gap and the
model's ROC AUC, with the cutoffs the training scripts already picked on weeks 73-75.
Reports LightGBM minus random forest with a 95% interval: an interval that straddles 0
means the holdout cannot tell the two apart.

    python models/bootstrap_policy_gap.py [--draws 1000]

Reads the same saved predictions as models/evaluate_test.py; trains nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "models"))

from evaluate_test import all_applicant_policies, cutoffs, load_applicants
from policy import DEFAULT_COST, REPAID_VALUE, inclusive_profit_score

REPORTS_DIR = ROOT_DIR / "reports" / "model_choice"
SEED = 42


def policy_numbers(approved: np.ndarray, target: np.ndarray, thin: np.ndarray, weight: np.ndarray) -> dict:
    """Profit, inclusion gap and score with each applicant counted `weight` times."""
    repaid = target == 0
    profit = float((weight * approved * repaid).sum() * REPAID_VALUE
                   + (weight * approved * ~repaid).sum() * DEFAULT_COST)
    est, thn = repaid & ~thin, repaid & thin
    gap = (weight * approved * est).sum() / (weight * est).sum() - (weight * approved * thn).sum() / (weight * thn).sum()
    return {"profit": profit, "inclusion_gap": float(gap),
            "inclusive_profit_score": float(inclusive_profit_score(profit, gap))}


def main(draws: int) -> None:
    frame = load_applicants("holdout", Path())
    target = frame["target"].to_numpy()
    thin = frame["is_thin_file"].to_numpy() == 1
    baseline = frame["first_pass_approve"].to_numpy()
    referred = frame["referred"].to_numpy()

    # decisions per policy, and the score whose AUC goes with it
    comparisons = {}
    by_name = {p["policy"]: p for p in all_applicant_policies()}
    for policy in ("one cutoff", "separate thin-file cutoff"):
        pair = {}
        for model in ("LightGBM", "Random forest"):
            chosen = by_name[f"All-applicant {model}, {policy}"]
            p = frame[f"p_All-applicant {model}"].to_numpy()
            approved = p < np.where(thin, chosen["thin_file_cutoff"], chosen["established_cutoff"])
            pair[model] = (approved, p, np.ones(len(frame), bool))
        comparisons[f"All-applicant, {policy}"] = pair
    picked = cutoffs(frame)
    pair = {}
    for model in ("LightGBM", "Random forest"):
        p = frame[f"p_{model}"].to_numpy()
        approved = baseline | (referred & (p < picked[model]))
        pair[model] = (approved, np.nan_to_num(p), referred)   # AUC on the referred applicants
    comparisons["Second look (baseline + model)"] = pair

    rng = np.random.default_rng(SEED)
    n = len(frame)
    weights = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    rows = []
    for name, pair in comparisons.items():
        actual = {}
        samples = {key: [] for key in ("inclusive_profit_score", "profit", "inclusion_gap", "roc_auc")}
        for weight in [np.ones(n, int), *weights]:
            diff = {}
            for model, sign in (("LightGBM", 1), ("Random forest", -1)):
                approved, p, auc_rows = pair[model]
                numbers = policy_numbers(approved, target, thin, weight)
                rows_used = auc_rows & (weight > 0)
                numbers["roc_auc"] = roc_auc_score(target[rows_used], p[rows_used], sample_weight=weight[rows_used])
                for key, value in numbers.items():
                    diff[key] = diff.get(key, 0.0) + sign * value
            if not actual:
                actual = diff
            else:
                for key in samples:
                    samples[key].append(diff[key])
        for key, values in samples.items():
            low, high = np.percentile(values, [2.5, 97.5])
            rows.append({
                "comparison": name, "metric": key, "lightgbm_minus_forest": actual[key],
                "ci_low": low, "ci_high": high, "lightgbm_better_share": float(
                    np.mean(np.asarray(values) < 0 if key == "inclusion_gap" else np.asarray(values) > 0)),
                "draws": draws,
            })
    table = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "bootstrap.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"LightGBM minus random forest on weeks 76-91, {draws} bootstrap draws (95% interval):")
    print(table.drop(columns="draws").round(5).to_string(index=False))
    print(f"\nSaved {REPORTS_DIR / 'bootstrap.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=1000)
    main(parser.parse_args().draws)
