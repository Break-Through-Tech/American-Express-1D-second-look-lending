"""
Streamlit demo for the Second-Look Lending models.

Run from the repository root:

    streamlit run app.py

Compares lending policies on the holdout applicants (weeks 76-91):

- Baseline: logistic regression alone (models/logistic_baseline.py).
- One model for every applicant: LightGBM or a random forest trained on all applicants,
  with thin-file risk adjusted for its downward trend over time and one approval
  cutoff (models/compare_all_applicant_models.py). These are the recommended policies.
- Earlier approach, for comparison: the baseline plus a second-look model for thin-file
  applicants it turns down (models/train_second_look_*.py).

Business impact shows profit and fairness for each policy. The applicant page scores
live with the packaged models when they load and otherwise falls back to the saved
holdout prediction. Model performance compares the models on all applicants or on
one segment.
"""

import sys
from typing import Any
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

ROOT_DIR = Path(__file__).resolve().parent
PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
ARTIFACTS_DIRS = [ROOT_DIR / "artifacts", ROOT_DIR / "models" / "artifacts"]
FEATURES_PATH = ROOT_DIR / "data" / "features" / "train_features.csv"

sys.path.insert(0, str(ROOT_DIR))
# the training scripts import their siblings (splits, drift, ...) by bare name
sys.path.insert(0, str(ROOT_DIR / "models"))
from models.policy import (
    DEFAULT_COST, INCLUSION_PENALTY_PER_POINT, MAX_APPROVED_DEFAULT_RATE, REPAID_VALUE,
    SELECTION_DEFAULT_RATE, inclusive_profit_score,
)
from models.predict_logistic import score_dataframe
from models.splits import get_features_target_segment

BASELINE = "logistic_regression"
STAGE1_PREDICTIONS = PREDICTIONS_DIR / "logistic_holdout_predictions.csv"
DEFAULT_CUTOFF = 0.20
TRAIN_COMMAND = "python models/compare_all_applicant_models.py"

# the recommended policies: one model scores every applicant, approve below one cutoff
MAIN_MODELS = {
    "all_applicant_lightgbm": {
        "short": "LightGBM",
        "predictions": PREDICTIONS_DIR / "all_applicant_lightgbm_holdout.csv",
        "artifact": "all_applicant_lightgbm.joblib",
    },
    "all_applicant_random_forest": {
        "short": "Random forest",
        "predictions": PREDICTIONS_DIR / "all_applicant_random_forest_holdout.csv",
        "artifact": "all_applicant_random_forest.joblib",
    },
}
# earlier approach, shown for comparison: each scores only thin-file applicants the
# baseline did not approve, so their columns are NaN for everyone else
SECOND_LOOK_MODELS = {
    "second_look_lightgbm": {
        "short": "LightGBM",
        "predictions": PREDICTIONS_DIR / "second_look_lightgbm_holdout.csv",
        "probability_column": "p_default",
        "artifact": "second_look_lightgbm.joblib",
    },
    "second_look_random_forest": {
        "short": "Random forest",
        "predictions": PREDICTIONS_DIR / "two_stage_random_forest_holdout.csv",
        "probability_column": "p_second_look",
        "artifact": "second_look_random_forest.joblib",
    },
}
LABELS = {
    BASELINE: "Logistic regression (baseline)",
    "all_applicant_lightgbm": "LightGBM",
    "all_applicant_random_forest": "Random forest",
}
POLICY_BASELINE = "Baseline (logistic regression)"
ARTIFACT_SPECS = {
    BASELINE: ("logistic_pipeline.joblib", "logistic_regression.joblib"),
    **{name: (spec["artifact"],) for name, spec in MAIN_MODELS.items()},
    **{name: (spec["artifact"],) for name, spec in SECOND_LOOK_MODELS.items()},
}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").title())


def find_artifact(filenames: tuple[str, ...]) -> Path | None:
    for folder in ARTIFACTS_DIRS:
        for filename in filenames:
            candidate = folder / filename
            if candidate.is_file():
                return candidate
    return None


@st.cache_data
def load_holdout() -> tuple[pd.DataFrame, list[str], list[str], dict[str, str]]:
    """One row per holdout applicant: target, segment, the baseline's probability and
    decision, and p_<model> for every model that loaded.

    Returns the frame, the main models and second looks that loaded, and why the rest did not.
    """
    frame = pd.read_csv(
        STAGE1_PREDICTIONS,
        usecols=["case_id", "target", "is_thin_file", "predicted_default_probability", "first_pass_approve"],
    ).rename(columns={"predicted_default_probability": f"p_{BASELINE}"})
    frame["first_pass_approve"] = frame["first_pass_approve"].astype(bool)
    frame["referred"] = (frame["is_thin_file"] == 1) & ~frame["first_pass_approve"]

    main: list[str] = []
    second: list[str] = []
    problems: dict[str, str] = {}
    for name, spec in MAIN_MODELS.items():
        path = spec["predictions"]
        if not path.is_file():
            problems[name] = f"no `{path.name}` found. Run `{TRAIN_COMMAND}` first."
            continue
        scores = pd.read_csv(path, usecols=["case_id", "p_default"]).rename(columns={"p_default": f"p_{name}"})
        merged = frame.merge(scores, on="case_id", how="left", validate="one_to_one")
        if merged[f"p_{name}"].isna().any():
            problems[name] = f"`{path.name}` does not cover every holdout applicant. Rerun `{TRAIN_COMMAND}`."
            continue
        frame = merged
        main.append(name)
    for name, spec in SECOND_LOOK_MODELS.items():
        path = spec["predictions"]
        if not path.is_file():
            continue  # optional comparison rows
        scores = pd.read_csv(path, usecols=["case_id", spec["probability_column"]])
        scores = scores.rename(columns={spec["probability_column"]: f"p_{name}"})
        merged = frame.merge(scores, on="case_id", how="left", validate="one_to_one")
        if not merged.loc[merged["referred"], f"p_{name}"].isna().any():
            frame = merged
            second.append(name)
    return frame, main, second, problems


def policy_summary(frame: pd.DataFrame, approved: pd.Series) -> dict:
    """Approval, risk, profit and inclusion numbers for one policy on the holdout."""
    repaid = frame["target"] == 0
    established = approved[repaid & (frame["is_thin_file"] == 0)].mean()
    thin_file = approved[repaid & (frame["is_thin_file"] == 1)].mean()
    # same value assumptions as the training scripts
    profit = float(
        (approved & repaid).sum() * REPAID_VALUE + (approved & ~repaid).sum() * DEFAULT_COST
    )
    return {
        "Approved": int(approved.sum()),
        "Default rate (approved)": frame.loc[approved, "target"].mean() if approved.any() else 0.0,
        "Expected profit": profit,
        "Inclusion gap": established - thin_file,
        "Inclusive Profit Score": float(inclusive_profit_score(profit, established - thin_file)),
    }


def model_approved(frame: pd.DataFrame, model: str, cutoff: float) -> pd.Series:
    """One model, one cutoff: approve every applicant below it."""
    return frame[f"p_{model}"] < cutoff


def pipeline_approved(frame: pd.DataFrame, model: str, cutoff: float) -> pd.Series:
    """Earlier approach: baseline approvals plus the referred thin-file applicants the second look approves."""
    return frame["first_pass_approve"] | (frame["referred"] & (frame[f"p_{model}"] < cutoff))


@st.cache_resource
def load_models(model_names: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, str]]:
    """Load packaged models without allowing an optional model to crash the app."""
    loaded: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for model_name in model_names:
        filenames = ARTIFACT_SPECS.get(model_name)
        if filenames is None:
            continue
        path = find_artifact(filenames)
        if path is None:
            errors[model_name] = "No packaged model artifact was found."
            continue
        try:
            loaded[model_name] = joblib.load(path)
        except Exception as error:
            errors[model_name] = f"Could not load {path.name}: {error}"
    return loaded, errors


@st.cache_data
def load_applicants(case_ids: tuple) -> pd.DataFrame:
    """Load the selected applicants' raw feature rows, indexed by case_id."""
    if not FEATURES_PATH.is_file():
        return pd.DataFrame()
    features = pd.read_csv(FEATURES_PATH, low_memory=False)
    return features[features["case_id"].isin(case_ids)].set_index("case_id")


def score_baseline(raw_row: pd.DataFrame, artifact: Any) -> float:
    # dict artifacts come from logistic_baseline.py
    if isinstance(artifact, dict):
        return float(score_dataframe(raw_row, artifact).iloc[0]["predicted_default_probability"])
    features, _, _ = get_features_target_segment(raw_row)
    return float(artifact.predict_proba(features)[0, 1])


def score_second_look_forest(raw_row: pd.DataFrame, artifact: dict) -> float:
    """The random forest second look's chance of default, from its artifact alone:
    the training script's prep, its calibrator and (if stored) the thin-file drift."""
    # imported here so a missing training dependency only turns off this scorer
    from models.drift import drift_adjust
    from models.logistic_baseline import apply_calibrator
    from models.train_second_look_random_forest import prep

    features, _, _ = get_features_target_segment(raw_row)
    prepared = prep(features.copy(), artifact["encoder"], artifact["dropped_columns"], artifact["edu_map"])
    raw = artifact["model"].predict_proba(prepared[artifact["feature_columns"]])[:, 1]
    p = apply_calibrator(artifact["calibration_method"], artifact["calibrator"], raw)
    if artifact.get("drift"):
        p = drift_adjust(p, raw_row["WEEK_NUM"].to_numpy(), artifact["drift"])
    return float(p[0])


# second looks the consumer page can score live; the best of these makes the decision
SECOND_LOOK_SCORERS = {"second_look_random_forest": score_second_look_forest}


@st.cache_data
def consumer_template() -> tuple[pd.Series, list[str]]:
    """A typical thin-file applicant and the features file's column order, for the consumer form."""
    from models.consumer_profile import thin_file_template

    features = pd.read_csv(FEATURES_PATH, low_memory=False)
    return thin_file_template(features), list(features.columns)


def score_main_model(raw_row: pd.DataFrame, artifact: dict) -> float:
    """The training script's own scoring: prep, per-segment calibration, thin-file drift."""
    # imported here so a missing training dependency only turns off live scoring
    from models.compare_all_applicant_models import score

    return float(score(artifact, raw_row)[0])


def recommended_cutoff(model: str) -> float:
    """The cutoff the training script picked on weeks 73-75."""
    loaded, _ = load_models((model,))
    artifact = loaded.get(model) or {}
    cutoff = artifact.get("cutoff", artifact.get("second_look_cutoff"))
    return float(cutoff) if cutoff is not None else DEFAULT_CUTOFF


def current_cutoff(model: str) -> float:
    """The cutoff chosen on the Business impact page, or the recommended one."""
    return float(st.session_state.get(f"cutoff_{model}", recommended_cutoff(model)))


def stage1_threshold() -> float | None:
    """The baseline's approval threshold, from its artifact."""
    loaded, _ = load_models((BASELINE,))
    logistic = loaded.get(BASELINE)
    if not isinstance(logistic, dict) or "stage1_threshold" not in logistic:
        return None
    return float(logistic["stage1_threshold"])


def in_sentence(name: str) -> str:
    """Lowercase a model name mid-sentence ("random forest"), but keep names like LightGBM."""
    return name if any(char.isupper() for char in name[1:]) else name.lower()


def percent(cutoff: float) -> str:
    """A cutoff as a percentage: 18% or 18.5%."""
    return f"{round(cutoff * 100, 1):g}%"


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def signed_money(value: float) -> str:
    return f"{'+' if value >= 0 else ''}{money(value)}"


def money_md(value: float) -> str:
    """money() for Markdown text: Streamlit reads text between two $ signs as LaTeX math."""
    return money(value).replace("$", "\\$")


def best_policy_card(label_text: str, title: str, rule: str, stats: list[tuple[str, str]]) -> str:
    """HTML for the green "best policy" box: a small label, a large title, a rule line and stats.

    stats holds (value, label) pairs, shown inline with the value in bold. The green is
    translucent so the box reads in both light and dark themes. Use &#36; for dollar
    signs: st.markdown would read text between two $ signs as LaTeX.
    """
    stats_line = "".join(
        f'<span><b style="font-size:1.25rem;">{value}</b> {stat_label}</span>'
        for value, stat_label in stats
    )
    html = f"""
<div style="background:rgba(33,195,84,0.10);border:1px solid rgba(33,195,84,0.45);
            border-radius:8px;padding:14px 18px;margin-bottom:12px;">
  <div style="font-size:0.9rem;opacity:0.75;">{label_text}</div>
  <div style="font-size:1.6rem;font-weight:700;line-height:1.3;">{title}</div>
  <div style="margin:2px 0 10px;">{rule}</div>
  <div style="display:flex;flex-wrap:wrap;column-gap:28px;row-gap:4px;">{stats_line}</div>
</div>
"""
    # one line: Markdown would turn indented HTML lines into code blocks
    return " ".join(html.split())


TONES = {"good": "33,195,84", "bad": "255,75,75", "neutral": "128,128,128"}


def stat_card(container, title: str, value: str, note: str = "", tone: str = "neutral") -> None:
    """A metric box whose text wraps instead of being cut off like st.metric's.

    tone colours the box: good (green), bad (red) or neutral (gray), translucent so it
    reads in light and dark themes.
    """
    rgb = TONES[tone]
    html = (
        f'<div style="border:1px solid rgba({rgb},0.45);background:rgba({rgb},0.08);'
        f'border-radius:8px;padding:10px 14px;margin-bottom:10px;">'
        f'<div style="font-size:0.85rem;opacity:0.8;">{title}</div>'
        f'<div style="font-size:1.4rem;font-weight:700;line-height:1.3;">{value}</div>'
        f'<div style="font-size:0.85rem;">{note}</div></div>'
    )
    # &#36;: st.markdown would read text between two $ signs as LaTeX
    container.markdown(html.replace("$", "&#36;"), unsafe_allow_html=True)


def notes(*points: str, title: str | None = None) -> None:
    """Explanations as a short bulleted list instead of one long caption."""
    text = (f"**{title}**\n\n" if title else "") + "\n".join(f"- {point}" for point in points)
    st.markdown(text)


def tone(good: bool) -> str:
    return "good" if good else "bad"


st.set_page_config(page_title="Second-Look Lending", layout="wide")
st.title("Second-Look Lending")

if not STAGE1_PREDICTIONS.is_file():
    st.warning(
        f"No baseline holdout predictions were found in `{PREDICTIONS_DIR}`. "
        "Run `python models/logistic_baseline.py` first."
    )
    st.stop()
try:
    preds, main_models, second_looks, model_problems = load_holdout()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Prediction files could not be loaded: {error}")
    st.stop()
if not main_models:
    for message in model_problems.values():
        st.warning(message)
    st.stop()


def show_missing_models() -> None:
    for name, message in model_problems.items():
        st.caption(f"{label(name)} not shown: {message}")


CONSUMER_PAGE = "Check my loan eligibility"
PAGES = [CONSUMER_PAGE, "Business impact", "Score an applicant", "Model performance"]
st.session_state.setdefault("page", PAGES[0])


def go_to(name: str) -> None:
    st.session_state["page"] = name


st.sidebar.markdown("**Pages**")
for name in PAGES:
    st.sidebar.button(
        name,
        on_click=go_to,
        args=(name,),
        width="stretch",
        type="primary" if st.session_state["page"] == name else "secondary",
    )
page = st.session_state["page"]
if page != CONSUMER_PAGE:
    st.caption(f"Testing on {len(preds):,} held-out applicants (weeks 76-91)")

baseline = policy_summary(preds, preds["first_pass_approve"])
summaries = {
    name: policy_summary(preds, model_approved(preds, name, recommended_cutoff(name))) for name in main_models
}
best_model = max(summaries, key=lambda name: summaries[name]["Inclusive Profit Score"])


if page == CONSUMER_PAGE:
    from models.consumer_profile import EDUCATION, FormAnswers, build_row, education_options

    st.subheader("Check my loan eligibility")
    st.markdown(
        "Answer a few questions to see whether you'd likely be approved. "
        "No credit history needed: we look at your income, the loan you want, and your history with us."
    )

    # the decision: the baseline first, then the best second look that can score live
    loaded, _ = load_models((BASELINE, *SECOND_LOOK_SCORERS))
    scorable = [name for name in second_looks if name in SECOND_LOOK_SCORERS and name in loaded]
    if BASELINE not in loaded or not scorable or not FEATURES_PATH.is_file():
        st.warning("The eligibility check is unavailable right now: a model or the applicant data could not be loaded.")
        st.stop()
    second_look = max(
        scorable,
        key=lambda name: policy_summary(preds, pipeline_approved(preds, name, recommended_cutoff(name)))[
            "Inclusive Profit Score"
        ],
    )
    template, feature_columns = consumer_template()

    def amount_input(label_text: str, value: float, key: str, help_text: str | None = None) -> float:
        return float(st.number_input(label_text, min_value=0, max_value=1_000_000, value=int(value),
                                     step=500, key=key, help=help_text))

    # each question group in its own bordered box
    about, loan, history = (column.container(border=True) for column in st.columns(3))
    with about:
        st.markdown("**About you**")
        age = st.number_input("How old are you?", min_value=18, max_value=80, value=40, key="consumer_age")
        education_choices = education_options(template)
        most_common = template[EDUCATION]
        education_label = st.selectbox(
            "What's your highest level of education?", list(education_choices),
            index=list(education_choices.values()).index(most_common) if most_common in education_choices.values() else 0,
            key="consumer_education",
        )
        income = amount_input("What is your monthly income?", 22_000, "consumer_income",
                              "Before tax, from your main job.")
        years_at_job = st.number_input("How many years have you worked at your current job?",
                                       min_value=0.0, max_value=50.0, value=4.0, step=0.5, key="consumer_years")
        co_applicant = st.radio("Are you applying with someone else?", ["No", "Yes"], horizontal=True,
                                key="consumer_co") == "Yes"
        co_income = amount_input("Their monthly income", 22_000, "consumer_co_income") if co_applicant else 0.0
    with loan:
        st.markdown("**The loan you want**")
        loan_amount = amount_input("How much do you want to borrow?", 15_000, "consumer_amount")
        months = st.slider("Over how many months do you want to repay?", 6, 60, 12, key="consumer_months")
        st.markdown(f"That's about **{loan_amount / months:,.0f} per month**.")
    with history:
        st.markdown("**Your history with us**")
        prior = st.number_input("How many times have you applied for a loan with us before?",
                                min_value=0, max_value=4, value=0, key="consumer_prior")
        prior_amount, months_since = 0.0, None
        if prior > 0:
            prior_amount = amount_input("About how much did you ask for last time?", 9_000, "consumer_prior_amount")
            if st.checkbox("We approved one of those loans", value=True, key="consumer_prior_approved"):
                months_since = float(st.number_input("How many months ago was that approval?",
                                                     min_value=0, max_value=240, value=30, key="consumer_months_since"))
        tax = st.radio("Is your income on record with the tax office?", ["Yes", "No"], horizontal=True,
                       key="consumer_tax") == "Yes"
        tax_income = (amount_input("Monthly income on those records", income, "consumer_tax_income")
                      if tax else 0.0)

    if st.button("Check my eligibility", type="primary"):
        answers = FormAnswers(
            age=float(age), monthly_income=income, years_at_job=float(years_at_job),
            has_co_applicant=co_applicant, co_applicant_income=co_income, loan_amount=loan_amount,
            repayment_months=int(months), prior_applications=int(prior), prior_amount=prior_amount,
            months_since_last_approval=months_since, has_tax_record=tax, tax_record_income=tax_income,
            education_code=education_choices[education_label],
        )
        if loan_amount <= 0 or income <= 0:
            st.info("Please enter your monthly income and the amount you want to borrow.")
            st.stop()
        row = build_row(answers, template, feature_columns)
        stage1 = score_dataframe(row, loaded[BASELINE]).iloc[0]
        p_baseline = float(stage1["predicted_default_probability"])
        p_second, second_cutoff = None, recommended_cutoff(second_look)
        if bool(stage1["first_pass_approve"]):
            approved, title = True, "You're pre-approved"
            message = "Based on what you told us, you'd likely be approved for this loan."
        else:
            p_second = SECOND_LOOK_SCORERS[second_look](row, loaded[second_look])
            approved = p_second < second_cutoff
            if approved:
                title = "You're pre-approved after a second look"
                message = ("Our standard check couldn't approve this loan, but a second review that looks "
                           "beyond credit history did.")
            else:
                title = "We can't approve this loan right now"
                message = ("Based on what you told us, neither our standard check nor a second review "
                           "could approve this loan.")
        rgb = TONES["good" if approved else "bad"]
        st.markdown(
            f'<div style="background:rgba({rgb},0.10);border:1px solid rgba({rgb},0.45);border-radius:8px;'
            f'padding:16px 20px;margin:12px 0;"><div style="font-size:1.6rem;font-weight:700;">{title}</div>'
            f'<div style="margin-top:4px;">{message}</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("For the team: how this was decided"):
            threshold = stage1_threshold()
            steps = [
                f"**Standard check** (logistic regression): {p_baseline:.1%} chance of default, approves below "
                f"{percent(threshold) if threshold else 'its threshold'} → "
                f"{'approved' if bool(stage1['first_pass_approve']) else 'sent to a second look'}.",
            ]
            if p_second is not None:
                steps.append(
                    f"**Second look** ({SECOND_LOOK_MODELS[second_look]['short']}, the second look with the highest "
                    f"Inclusive Profit Score): {p_second:.1%} chance of default, approves below "
                    f"{percent(second_cutoff)} → {'approved' if approved else 'declined'}."
                )
            notes(
                *steps,
                "Treated as thin-file: no credit-bureau history.",
                "Education levels are an assumption: the data only has 5 unlabelled codes, matched to "
                "levels by their default rate (lowest rate = highest level).",
            )
    notes(
        "This is a demo built on synthetic data. It is not a credit decision or an offer.",
        "Details we can't ask about here, such as housing or marital status, are set to typical values.",
    )

elif page == "Business impact":
    st.subheader("Profit and fairness: baseline vs. one model for every applicant")
    best = summaries[best_model]
    st.markdown(
        best_policy_card(
            label_text="Highest Inclusive Profit Score",
            title=f"{label(best_model)} for every applicant",
            rule=(
                f"Approve any applicant the {in_sentence(label(best_model))} gives less than a "
                f"<b>{percent(recommended_cutoff(best_model))}</b> chance of default, with "
                "thin-file risk adjusted for its downward trend over time."
            ),
            stats=[
                (signed_money(best["Inclusive Profit Score"] - baseline["Inclusive Profit Score"]).replace("$", "&#36;"),
                 "Inclusive Profit Score"),
                (signed_money(best["Expected profit"] - baseline["Expected profit"]).replace("$", "&#36;"),
                 "extra profit"),
                (
                    f"{baseline['Inclusion gap'] * 100:.1f} &rarr; {best['Inclusion gap'] * 100:.1f} pts",
                    "fairness gap",
                ),
                (
                    f"{baseline['Default rate (approved)']:.2%} &rarr; {best['Default rate (approved)']:.2%}",
                    "default rate",
                ),
                (f"{best['Approved'] - baseline['Approved']:+,}", "loans vs. baseline"),
            ],
        ),
        unsafe_allow_html=True,
    )

    def table_row(policy: str, cutoff: str, summary: dict) -> dict:
        return {
            "Policy": policy,
            "Cutoff": cutoff,
            "Inclusive Profit Score vs. baseline": summary["Inclusive Profit Score"] - baseline["Inclusive Profit Score"],
            "Extra profit vs. baseline": summary["Expected profit"] - baseline["Expected profit"],
            "Loans vs. baseline": summary["Approved"] - baseline["Approved"],
            "Fairness gap (pts)": summary["Inclusion gap"] * 100,
            "Default rate of approved loans": summary["Default rate (approved)"],
        }

    threshold = stage1_threshold()
    rows = [table_row("Baseline", percent(threshold) if threshold else "-", baseline)]
    rows += [
        table_row(f"{label(name)} for every applicant", percent(recommended_cutoff(name)), summaries[name])
        for name in main_models
    ]
    rows += [
        table_row(
            f"Earlier approach: baseline + {SECOND_LOOK_MODELS[name]['short']} second look",
            f"{percent(recommended_cutoff(name))} (thin-file only)",
            policy_summary(preds, pipeline_approved(preds, name, recommended_cutoff(name))),
        )
        for name in second_looks
    ]
    st.table(
        pd.DataFrame(rows).set_index("Policy").style.format(
            {
                "Inclusive Profit Score vs. baseline": "${:,.0f}",
                "Extra profit vs. baseline": "${:,.0f}",
                "Loans vs. baseline": "{:+,}",
                "Fairness gap (pts)": "{:.1f}",
                "Default rate of approved loans": "{:.2%}",
            }
        )
    )
    notes(
        "**Fairness gap:** how much less often thin-file applicants who repay get approved than "
        "established applicants who repay. 0 = equal.",
        f"**Inclusive Profit Score:** profit − {money_md(INCLUSION_PENALTY_PER_POINT)} for each point "
        "of fairness gap.",
        "**Baseline:** the logistic regression with one approval threshold for everyone.",
        "**How cutoffs were picked:** on earlier weeks (73-75), the highest score that keeps the "
        f"default rate under {percent(SELECTION_DEFAULT_RATE)} (leaving room under the "
        f"{percent(MAX_APPROVED_DEFAULT_RATE)} ceiling) and earns at least the baseline's profit.",
        "**Earlier approach:** only re-scores thin-file applicants the baseline turns down, so it "
        "cannot drop the baseline's risky approvals.",
        title="How to read this table",
    )
    show_missing_models()

    st.divider()
    if len(main_models) > 1:
        model = st.radio(
            "Try other cutoffs for",
            main_models,
            index=main_models.index(best_model),
            format_func=label,
            horizontal=True,
        )
    else:
        model = main_models[0]
    key = f"cutoff_{model}"
    st.session_state.setdefault(key, recommended_cutoff(model))
    cutoff = st.slider(
        f"Approve an applicant if the {in_sentence(label(model))}'s chance of default is below",
        0.0, 1.0, step=0.005, value=st.session_state[key], format="%.3f",
    )
    st.session_state[key] = cutoff
    penalty = st.slider(
        "Inclusive Profit Score penalty per point of fairness gap ($)",
        0, 200_000, value=INCLUSION_PENALTY_PER_POINT, step=10_000,
    )
    current = policy_summary(preds, model_approved(preds, model, cutoff))
    extra_profit = current["Expected profit"] - baseline["Expected profit"]
    extra_score = inclusive_profit_score(
        current["Expected profit"], current["Inclusion gap"], penalty
    ) - inclusive_profit_score(baseline["Expected profit"], baseline["Inclusion gap"], penalty)
    gap_change = current["Inclusion gap"] - baseline["Inclusion gap"]
    # two per row, so the dollar amounts always fit on one line
    columns = [*st.columns(2), *st.columns(2)]
    stat_card(
        columns[0], "Extra profit vs. baseline", signed_money(extra_profit),
        f"{current['Approved'] - baseline['Approved']:+,} loans vs. baseline", tone(extra_profit >= 0),
    )
    stat_card(
        columns[1], "Fairness gap", f"{current['Inclusion gap'] * 100:.1f} pts",
        f"{gap_change * 100:+.1f} pts vs. baseline", tone(gap_change <= 0),
    )
    stat_card(
        columns[2], "Default rate of approved loans", f"{current['Default rate (approved)']:.2%}",
        f"{(current['Default rate (approved)'] - MAX_APPROVED_DEFAULT_RATE) * 100:+.2f} pts vs. "
        f"the {percent(MAX_APPROVED_DEFAULT_RATE)} ceiling",
        tone(current["Default rate (approved)"] <= MAX_APPROVED_DEFAULT_RATE),
    )
    stat_card(
        columns[3], "Inclusive Profit Score vs. baseline", signed_money(extra_score),
        f"with a {money(penalty)} penalty per gap point", tone(extra_score >= 0),
    )

    # profit and fairness across cutoffs, so the trade-off is visible at a glance
    # 10-40%: below 10% almost nobody is approved; above 40% profit keeps falling
    cutoffs = np.round(np.arange(0.10, 0.4001, 0.005), 3)
    sweep = [policy_summary(preds, model_approved(preds, model, value)) for value in cutoffs]
    figure, (profit_axis, gap_axis) = plt.subplots(1, 2, figsize=(10, 3.2))
    for axis, values, title in (
        (profit_axis, [(row["Expected profit"] - baseline["Expected profit"]) / 1e6 for row in sweep],
         "Extra profit vs. baseline ($M)"),
        (gap_axis, [row["Inclusion gap"] * 100 for row in sweep], "Fairness gap (pts, lower is fairer)"),
    ):
        axis.plot(cutoffs * 100, values)
        axis.axvline(cutoff * 100, color="gray", linestyle=":", label="Your cutoff")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(f"{label(model)} cutoff (%)")
    profit_axis.axhline(0, color="lightgray", linewidth=1)
    gap_axis.axhline(baseline["Inclusion gap"] * 100, color="lightgray", linewidth=1)
    profit_axis.legend(fontsize=8)
    st.pyplot(figure)
    plt.close(figure)
    notes(
        f"**Profit** assumes {money_md(REPAID_VALUE)} per repaid loan and {money_md(DEFAULT_COST)} per default.",
        "These are team assumptions: lending pays off when the chance of default is below 20%.",
    )

    with st.expander("How sensitive is this to the cost assumptions?"):
        # loss on a default / gain on a repaid loan; today's assumptions are 8,000 / 2,000 = 4
        ratios = np.round(np.arange(2.0, 8.01, 0.25), 2)
        repaid = preds["target"] == 0

        def profit_at(approved: pd.Series, ratio: float) -> float:
            return float(
                (approved & repaid).sum() * REPAID_VALUE
                - (approved & ~repaid).sum() * REPAID_VALUE * ratio
            )

        figure, axis = plt.subplots(figsize=(7, 3.2))
        lowest: dict[str, float] = {}
        for name in main_models:
            extra = []
            for ratio in ratios:
                # lending pays off below this chance of default
                approved = model_approved(preds, name, 1 / (1 + ratio))
                extra.append((profit_at(approved, ratio) - profit_at(preds["first_pass_approve"], ratio)) / 1e6)
            lowest[name] = min(extra)
            axis.plot(ratios, extra, label=f"{label(name)} for every applicant")
        axis.axhline(0, color="lightgray", linewidth=1)
        axis.axvline(abs(DEFAULT_COST) / REPAID_VALUE, color="gray", linestyle=":", label="Current assumption")
        axis.set_xlabel("Loss on a default ÷ gain on a repaid loan")
        axis.set_ylabel("Extra profit vs. baseline ($M)")
        axis.legend(fontsize=8)
        st.pyplot(figure)
        plt.close(figure)
        notes(
            "Each point re-runs the policy with that cost ratio.",
            "The model approves applicants below the matching break-even chance of default: "
            "ratio 2 → 33%, 4 → 20%, 8 → 11%.",
            "The baseline keeps its own decisions.",
            f"The gain on a repaid loan stays at {money_md(REPAID_VALUE)}.",
        )
        if all(value >= 0 for value in lowest.values()):
            st.markdown("**Both models add profit across this whole range.**")
        else:
            losing = ", ".join(label(name) for name, value in lowest.items() if value < 0)
            st.markdown(f"**At some cost ratios the model loses money:** {losing}.")

elif page == "Score an applicant":
    st.subheader("Score an applicant")
    # 100 of each kind, so approvals, declines, repayers and defaulters are all easy to find
    candidates = preds.groupby(["is_thin_file", "first_pass_approve", "target"]).head(100)
    loaded_models, model_load_errors = load_models((BASELINE, *main_models))
    feature_rows = load_applicants(tuple(candidates["case_id"]))
    for model_name, message in model_load_errors.items():
        st.info(f"{label(model_name)} live scoring is unavailable ({message}) Using its saved holdout probability.")
    if feature_rows.empty:
        st.info(f"`{FEATURES_PATH}` is unavailable, so saved holdout probabilities are being used.")

    applicant_type = st.radio("Applicant type", ["Thin-file", "Established"], horizontal=True)
    pool = candidates[candidates["is_thin_file"] == int(applicant_type == "Thin-file")]
    outcome_filter = st.radio("What actually happened", ["Any", "Repaid", "Defaulted"], horizontal=True)
    if outcome_filter != "Any":
        pool = pool[pool["target"] == int(outcome_filter == "Defaulted")]
    if st.checkbox("Only applicants the baseline turned down", value=True):
        pool = pool[~pool["first_pass_approve"]]
    if pool.empty:
        st.info("No applicants match these filters. Try another combination.")
        st.stop()
    outcome_by_case = pool.set_index("case_id")["target"].map({0: "repaid", 1: "defaulted"})
    case_id = st.selectbox(
        "Applicant (case_id)", pool["case_id"],
        format_func=lambda case: f"{case}  ·  {outcome_by_case[case]}",
    )
    applicant = preds.loc[preds["case_id"] == case_id].iloc[0]
    defaulted = bool(applicant["target"])
    outcome_rgb = TONES["bad" if defaulted else "good"]
    st.markdown(
        f'What actually happened: <span style="background:rgba({outcome_rgb},0.15);'
        f'border:1px solid rgba({outcome_rgb},0.5);border-radius:6px;padding:2px 10px;font-weight:700;">'
        f'{"Defaulted" if defaulted else "Repaid"}</span>',
        unsafe_allow_html=True,
    )

    def verdict(approves: bool) -> str:
        """Was the decision right, given what happened? Approving a repayer or declining a defaulter."""
        if approves != defaulted:
            return "<br><b>✓ Right call</b>"
        return f"<br><b>✗ Wrong call</b>: {'approved a defaulter' if approves else 'declined a repayer'}"

    raw_row = feature_rows.loc[[case_id]].reset_index() if case_id in feature_rows.index else None

    def probability(model_name: str, scorer) -> float:
        """Live score from the packaged model, else the saved holdout probability."""
        if raw_row is not None and model_name in loaded_models:
            try:
                return scorer(raw_row, loaded_models[model_name])
            except Exception as error:
                st.info(f"{label(model_name)} live scoring failed: {error} Using its saved holdout probability.")
        return float(applicant[f"p_{model_name}"])

    baseline_threshold = stage1_threshold()
    baseline_approves = bool(applicant["first_pass_approve"])
    columns = st.columns(1 + len(main_models))
    threshold_text = f"<br>approves below {percent(baseline_threshold)}" if baseline_threshold else ""
    stat_card(
        columns[0], f"<b>{POLICY_BASELINE}</b>{threshold_text}",
        f"{'Approve' if baseline_approves else 'Decline'}",
        f"{probability(BASELINE, score_baseline):.1%} chance of default{verdict(baseline_approves)}",
        tone(baseline_approves),
    )
    for column, name in zip(columns[1:], main_models):
        cutoff = current_cutoff(name)
        p = probability(name, score_main_model)
        stat_card(
            column, f"<b>{label(name)}</b><br>approves below {percent(cutoff)}",
            "Approve" if p < cutoff else "Decline", f"{p:.1%} chance of default{verdict(p < cutoff)}",
            tone(p < cutoff),
        )
    notes(
        "**Right call:** approving someone who repaid, or declining someone who defaulted.",
        "Box colour shows the decision: green approve, red decline.",
        "One applicant's outcome is partly luck: someone with a 25% chance of default still "
        "repays 3 times in 4. Judge the models on the Model performance page, across many applicants.",
        "The models never see whether an applicant is thin-file.",
        "Thin-file default risk falls over time, so a thin-file applicant's score is adjusted "
        "to their own week.",
        "Cutoffs follow the sliders on the Business impact page.",
    )
    show_missing_models()

elif page == "Model performance":
    st.subheader("Model performance on the holdout")
    # an earlier-approach pipeline's score: the second look's chance of default for the
    # applicants it re-scores, the baseline's for everyone else
    performance = preds.copy()
    pipeline_labels = {name: f"Baseline + {SECOND_LOOK_MODELS[name]['short']} second look" for name in second_looks}
    for name in second_looks:
        performance[f"pipe_{name}"] = performance[f"p_{name}"].where(
            performance["referred"], performance[f"p_{BASELINE}"]
        )
    groups = {
        "All": performance.index == performance.index,
        "Thin-file": performance["is_thin_file"] == 1,
        "Established": performance["is_thin_file"] == 0,
        "Referred to a second look": performance["referred"],
    }
    segment = st.radio("Applicants", list(groups), horizontal=True)
    group = performance.loc[groups[segment]]
    # display name -> probability column
    model_columns = {
        label(BASELINE): f"p_{BASELINE}",
        **{f"{label(name)} for every applicant": f"p_{name}" for name in main_models},
        **{pipeline_labels[name]: f"pipe_{name}" for name in second_looks},
    }
    scores = pd.DataFrame(
        [
            {
                "Model": name,
                "ROC-AUC": roc_auc_score(group["target"], group[column]),
                "LogLoss": log_loss(group["target"], group[column], labels=[0, 1]),
                "Brier": brier_score_loss(group["target"], group[column]),
                "Mean predicted default": group[column].mean(),
                "Actual default rate": group["target"].mean(),
            }
            for name, column in model_columns.items()
        ]
    ).set_index("Model")
    st.table(scores.style.format("{:.4f}"))
    auc_by_model: dict = scores["ROC-AUC"].to_dict()
    others = [name for name in model_columns if name != label(BASELINE)]
    # two per row so long model names fit
    cards = [column for _ in range(0, len(others), 2) for column in st.columns(2)]
    for column, name in zip(cards, others):
        change = auc_by_model[name] - auc_by_model[label(BASELINE)]
        stat_card(
            column, f"{name}: ROC-AUC", f"{auc_by_model[name]:.4f}",
            f"{change:+.4f} vs. baseline", tone(change > 0) if abs(change) >= 5e-5 else "neutral",
        )
    notes(
        f"Scored on **{len(group):,}** applicants.",
        "**For every applicant:** one model scores everyone (the recommended policies).",
        "**Baseline + second look (earlier approach):** the second-look model's chance of default for "
        "thin-file applicants the baseline turns down, the baseline's for everyone else. On established "
        "applicants it is identical to the baseline.",
        "**Referred to a second look:** only the thin-file applicants the baseline turns down, the "
        "only ones the second-look models score themselves.",
        "**ROC-AUC:** how well a model ranks defaulters above repayers. Higher is better.",
        "**LogLoss and Brier:** how accurate the predicted chances are. Lower is better.",
        "**Mean predicted vs. actual default rate:** the closer, the better calibrated.",
    )
    show_missing_models()

    left, right = st.columns(2)
    with left:
        st.subheader("ROC curve")
        figure, axis = plt.subplots(figsize=(5, 4))
        for name, column in model_columns.items():
            false_positive_rate, true_positive_rate, _ = roc_curve(group["target"], group[column])
            axis.plot(false_positive_rate, true_positive_rate, label=name,
                      linestyle="--" if column.startswith("pipe_") else "-")
        axis.plot([0, 1], [0, 1], ":", color="lightgray")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.legend(fontsize=7)
        st.pyplot(figure)
        plt.close(figure)
    with right:
        st.subheader("Reliability curve")
        figure, axis = plt.subplots(figsize=(5, 4))
        for name, column in model_columns.items():
            actual, predicted = calibration_curve(group["target"], group[column], n_bins=10, strategy="quantile")
            axis.plot(predicted, actual, marker="o", markersize=3, label=name,
                      linestyle="--" if column.startswith("pipe_") else "-")
        axis.plot([0, 0.7], [0, 0.7], ":", color="lightgray")
        axis.set_xlabel("Predicted chance of default")
        axis.set_ylabel("Actual default rate")
        axis.legend(fontsize=7)
        st.pyplot(figure)
        plt.close(figure)
    notes(
        "**Solid lines:** one model for every applicant. **Dashed lines:** the earlier "
        "second-look pipelines.",
        "**ROC curve:** the higher and further left, the better the model separates defaulters "
        "from repayers.",
        "**Reliability curve:** points on the dotted gray line mean the predicted chances match "
        "what happened.",
    )

    # which decisions change, and how much money each change makes
    st.subheader("Where does the extra profit come from?")
    policies = {f"{label(name)} for every applicant": model_approved(preds, name, current_cutoff(name))
                for name in main_models}
    policies.update({pipeline_labels[name]: pipeline_approved(preds, name, recommended_cutoff(name))
                     for name in second_looks})
    established = preds["is_thin_file"] == 0
    baseline_approves = preds["first_pass_approve"]
    LEVERS = ("Stopped risky loans", "New thin-file loans", "Other changes")

    def lever_breakdown(approved: pd.Series) -> list[dict]:
        """The decisions that differ from the baseline, grouped into the two levers that
        matter (and the rest), with each group's effect on profit."""
        changed = approved != baseline_approves
        masks = {
            # established applicants the baseline approved and the model declines
            LEVERS[0]: ~approved & baseline_approves & established,
            # thin-file applicants the baseline declined and the model approves
            LEVERS[1]: approved & ~baseline_approves & ~established,
        }
        masks[LEVERS[2]] = changed & ~masks[LEVERS[0]] & ~masks[LEVERS[1]]
        rows = []
        for lever, mask in masks.items():
            target = preds.loc[mask, "target"]
            # a new approval adds that loan's profit; a new decline takes it away
            signed = np.where(approved[mask], 1, -1)
            loan_profit = np.where(target == 0, REPAID_VALUE, DEFAULT_COST)
            rows.append({
                "Change": lever,
                "Loans changed": int(mask.sum()),
                "Their default rate": target.mean() if len(target) else np.nan,
                "Profit effect": float((signed * loan_profit).sum()) if len(target) else np.nan,
            })
        return rows

    breakdowns = {name: lever_breakdown(approved) for name, approved in policies.items()}
    best_policy = f"{label(best_model)} for every applicant"
    risky, thin_new, _ = breakdowns[best_policy]
    st.markdown(
        f"For the {in_sentence(label(best_model))}, most of the extra profit comes from **declining "
        f"{risky['Loans changed']:,} established applicants the baseline approved**: "
        f"{risky['Their default rate']:.0%} of them defaulted, above the 20% break-even, so not lending "
        f"to them saves {money_md(risky['Profit effect'])}. Approving {thin_new['Loans changed']:,} thin-file "
        f"applicants the baseline turned down adds {money_md(thin_new['Profit effect'])}."
    )
    summary = pd.DataFrame(
        [
            {
                "Policy": name,
                **{row["Change"]: 0.0 if np.isnan(row["Profit effect"]) else row["Profit effect"] for row in rows},
                "Total extra profit": float(np.nansum([row["Profit effect"] for row in rows])),
            }
            for name, rows in breakdowns.items()
        ]
    ).set_index("Policy")
    st.table(summary.style.format("${:,.0f}"))

    bridge_policy = st.radio(
        "Profit bridge for", list(policies), index=list(policies).index(best_policy), horizontal=True
    )
    rows = breakdowns[bridge_policy]
    values = [0.0 if np.isnan(row["Profit effect"]) else row["Profit effect"] / 1e6 for row in rows]
    figure, axis = plt.subplots(figsize=(8, 3))
    running = 0.0
    for position, (name, value) in enumerate(zip(LEVERS, values)):
        axis.bar(position, value, bottom=running if value >= 0 else running + value,
                 color="#2ca02c" if value >= 0 else "#d62728")
        axis.text(position, running + max(value, 0) + 0.08, f"{value:+.2f}", ha="center", fontsize=9)
        running += value
    axis.bar(len(LEVERS), running, color="gray")
    axis.text(len(LEVERS), max(running, 0) + 0.08, f"{running:+.2f}", ha="center", fontsize=9, fontweight="bold")
    axis.set_xticks(range(len(LEVERS) + 1), [*LEVERS, "Total extra profit"], fontsize=9)
    axis.set_ylabel("Extra profit vs. baseline ($M)")
    axis.axhline(0, color="lightgray", linewidth=1)
    axis.set_ylim(min(0, min(values)) - 0.3, max(running, sum(v for v in values if v > 0)) + 0.6)
    st.pyplot(figure)
    plt.close(figure)

    with st.expander("Details: loans changed and their default rates"):
        st.table(
            pd.DataFrame(rows).set_index("Change").style.format(
                {"Loans changed": "{:,}", "Their default rate": "{:.1%}", "Profit effect": "${:,.0f}"},
                na_rep="–",
            )
        )
    notes(
        f"Each loan earns {money_md(REPAID_VALUE)} if repaid and loses {money_md(abs(DEFAULT_COST))} "
        "if it defaults, so lending pays off when fewer than 20% default.",
        "**Stopped risky loans:** established applicants the baseline approved but the model declines. "
        f"Each one that would have defaulted saves {money_md(abs(DEFAULT_COST))}.",
        "**New thin-file loans:** thin-file applicants the baseline declined but the model approves. "
        f"Each one who repays earns {money_md(REPAID_VALUE)}.",
        "**Other changes:** everything else that differs from the baseline. Small.",
        "The earlier second-look pipelines can only add thin-file loans, so they never stop the "
        "baseline's risky loans.",
    )
