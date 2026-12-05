"""Turn a consumer's answers into one model-ready applicant row.

The consumer page asks a handful of plain questions. The models need every column of
data/features/*_features.csv, so this module:

1. starts from a typical thin-file applicant (thin_file_template): medians for amounts,
   the most common code for hashed categories, "no records" for every credit-bureau field;
2. writes the answers into the matching raw (cleaned-data) columns, keeping the hashed
   count columns consistent with the counts they break down;
3. runs notebooks/features.add_features, the same code that built the training features,
   so every derived column (ratios, n_unknown, age, ...) is computed exactly as in training.

Amounts have no currency in the data; the form treats income and payments as monthly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from notebooks.features import DAYS_PER_MONTH, DAYS_PER_YEAR, MISSING_VALUE, add_features

SEGMENT = "is_thin_file"
# "today" for the model: the latest labelled week, used by the thin-file drift adjustment
CONSUMER_WEEK = 91
# columns add_features creates; everything else is a raw (cleaned-data) column
DERIVED_COLUMNS = [
    "n_unknown", "is_thin_file", "has_prior_application", "has_tax_record", "external_coverage",
    "total_external_records", "age_in_years", "annuity_to_income", "credit_to_income",
    "credit_to_annuity", "income_vs_tax", "requested_vs_past_credit", "requested_vs_prior_application",
    "employment_share_of_life", "personal_income_share", "overdue_to_credit", "payments_per_contract",
    "average_overdue_ratio", "dpd_bucket", "months_since_last_application",
]
NOT_FEATURES = ["case_id", "target", "WEEK_NUM", "MONTH", "date_decision"]
# hashed categories stored as counts; each group adds up to its row count
COUNT_GROUPS = {
    "status_219L_": "applprev_rowcount",     # previous applications, by status
    "name_4527232M_": "tax_rowcount",        # tax-registry records, by employer
    "housingtype_772M_": "person_rowcount",  # people on the application, by housing type
}
PERSON_INCOME = "mainoccupationinc_384A"
EDUCATION = "education_927M"
# The data hashes education into 5 unlabelled codes. ASSUMPTION: the lower a code's default
# rate among thin-file applicants, the higher the education level. thin_file_template sorts
# the codes by default rate and pairs them with these labels, lowest risk first.
EDUCATION_LABELS = [
    "Graduate degree",
    "Bachelor's degree",
    "Some college",
    "High school",
    "Less than high school",
]


@dataclass
class FormAnswers:
    age: float
    monthly_income: float
    years_at_job: float
    has_co_applicant: bool
    co_applicant_income: float
    loan_amount: float
    repayment_months: int
    prior_applications: int
    prior_amount: float
    months_since_last_approval: float | None   # None: never approved
    has_tax_record: bool
    tax_record_income: float
    education_code: str | None = None   # None: the most common code

    @property
    def monthly_payment(self) -> float:
        return self.loan_amount / self.repayment_months


def thin_file_template(features: pd.DataFrame) -> pd.Series:
    """A typical thin-file applicant in raw (cleaned-data) columns, before any derived feature."""
    thin = features[features[SEGMENT] == 1]
    template = {}
    for column in features.columns:
        if column in DERIVED_COLUMNS or column in NOT_FEATURES:
            continue
        values = thin[column]
        if values.dtype == bool or not pd.api.types.is_numeric_dtype(values):
            template[column] = values.mode().iloc[0]
            continue
        known = values[values != MISSING_VALUE]
        # amounts and durations: the median known value; all-unknown columns stay unknown
        template[column] = float(known.median()) if len(known) else float(MISSING_VALUE)
    template = pd.Series(template, dtype=object)
    # counts of hashed codes: put each count on the most common code, set later from the answers
    for prefix in COUNT_GROUPS:
        columns = [column for column in template.index if column.startswith(prefix)]
        template[columns] = 0.0
        template[f"_{prefix}code"] = thin[columns].sum().idxmax()
    # education codes from lowest to highest default rate (see EDUCATION_LABELS)
    rates = thin.groupby(EDUCATION)["target"].mean().sort_values()
    template["_education_codes"] = list(rates.index)
    week = features.loc[features["WEEK_NUM"] == CONSUMER_WEEK]
    template["date_decision"] = week["date_decision"].max()
    template["MONTH"] = week["MONTH"].iloc[0]
    return template


def _set_counts(row: dict, prefix: str, total: int, template: pd.Series) -> None:
    for column in template.index:
        if column.startswith(prefix):
            row[column] = 0.0
    row[template[f"_{prefix}code"]] = float(total)
    row[COUNT_GROUPS[prefix]] = float(total)


def answers_to_cleaned(answers: FormAnswers, template: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """The cleaned-data row for these answers, plus the last-approval date add_features needs."""
    row = {key: value for key, value in template.items() if not str(key).startswith("_")}
    decision = pd.Timestamp(row["date_decision"])
    row.update({"case_id": 0, "WEEK_NUM": CONSUMER_WEEK, "date_decision": decision.strftime("%Y-%m-%d")})
    row["birth_259D"] = (decision - pd.Timedelta(days=round(answers.age * DAYS_PER_YEAR))).strftime("%Y-%m-%d")

    if answers.education_code is not None:
        row[EDUCATION] = answers.education_code

    # income: the applicant's own, then per person on the application
    incomes = [answers.monthly_income] + ([answers.co_applicant_income] if answers.has_co_applicant else [])
    row[PERSON_INCOME] = answers.monthly_income
    row[f"{PERSON_INCOME}_mean"] = float(np.mean(incomes))
    row[f"{PERSON_INCOME}_max"] = float(np.max(incomes))
    row[f"{PERSON_INCOME}_median"] = float(np.median(incomes))
    row["income_total"] = float(np.sum(incomes))
    row["has_second_person"] = answers.has_co_applicant
    _set_counts(row, "housingtype_772M_", len(incomes), template)
    row["days_employed_700P"] = answers.years_at_job * DAYS_PER_YEAR

    # the loan asked for
    row["credamount_770A"] = answers.loan_amount
    row["annuity_780A"] = answers.monthly_payment

    # history with us
    _set_counts(row, "status_219L_", answers.prior_applications, template)
    prior = answers.prior_amount if answers.prior_applications > 0 else MISSING_VALUE
    for stat in ("mean", "max", "median"):
        row[f"credamount_590A_{stat}"] = float(prior)
    # NaT = never approved (an empty series cannot be mapped onto case_id in pandas 3)
    last_approval = pd.Series([pd.NaT], index=[0], dtype="datetime64[ns]")
    if answers.prior_applications > 0 and answers.months_since_last_approval is not None:
        days = round(answers.months_since_last_approval * DAYS_PER_MONTH)
        last_approval = pd.Series([decision - pd.Timedelta(days=days)], index=[0], dtype="datetime64[ns]")

    # tax registry
    _set_counts(row, "name_4527232M_", int(answers.has_tax_record), template)
    tax_income = answers.tax_record_income if answers.has_tax_record else MISSING_VALUE
    for stat in ("mean", "max", "median"):
        row[f"amount_4527230A_{stat}"] = float(tax_income)
    return pd.DataFrame([row]), last_approval


def education_options(template: pd.Series) -> dict[str, str]:
    """Consumer-facing label -> education code. Falls back to neutral labels if the data
    does not have exactly as many codes as EDUCATION_LABELS."""
    codes = template["_education_codes"]
    if len(codes) != len(EDUCATION_LABELS):
        return {f"Category {chr(65 + i)}": code for i, code in enumerate(codes)}
    return dict(zip(EDUCATION_LABELS, codes))


def build_row(answers: FormAnswers, template: pd.Series, columns: list[str]) -> pd.DataFrame:
    """One applicant row with the same columns, in the same order, as the features file."""
    cleaned, last_approval = answers_to_cleaned(answers, template)
    featured = add_features(cleaned, last_approval)
    featured["MONTH"] = template["MONTH"]
    # no outcome for a new applicant: leave target out, like the unlabelled test file
    featured = featured.reindex(columns=[column for column in columns if column != "target"])
    # the features file stores these as booleans / whole numbers
    featured["has_second_person"] = featured["has_second_person"].astype(bool)
    return featured
