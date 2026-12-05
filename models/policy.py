"""Business rules for judging lending policies, shared by the training scripts and the app.

These follow the challenge overview's decision-quality metrics:

- Expected portfolio profit under a defined cost model: every approved loan earns
  +$2,000 if repaid and loses $8,000 if it defaults. These are team assumptions, not
  figures from the data; they put the break-even chance of default at
  2,000 / (2,000 + 8,000) = 20%. REPAID_VALUE and DEFAULT_COST below are the values
  the app, the all-applicant models and the final evaluation use.
- A maximum default-rate ceiling on all approved loans: 10.5%, chosen by the team.
  Second-look cutoffs are picked against 10.3% so later weeks stay under 10.5%, and must
  not earn less than the baseline on the weeks they are picked on.
- The thin-file inclusion gap: approval rate among applicants who repay,
  established minus thin-file.
- The Inclusive Profit Score, the headline metric:
  expected profit - penalty x inclusion gap, with the penalty chosen by the team
  as $50,000 per percentage point of gap.
"""

from __future__ import annotations

REPAID_VALUE = 2_000     # earned on a loan that is paid back
DEFAULT_COST = -8_000    # lost on a loan that defaults
MAX_APPROVED_DEFAULT_RATE = 0.105
# cutoffs are picked on weeks 73-75 against a tighter 10.3%: the baseline's own default rate
# moves between weeks (9.85% on 73-75, 10.00% on 76-91), so this leaves room to stay under 10.5%
SELECTION_DEFAULT_RATE = 0.103
INCLUSION_PENALTY_PER_POINT = 50_000


def inclusive_profit_score(
    profit, inclusion_gap, penalty_per_point: float = INCLUSION_PENALTY_PER_POINT
):
    """Expected profit minus the penalty for each percentage point of inclusion gap.

    inclusion_gap is a fraction (0.30 = 30 points). Works on numbers and pandas columns.
    """
    return profit - penalty_per_point * inclusion_gap * 100


def pick_policy_cutoff(sweep, baseline_profit: float, max_default_rate: float = SELECTION_DEFAULT_RATE):
    """The cutoff with the highest Inclusive Profit Score that keeps the default rate under
    max_default_rate and earns at least the baseline's profit. None when no cutoff qualifies.

    sweep needs second_cutoff, default_rate_of_approved, expected_profit and
    inclusive_profit_score columns, one row per cutoff.
    """
    allowed = sweep[
        (sweep["second_cutoff"] > 0)
        & (sweep["default_rate_of_approved"] <= max_default_rate)
        & (sweep["expected_profit"] >= baseline_profit)
    ]
    if allowed.empty:
        return None
    best = allowed.sort_values(
        ["inclusive_profit_score", "expected_profit", "second_cutoff"], ascending=[False, False, True]
    ).iloc[0]
    return float(best["second_cutoff"])
