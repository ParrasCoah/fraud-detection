import pytest

from risk_rules import label_risk, score_transaction


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),
        (59, "medium"),
        (60, "high"),
        (100, "high"),
    ],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def test_baseline_payment_scores_zero(make_tx):
    """Every other test relies on this: the baseline payment adds no points."""
    assert score_transaction(make_tx()) == 0


# ---------------------------------------------------------------------------
# Exact points for each rule, including both sides of every threshold.
# These pin the current weights; change them on purpose, not by accident.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, value, points",
    [
        # Device risk score: 40+ is suspicious, 70+ is very risky
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        # International payment
        ("is_international", 0, 0),
        ("is_international", 1, 15),
        # Payment amount in dollars
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        # Payments in the last 24 hours
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        # Failed logins in the last 24 hours
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        # Prior chargebacks on the account
        ("prior_chargebacks", 0, 0),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
        ("prior_chargebacks", 3, 20),
    ],
)
def test_rule_points(make_tx, field, value, points):
    assert score_transaction(make_tx(**{field: value})) == points


# ---------------------------------------------------------------------------
# Direction: a riskier input must never lower the score.
# This guards against the original bug (rules scored backwards) even if the
# weights are later tuned.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, values_from_safest_to_riskiest",
    [
        ("device_risk_score", [0, 40, 70, 100]),
        ("is_international", [0, 1]),
        ("amount_usd", [1, 500, 1000, 5000]),
        ("velocity_24h", [0, 3, 6, 20]),
        ("failed_logins_24h", [0, 2, 5, 20]),
        ("prior_chargebacks", [0, 1, 2, 5]),
    ],
)
def test_riskier_input_never_lowers_score(make_tx, field, values_from_safest_to_riskiest):
    scores = [
        score_transaction(make_tx(**{field: v})) for v in values_from_safest_to_riskiest
    ]
    assert scores == sorted(scores)
    assert scores[-1] > scores[0]


# ---------------------------------------------------------------------------
# Combining signals
# ---------------------------------------------------------------------------

def test_signals_add_together(make_tx):
    tx = make_tx(device_risk_score=70, is_international=1, amount_usd=1000)
    assert score_transaction(tx) == 25 + 15 + 25


def test_score_is_capped_at_100(make_tx):
    worst = make_tx(
        device_risk_score=100,
        is_international=1,
        amount_usd=5000,
        velocity_24h=20,
        failed_logins_24h=20,
        prior_chargebacks=5,
    )
    # The rules add up to 125 before the cap
    assert score_transaction(worst) == 100


def test_obvious_fraud_pattern_is_labeled_high(make_tx):
    """Payment 50011 in the sample data: $1,400 crypto, risky device, abroad,
    8 payments in a day, 7 failed logins. Must never be missed."""
    tx = make_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_ordinary_small_purchase_is_labeled_low(make_tx):
    tx = make_tx(amount_usd=45.2, device_risk_score=8)
    assert label_risk(score_transaction(tx)) == "low"
