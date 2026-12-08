from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def make_tx(**overrides):
    """A low-risk payment; each test changes one field to isolate one rule."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_high_velocity_raises_risk():
    calm = score_transaction(make_tx(velocity_24h=1))
    moderate = score_transaction(make_tx(velocity_24h=3))
    burst = score_transaction(make_tx(velocity_24h=6))
    assert moderate > calm
    assert burst > moderate


def test_risky_device_raises_risk():
    safe = score_transaction(make_tx(device_risk_score=10))
    suspicious = score_transaction(make_tx(device_risk_score=40))
    very_risky = score_transaction(make_tx(device_risk_score=70))
    assert suspicious > safe
    assert very_risky > suspicious


def test_international_payment_raises_risk():
    domestic = score_transaction(make_tx(is_international=0))
    international = score_transaction(make_tx(is_international=1))
    assert international > domestic


def test_prior_chargebacks_raise_risk():
    clean = score_transaction(make_tx(prior_chargebacks=0))
    one = score_transaction(make_tx(prior_chargebacks=1))
    repeat = score_transaction(make_tx(prior_chargebacks=2))
    assert one > clean
    assert repeat > one
