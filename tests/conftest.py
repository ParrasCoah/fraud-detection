import pytest

from analyze_fraud import load_inputs, score_transactions


@pytest.fixture
def make_tx():
    """Build a payment that scores exactly 0, then change one field per test.

    Because the baseline scores 0, the score of the modified payment equals
    the points contributed by the field that was changed.
    """

    def _make(**overrides):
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

    return _make


@pytest.fixture(scope="session")
def inputs():
    """The real accounts, transactions and chargebacks from data/."""
    return load_inputs()


@pytest.fixture(scope="session")
def scored(inputs):
    accounts, transactions, _ = inputs
    return score_transactions(transactions, accounts)
