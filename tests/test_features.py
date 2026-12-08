import pandas as pd
import pytest

from features import build_model_frame


def tiny_accounts():
    return pd.DataFrame(
        {
            "account_id": [1, 2],
            "country": ["US", "NG"],
            "kyc_level": ["full", "basic"],
            "prior_chargebacks": [0, 3],
        }
    )


def tiny_transactions(**overrides):
    df = pd.DataFrame(
        {
            "transaction_id": [10, 11],
            "account_id": [1, 2],
            "amount_usd": [50.0, 1500.0],
            "failed_logins_24h": [0, 6],
        }
    )
    for column, values in overrides.items():
        df[column] = values
    return df


def test_one_row_per_transaction_and_account_fields_attached():
    frame = build_model_frame(tiny_transactions(), tiny_accounts())

    assert len(frame) == 2
    assert frame["transaction_id"].tolist() == [10, 11]
    # Each payment picks up the details of its own account
    assert frame.loc[frame.transaction_id == 10, "country"].item() == "US"
    assert frame.loc[frame.transaction_id == 11, "prior_chargebacks"].item() == 3
    assert frame.loc[frame.transaction_id == 11, "kyc_level"].item() == "basic"


def test_transaction_with_unknown_account_is_kept_not_dropped():
    transactions = tiny_transactions(account_id=[1, 999])
    frame = build_model_frame(transactions, tiny_accounts())

    assert len(frame) == 2
    unknown = frame.loc[frame.transaction_id == 11].iloc[0]
    assert pd.isna(unknown["prior_chargebacks"])


@pytest.mark.parametrize(
    "amount, expected",
    [(999.99, 0), (1000.0, 1), (1000.01, 1), (0.0, 0)],
)
def test_is_large_amount_threshold(amount, expected):
    transactions = tiny_transactions(amount_usd=[amount, amount])
    frame = build_model_frame(transactions, tiny_accounts())
    assert (frame["is_large_amount"] == expected).all()


@pytest.mark.parametrize(
    "failed_logins, expected",
    [(0, "none"), (1, "low"), (2, "low"), (3, "high"), (100, "high")],
)
def test_login_pressure_bands(failed_logins, expected):
    transactions = tiny_transactions(failed_logins_24h=[failed_logins, failed_logins])
    frame = build_model_frame(transactions, tiny_accounts())
    assert (frame["login_pressure"].astype(str) == expected).all()


def test_input_frames_are_not_modified():
    transactions = tiny_transactions()
    accounts = tiny_accounts()
    transactions_before = transactions.copy()
    accounts_before = accounts.copy()

    build_model_frame(transactions, accounts)

    pd.testing.assert_frame_equal(transactions, transactions_before)
    pd.testing.assert_frame_equal(accounts, accounts_before)


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN BUG: a duplicated account row duplicates its transactions, "
    "which inflates payment counts and dollar totals.",
)
def test_duplicate_account_rows_do_not_duplicate_transactions():
    accounts = pd.concat([tiny_accounts(), tiny_accounts().iloc[[0]]])
    frame = build_model_frame(tiny_transactions(), accounts)
    assert len(frame) == 2
