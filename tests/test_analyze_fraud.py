import pandas as pd
import pytest

import analyze_fraud
from analyze_fraud import score_transactions, summarize_results
from risk_rules import label_risk


# ---------------------------------------------------------------------------
# summarize_results: checked against a tiny table worked out by hand
# ---------------------------------------------------------------------------
#
#   id  label   amount   chargeback?
#   1   high    100      yes
#   2   high    300      no
#   3   low      50      yes
#   4   low     150      no
#   5   medium  200      no
#
#   high   : 2 payments, $400 total, $200 average, 1 chargeback, rate 50%
#   low    : 2 payments, $200 total, $100 average, 1 chargeback, rate 50%
#   medium : 1 payment,  $200 total, $200 average, 0 chargebacks, rate 0%

def hand_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "risk_label": ["high", "high", "low", "low", "medium"],
            "amount_usd": [100.0, 300.0, 50.0, 150.0, 200.0],
        }
    )


def hand_chargebacks(transaction_ids=(1, 3)):
    return pd.DataFrame(
        {
            "transaction_id": list(transaction_ids),
            "chargeback_date": "2026-03-15",
            "chargeback_reason": "fraud_claim",
            "loss_amount_usd": 10.0,
        }
    )


def test_summary_matches_hand_calculation():
    summary = summarize_results(hand_scored(), hand_chargebacks()).set_index("risk_label")

    assert summary.loc["high", "transactions"] == 2
    assert summary.loc["high", "total_amount_usd"] == pytest.approx(400)
    assert summary.loc["high", "avg_amount_usd"] == pytest.approx(200)
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "chargeback_rate"] == pytest.approx(0.5)

    assert summary.loc["low", "transactions"] == 2
    assert summary.loc["low", "total_amount_usd"] == pytest.approx(200)
    assert summary.loc["low", "avg_amount_usd"] == pytest.approx(100)
    assert summary.loc["low", "chargebacks"] == 1
    assert summary.loc["low", "chargeback_rate"] == pytest.approx(0.5)

    assert summary.loc["medium", "transactions"] == 1
    assert summary.loc["medium", "total_amount_usd"] == pytest.approx(200)
    assert summary.loc["medium", "avg_amount_usd"] == pytest.approx(200)
    assert summary.loc["medium", "chargebacks"] == 0
    assert summary.loc["medium", "chargeback_rate"] == pytest.approx(0.0)


def test_summary_has_one_row_per_label_present():
    summary = summarize_results(hand_scored(), hand_chargebacks())
    assert sorted(summary["risk_label"]) == ["high", "low", "medium"]


def test_summary_omits_labels_with_no_payments():
    scored = hand_scored()
    scored["risk_label"] = "low"
    summary = summarize_results(scored, hand_chargebacks())
    assert summary["risk_label"].tolist() == ["low"]


def test_no_chargebacks_gives_zero_rates_not_missing_values():
    empty = hand_chargebacks(transaction_ids=())
    summary = summarize_results(hand_scored(), empty)
    assert (summary["chargebacks"] == 0).all()
    assert (summary["chargeback_rate"] == 0).all()
    assert not summary.isna().any().any()


def test_chargebacks_for_unknown_transactions_are_ignored():
    chargebacks = hand_chargebacks(transaction_ids=(1, 3, 999))
    summary = summarize_results(hand_scored(), chargebacks)
    assert summary["chargebacks"].sum() == 2


def test_summary_does_not_modify_its_inputs():
    scored = hand_scored()
    chargebacks = hand_chargebacks()
    scored_before, chargebacks_before = scored.copy(), chargebacks.copy()

    summarize_results(scored, chargebacks)

    pd.testing.assert_frame_equal(scored, scored_before)
    pd.testing.assert_frame_equal(chargebacks, chargebacks_before)


def test_duplicate_chargeback_rows_are_not_double_counted():
    chargebacks = hand_chargebacks(transaction_ids=(1, 1, 3))
    summary = summarize_results(hand_scored(), chargebacks).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 1
    assert summary["chargebacks"].sum() == 2
    assert (summary["chargeback_rate"] <= 1).all()


def test_duplicate_chargebacks_do_not_change_the_summary():
    clean = summarize_results(hand_scored(), hand_chargebacks())
    repeated = summarize_results(hand_scored(), hand_chargebacks((1, 1, 3, 3, 3)))
    pd.testing.assert_frame_equal(clean, repeated)


# ---------------------------------------------------------------------------
# Scoring pipeline: structural checks on the real data
# ---------------------------------------------------------------------------

def test_scoring_keeps_every_transaction_once(inputs, scored):
    _, transactions, _ = inputs
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_scores_are_between_0_and_100(scored):
    assert scored["risk_score"].between(0, 100).all()


def test_labels_agree_with_scores(scored):
    expected = scored["risk_score"].apply(label_risk)
    assert (scored["risk_label"] == expected).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_higher_label_never_has_lower_score_than_lower_label(scored):
    by_label = scored.groupby("risk_label")["risk_score"].agg(["min", "max"])
    assert by_label.loc["high", "min"] > by_label.loc["medium", "max"]
    assert by_label.loc["medium", "min"] > by_label.loc["low", "max"]


# ---------------------------------------------------------------------------
# Metrics must reconcile with the source data
# ---------------------------------------------------------------------------

def test_summary_totals_reconcile_with_source_data(inputs, scored):
    _, transactions, chargebacks = inputs
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)


def test_summary_averages_and_rates_are_internally_consistent(inputs, scored):
    _, _, chargebacks = inputs
    summary = summarize_results(scored, chargebacks)

    assert (summary["avg_amount_usd"] * summary["transactions"]).sum() == pytest.approx(
        summary["total_amount_usd"].sum()
    )
    assert summary["chargeback_rate"].between(0, 1).all()
    expected_rate = summary["chargebacks"] / summary["transactions"]
    pd.testing.assert_series_equal(summary["chargeback_rate"], expected_rate, check_names=False)


# ---------------------------------------------------------------------------
# Input data quality: bad data would silently distort every metric above
# ---------------------------------------------------------------------------

def test_ids_are_unique(inputs):
    accounts, transactions, chargebacks = inputs
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique
    assert chargebacks["transaction_id"].is_unique


def test_every_transaction_has_a_known_account(inputs):
    accounts, transactions, _ = inputs
    assert transactions["account_id"].isin(accounts["account_id"]).all()


def test_every_chargeback_matches_a_known_transaction(inputs):
    _, transactions, chargebacks = inputs
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_chargeback_flag_in_transactions_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_amounts_and_losses_are_positive(inputs):
    _, transactions, chargebacks = inputs
    assert (transactions["amount_usd"] > 0).all()
    assert (chargebacks["loss_amount_usd"] > 0).all()


def test_loss_never_exceeds_payment_amount(inputs):
    _, transactions, chargebacks = inputs
    joined = chargebacks.merge(transactions[["transaction_id", "amount_usd"]], on="transaction_id")
    assert (joined["loss_amount_usd"] <= joined["amount_usd"] + 1e-9).all()


def test_flag_columns_only_contain_zero_or_one(inputs):
    _, transactions, _ = inputs
    assert set(transactions["is_international"]) <= {0, 1}
    assert set(transactions["chargeback_within_60d"]) <= {0, 1}


# ---------------------------------------------------------------------------
# Business outcomes on the sample data (regression guards, not proof the model
# works on real traffic: the sample is only 20 payments)
# ---------------------------------------------------------------------------

def test_no_known_fraud_is_labeled_low(inputs, scored):
    _, _, chargebacks = inputs
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert len(fraud) == len(chargebacks)
    assert (fraud["risk_label"] != "low").all()


def test_high_label_captures_most_fraud_dollars(inputs, scored):
    _, _, chargebacks = inputs
    losses = chargebacks.merge(
        scored[["transaction_id", "risk_label"]], on="transaction_id"
    )
    caught = losses.loc[losses["risk_label"] == "high", "loss_amount_usd"].sum()
    assert caught / losses["loss_amount_usd"].sum() >= 0.8


def test_high_label_has_the_highest_chargeback_rate(inputs, scored):
    _, _, chargebacks = inputs
    rates = summarize_results(scored, chargebacks).set_index("risk_label")["chargeback_rate"]
    assert rates["high"] > rates["medium"] >= rates["low"]


# ---------------------------------------------------------------------------
# Report output
# ---------------------------------------------------------------------------

def test_main_prints_both_report_sections(capsys):
    analyze_fraud.main()
    output = capsys.readouterr().out

    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
    assert "chargeback_rate" in output
    # Header row plus 10 transactions in the top-10 table
    top_section = output.split("Risk summary")[0].strip().splitlines()
    assert len([line for line in top_section if line.strip()]) == 1 + 1 + 10
