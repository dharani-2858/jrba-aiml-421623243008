import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

RAW_COLUMNS = ["customer_id", "area", "area_type", "plan", "monthly_fee", "tenure_months",
               "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m",
               "late_payments_last_6m", "payment_mode", "final_bill_raised", "churned"]

# 8 messy rows: 1 duplicate id (R5), 1 empty churned (R4), tenure 0 / -3 / empty (R6)
RAW_ROWS = [
    ["MFN1001", "Melur", " rural", "  PLUS ", "Rs 699", "39", "42.5", "1", "0", "0", "UPI", "No", "No"],
    ["MFN1002", "Madurai City", "URBAN", "basic", "499", "12", "", "0", "3", "2", "Cash", "Yes", "YES"],
    ["MFN1001", "Melur", "Rural", "Plus", "699", "39", "42.5", "1", "0", "0", "UPI", "No", "No"],
    ["MFN1003", "Usilampatti", "Rural", "Pro", "Rs 1,099", "5", "180", "2", "1", "1", "AutoPay", "No", ""],
    ["MFN1004", "Peraiyur", "Rural", "Basic", "499", "0", "30", "0", "0", "0", "UPI", "No", "No"],
    ["MFN1005", "Vadipatti", "rural", "Basic", "499", "-3", "30", "0", "0", "0", "UPI", "No", "no"],
    ["MFN1006", "Melur", "Rural", "Basic", "499", "", "30", "0", "0", "0", "UPI", "No", "No"],
    ["MFN1007", "Thiruparankundram", "urban", "Pro", "Rs 1,099", "20", "190", "0", "2", "1", "AutoPay", "No", " no "],
]


def write_raw_csv(folder):
    path = folder / "customers.csv"
    pd.DataFrame(RAW_ROWS, columns=RAW_COLUMNS).to_csv(path, index=False)
    return path


def test_load_raw_reads_text(tmp_path):
    raw = prep.load_raw(write_raw_csv(tmp_path))
    assert raw["monthly_fee"].iloc[0] == "Rs 699"
    assert raw["churned"].iloc[3] == ""


def test_clean_customers_applies_all_rules(tmp_path):
    raw = prep.load_raw(write_raw_csv(tmp_path))
    clean = prep.clean_customers(raw)
    assert list(clean["customer_id"]) == ["MFN1001", "MFN1002", "MFN1007"]
    assert list(clean["plan"]) == ["Plus", "Basic", "Pro"]
    assert list(clean["area_type"]) == ["Rural", "Urban", "Urban"]
    assert list(clean["monthly_fee"]) == [699, 499, 1099]
    assert list(clean["churned"]) == [0, 1, 0]
    assert clean["avg_speed_mbps"].isna().sum() == 1
    assert list(clean.columns) == RAW_COLUMNS
    assert list(clean.index) == [0, 1, 2]


def test_clean_customers_does_not_change_input(tmp_path):
    raw = prep.load_raw(write_raw_csv(tmp_path))
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_rows_removed_by_rule(tmp_path):
    raw = prep.load_raw(write_raw_csv(tmp_path))
    assert prep.rows_removed(raw) == {"R4": 1, "R5": 1, "R6": 3}


def test_churn_rate_by_is_sorted_and_rounded():
    df = pd.DataFrame({"payment_mode": ["UPI", "Cash", "UPI", "AutoPay", "Cash", "UPI"],
                       "churned": [1, 1, 0, 0, 0, 0]})
    rates = prep.churn_rate_by(df, "payment_mode")
    assert list(rates.index) == ["AutoPay", "Cash", "UPI"]
    assert list(rates.values) == [0.0, 50.0, 33.3]


def test_prep_main_prints_four_lines_and_writes_files(tmp_path, monkeypatch, capsys):
    csv_path = write_raw_csv(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert prep.main([str(csv_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["Raw rows: 8", "Clean rows: 3", "Churn rate: 33.3%", "Missing avg_speed_mbps: 1"]
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_split_data_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert (len(X_train), len(X_test)) == (450, 150)
    assert int(y_test.sum()) == 40


def test_pipeline_handles_missing_speed(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert X_train["avg_speed_mbps"].isna().any()
    pipe = train.build_pipeline(train.LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    assert len(pipe.predict(X_test)) == 150


def test_group_report_example():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert list(report.loc["A"]) == [2, 0.0, 50.0, 0.0]
    assert list(report.loc["B"]) == [3, 100.0, 66.7, 0.667]


def test_group_report_works_with_series_input():
    y_true = pd.Series([1, 0, 1, 0], index=[10, 11, 12, 13])
    groups = pd.Series(["Rural", "Urban", "Rural", "Urban"], index=[10, 11, 12, 13])
    report = train.group_report(y_true, [1, 0, 0, 0], groups)
    assert report.loc["Rural", "recall"] == 0.5
    assert report.loc["Urban", "recall"] == 0.0


def test_train_main_prints_all_models(customers, capsys):
    assert train.main([]) == 0
    out = capsys.readouterr().out
    for name in ["baseline", "logistic_balanced", "tree", "leakage", "5-fold CV F1", "Rural", "Urban"]:
        assert name in out


def tiny_ticket_model():
    df = pd.DataFrame({
        "text": ["bill amount wrong", "bill paid twice", "new connection needed", "install router at shop",
                 "no internet at all", "net not working", "speed is very slow", "slow speed at night"],
        "category": ["billing", "billing", "installation", "installation",
                     "no_connection", "no_connection", "slow_speed", "slow_speed"],
    })
    return tickets.build_text_model().fit(df["text"], df["category"])


def test_clean_text_symbols_and_spaces():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_predict_ticket_confident_answer_is_plain_str():
    category, probability = tickets.predict_ticket(tiny_ticket_model(), "no internet at all")
    assert category == "no_connection"
    assert type(category) is str
    assert 0.5 <= probability <= 1.0


def test_predict_ticket_tamil_script_needs_human():
    category, probability = tickets.predict_ticket(tiny_ticket_model(), "இணயம் ேவல ெசய்யவல்ல")
    assert category == "needs_human"
    assert probability == 0.25


def test_top_words_returns_n_words():
    words = tickets.top_words(tiny_ticket_model(), "billing", 3)
    assert len(words) == 3
    assert "bill" in words


def test_tickets_main_without_text_prints_usage(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Usage: python tickets.py")
    assert "Traceback" not in captured.err


def test_ticket_metrics_match_check_table():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963


def test_encode_labels_unknown_answer_raises_keyerror():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

Add test for encode_labels



