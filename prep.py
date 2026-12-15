"""Task 1 - load, clean and explore the Malligai Fibernet customer data."""
# AI-assisted (Claude), drafted from the task brief - review every line and test it before you submit.

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts into files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"
YES_NO = {"yes": 1, "no": 0}
INT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text, exactly as the task says."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _clean(raw):
    """Apply the 8 rules in order. Returns (clean DataFrame, rows removed per rule)."""
    columns = list(raw.columns)  # the original column order
    df = raw.copy()  # the input must not change
    removed = {}

    # R1: remove spaces at the start and end of every value
    for col in columns:
        df[col] = df[col].str.strip()

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee -> whole number ("Rs 1,099" -> 1099)
    fee = df["monthly_fee"].str.replace(r"(?i)rs", "", regex=True)
    fee = fee.str.replace(",", "", regex=False).str.strip()
    df["monthly_fee"] = pd.to_numeric(fee).astype(int)

    # R4: churned -> 1 / 0; drop rows where it is anything else (for example empty)
    churned = df["churned"].str.lower().map(YES_NO)
    keep = churned.notna()
    removed["R4"] = int((~keep).sum())
    df = df[keep].copy()
    df["churned"] = churned[keep].astype(int)

    # R5: drop repeated customer_id rows, keep the first
    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first")
    removed["R5"] = before - len(df)

    # R6: tenure_months must be a whole number of at least 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = tenure >= 1  # empty (NaN), 0 and negative values are all False
    removed["R6"] = int((~keep).sum())
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)

    # R7: avg_speed_mbps -> number; missing values stay NaN (filled later, in the model pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: three count columns -> int; original column order; fresh index
    for col in INT_COLUMNS:
        df[col] = pd.to_numeric(df[col]).astype(int)
    df = df[columns].reset_index(drop=True)
    return df, removed


def clean_customers(raw):
    """Return a new, cleaned DataFrame (rules R1-R8, in order)."""
    return _clean(raw)[0]


def rows_removed(raw):
    """How many rows each rule removed, e.g. {'R4': 5, 'R5': 12, 'R6': 4}. Use it for the Report table."""
    return _clean(raw)[1]


def churn_rate_by(df, column):
    """Churn rate in % for each value of `column`, 1 decimal, sorted A-Z / smallest first."""
    rates = df.groupby(column)["churned"].mean() * 100
    return rates.round(1).sort_index()


def save_eda_chart(df, path):
    """Two bar charts side by side: churn % by payment_mode and by support_calls_last_3m."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        rates = churn_rate_by(df, column)
        ax.bar(rates.index.astype(str), rates.values)
        ax.set_title(f"Churn % by {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Churn rate (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    path = args[0] if args else DEFAULT_PATH
    raw = load_raw(path)
    clean = clean_customers(raw)

    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)
    save_eda_chart(clean, out / "eda.png")

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
