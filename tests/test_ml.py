# jrba-aiml-421623243008

Churn prediction and support-ticket sorting for Malligai Fibernet (JRBA Section 2 - AI / ML Developer).

## How to run

Run every command from the top folder of the repository.

```
python -m venv .venv
.venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

| Command | What it does |
| --- | --- |
| `python prep.py` | Cleans `data/customers.csv`, prints 4 summary lines, writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Trains and compares 4 churn models, cross-validation, leakage run, fairness table, writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Sorts one support ticket, or says `needs_human` when unsure |

Run the tests with `python -m pytest`.
def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
