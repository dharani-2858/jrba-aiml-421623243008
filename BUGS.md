# Bugs found in ml_utils.py

I tested each function, wrote a failing test first, and then fixed one bug per commit.

| # | Function | What was wrong | What happened because of it | Fix commit |
|---|----------|----------------|------------------------------|------------|
| 1 | encode_labels | It looked up the raw text in LABELS without cleaning it | " no " or "YES" caused a KeyError | Fix: encode_labels ignores case and spaces |
| 2 | split_and_scale | The scaler was fitted on all the rows before the split | Test data information leaked into scaling, so scores looked better than they are | Fix: split_and_scale fits scaler on training rows only |
| 3 | apply_threshold | It used > instead of >= | A probability exactly equal to the threshold was marked 0 instead of 1 | Fix: apply_threshold uses >= threshold |
| 4 | confusion_counts | False positives and false negatives were swapped | Precision and recall were calculated from wrong counts | Fix: confusion_counts swaps fp and fn |
| 5 | precision_recall | It divided without checking whether the bottom was 0 | ZeroDivisionError when the model predicted no churners | Fix: precision_recall returns 0.0 when denominator is 0 |
| 6 | f1 | It used the simple average instead of the harmonic mean | F1 was too high, for example 0.75 instead of 0.667 | Fix: f1 uses harmonic mean |

## How I tested
For each bug I added one test to tests/test_ml.py, saw the GitHub Actions run fail,
fixed only that bug in ml_utils.py, and saw the run turn green.
