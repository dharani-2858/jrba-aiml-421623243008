"""Task 3 - sort support tickets with TF-IDF + Naive Bayes; unsure tickets go to a person."""
# AI-assisted (Claude), drafted from the task brief - review every line and test it before you submit.

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]
DATA_PATH = "data/tickets.csv"


def clean_text(text):
    """Lowercase; every character that is not a-z, 0-9 or a space becomes a space;
    repeated spaces are squeezed into one; spaces at both ends are removed."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    """75/25 stratified split (random_state=42). Returns (model, metrics, X_test, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """The n words / word pairs with the highest feature_log_prob_ for `category`
    (highest first; equal values A-Z)."""
    nb = model.named_steps["nb"]
    names = model.named_steps["tfidf"].get_feature_names_out()
    scores = nb.feature_log_prob_[list(nb.classes_).index(category)]
    order = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
    return [str(names[i]) for i in order[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """(category, probability). Below min_confidence the category is 'needs_human'."""
    probabilities = model.predict_proba([text])[0]
    best = int(probabilities.argmax())
    probability = float(probabilities[best])
    category = str(model.named_steps["nb"].classes_[best])
    if probability < min_confidence:
        category = "needs_human"
    return category, round(probability, 2)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    text = " ".join(args).strip()
    if not text:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1
    df = pd.read_csv(DATA_PATH)
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, text)
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
