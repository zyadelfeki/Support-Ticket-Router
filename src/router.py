"""TF-IDF + logistic regression ticket router."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tickets.csv"
MODEL = ROOT / "models" / "tfidf_lr.joblib"
LABELS = ["billing", "account_access", "technical_support"]


def load_data(path=DATA):
    df = pd.read_csv(path).dropna()
    df["text"] = df["text"].str.strip()
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def split(df, test_size=0.3, seed=42):
    return train_test_split(df["text"], df["label"], test_size=test_size,
                            stratify=df["label"], random_state=seed)


def tfidf_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


def build_pipeline():
    return Pipeline([
        ("tfidf", tfidf_features()),
        ("clf", LogisticRegression(C=10, max_iter=1000)),
    ])


def evaluate(pipe, x_test, y_test):
    pred = pipe.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "report": classification_report(y_test, pred, labels=LABELS, zero_division=0),
        "confusion": confusion_matrix(y_test, pred, labels=LABELS),
    }


def predict_ticket(pipe, text):
    text = (text or "").strip()
    if not text:
        raise ValueError("Ticket text is empty.")
    probs = pipe.predict_proba([text])[0]
    ranked = sorted(zip(pipe.classes_, probs), key=lambda p: -p[1])
    return ranked[0][0], ranked


def train_and_save():
    x_tr, x_te, y_tr, y_te = split(load_data())
    pipe = build_pipeline().fit(x_tr, y_tr)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL)
    return pipe, x_te, y_te


def load_model():
    if not MODEL.exists():
        train_and_save()
    return joblib.load(MODEL)
