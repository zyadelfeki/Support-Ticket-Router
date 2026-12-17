"""Run: python cv_eval.py  -> repeated 5-fold stratified CV (3 repeats) for TF-IDF."""
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from src.router import build_pipeline, load_data

df = load_data()
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
r = cross_validate(build_pipeline(), df["text"], df["label"], cv=cv, scoring=["accuracy", "f1_macro"])
print(f"Tickets: {len(df)}  folds: {len(r['test_accuracy'])}")
print(f"Accuracy: {r['test_accuracy'].mean():.3f} +/- {r['test_accuracy'].std():.3f}")
print(f"Macro-F1: {r['test_f1_macro'].mean():.3f} +/- {r['test_f1_macro'].std():.3f}")
