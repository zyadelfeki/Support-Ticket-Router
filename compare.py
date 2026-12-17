"""Run: python compare.py [model names]
Repeated 5-fold CV (3 repeats), same folds and classifier family for every method.
Default model: glove-wiki-gigaword-100 (~130 MB). Others: word2vec-google-news-300 (~1.6 GB),
fasttext-wiki-news-subwords-300 (~1 GB).
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline
from src.embeddings import AverageEmbedder, build_embedding_pipeline, oov_rate
from src.router import build_pipeline, load_data, tfidf_features

names = sys.argv[1:] or ["glove-wiki-gigaword-100"]
df = load_data()
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
rows = []


def score(name, pipe, oov=None):
    r = cross_validate(pipe, df["text"], df["label"], cv=cv, scoring=["accuracy", "f1_macro"])
    rows.append({"method": name, "accuracy": r["test_accuracy"].mean(), "acc_std": r["test_accuracy"].std(),
                 "macro_f1": r["test_f1_macro"].mean(), "oov_rate": oov})
    print(rows[-1])


score("tfidf", build_pipeline())

import gensim.downloader as api
for name in names:
    print(f"Loading {name} ...")
    kv = api.load(name)
    oov = oov_rate(kv, df["text"])
    score(name, build_embedding_pipeline(kv), oov)
    hybrid = Pipeline([
        ("feats", FeatureUnion([("tfidf", tfidf_features()), ("emb", AverageEmbedder(kv))])),
        ("clf", LogisticRegression(C=10, max_iter=2000)),
    ])
    score(f"tfidf+{name}", hybrid, oov)

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
Path("results").mkdir(exist_ok=True)
res.to_csv("results/comparison.csv", index=False)
