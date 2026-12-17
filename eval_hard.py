"""Run: python -W ignore eval_hard.py [model names]
Train on data/tickets.csv, test ONCE on data/hard_test.csv (60 paraphrased/noisy tickets).
Do not tune the model on this file.
"""
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from src.embeddings import AverageEmbedder, build_embedding_pipeline, oov_rate
from src.router import ROOT, build_pipeline, load_data, tfidf_features

names = sys.argv[1:] or ["glove-wiki-gigaword-100"]
train = load_data()
hard = pd.read_csv(ROOT / "data" / "hard_test.csv")
rows = []


def score(name, pipe, oov=None):
    pipe.fit(train["text"], train["label"])
    pred = pipe.predict(hard["text"])
    rows.append({"method": name, "accuracy": accuracy_score(hard["label"], pred),
                 "macro_f1": f1_score(hard["label"], pred, average="macro"), "oov_rate": oov})
    wrong = hard[pred != hard["label"]].assign(pred=pred[pred != hard["label"]])
    print(f"\n{name}: {len(wrong)} wrong")
    print(wrong.to_string(index=False))


score("tfidf", build_pipeline())
import gensim.downloader as api
for name in names:
    kv = api.load(name)
    oov = oov_rate(kv, hard["text"])
    score(name, build_embedding_pipeline(kv), oov)
    score(f"tfidf+{name}", Pipeline([
        ("feats", FeatureUnion([("tfidf", tfidf_features()), ("emb", AverageEmbedder(kv))])),
        ("clf", LogisticRegression(C=10, max_iter=2000)),
    ]), oov)
print()
print(pd.DataFrame(rows).round(3).to_string(index=False))
