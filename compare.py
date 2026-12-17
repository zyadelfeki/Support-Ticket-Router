"""Run: python compare.py [model names]
Compares TF-IDF with averaged pretrained vectors on the SAME split and classifier.
Default model: glove-wiki-gigaword-100 (~130 MB download, cached by gensim).
Other options: word2vec-google-news-300 (~1.6 GB), fasttext-wiki-news-subwords-300 (~1 GB).
"""
import sys
from pathlib import Path
import pandas as pd
from src.embeddings import build_embedding_pipeline, oov_rate
from src.router import build_pipeline, evaluate, load_data, split

names = sys.argv[1:] or ["glove-wiki-gigaword-100"]
x_tr, x_te, y_tr, y_te = split(load_data())
rows = []

r = evaluate(build_pipeline().fit(x_tr, y_tr), x_te, y_te)
rows.append({"method": "tfidf", "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "oov_rate": None})

import gensim.downloader as api
for name in names:
    print(f"Loading {name} ...")
    kv = api.load(name)
    pipe = build_embedding_pipeline(kv).fit(x_tr, y_tr)
    r = evaluate(pipe, x_te, y_te)
    print(r["report"])
    rows.append({"method": name, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                 "oov_rate": oov_rate(kv, x_te)})

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
Path("results").mkdir(exist_ok=True)
res.to_csv("results/comparison.csv", index=False)
