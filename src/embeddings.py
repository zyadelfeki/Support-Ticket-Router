"""Average pretrained word vectors into one vector per ticket."""
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text):
    return TOKEN.findall(text.lower())


class AverageEmbedder(BaseEstimator, TransformerMixin):
    """kv: any mapping-like object with `in`, `[]` and `vector_size` (gensim KeyedVectors)."""

    def __init__(self, kv=None):
        self.kv = kv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        dim = self.kv.vector_size
        out = np.zeros((len(X), dim), dtype=np.float32)
        for i, text in enumerate(X):
            vecs = [self.kv[t] for t in tokenize(text) if t in self.kv]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out


def oov_rate(kv, texts):
    toks = [t for x in texts for t in tokenize(x)]
    return sum(t not in kv for t in toks) / max(len(toks), 1)


def build_embedding_pipeline(kv):
    return Pipeline([
        ("embed", AverageEmbedder(kv)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
