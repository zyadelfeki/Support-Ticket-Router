import numpy as np
from gensim.models import KeyedVectors
from src.embeddings import AverageEmbedder, build_embedding_pipeline, oov_rate, tokenize


def toy_kv():
    kv = KeyedVectors(vector_size=3)
    kv.add_vectors(["charged", "twice", "login"],
                   np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32))
    return kv


def test_tokenize():
    assert tokenize("I was Charged twice!") == ["i", "was", "charged", "twice"]


def test_average_and_oov_zero_vector():
    emb = AverageEmbedder(toy_kv()).transform(["charged twice", "zzz qqq"])
    assert np.allclose(emb[0], [0.5, 0.5, 0])
    assert np.allclose(emb[1], [0, 0, 0])


def test_oov_rate():
    assert oov_rate(toy_kv(), ["charged zzz"]) == 0.5


def test_pipeline_fits():
    p = build_embedding_pipeline(toy_kv()).fit(["charged", "twice", "login", "login now"], ["a", "a", "b", "b"])
    assert p.predict(["login"])[0] == "b"


def test_hybrid_union_fits():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from src.router import tfidf_features
    p = Pipeline([("f", FeatureUnion([("t", tfidf_features()), ("e", AverageEmbedder(toy_kv()))])),
                  ("c", LogisticRegression(max_iter=500))])
    p.fit(["charged twice", "charged again", "login failed", "login error"], ["a", "a", "b", "b"])
    assert p.predict(["login"])[0] == "b"
