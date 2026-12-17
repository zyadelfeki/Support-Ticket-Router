import pytest
from src.router import build_pipeline, evaluate, load_data, predict_ticket, split


def test_data_balanced():
    df = load_data()
    assert df["label"].value_counts().min() >= 90


def test_split_no_overlap():
    x_tr, x_te, _, _ = split(load_data())
    assert set(x_tr).isdisjoint(set(x_te))


def test_model_holdout_above_80pct():
    x_tr, x_te, y_tr, y_te = split(load_data())
    pipe = build_pipeline().fit(x_tr, y_tr)
    assert evaluate(pipe, x_te, y_te)["accuracy"] > 0.8


def test_empty_rejected():
    x_tr, _, y_tr, _ = split(load_data())
    pipe = build_pipeline().fit(x_tr, y_tr)
    with pytest.raises(ValueError):
        predict_ticket(pipe, "   ")
