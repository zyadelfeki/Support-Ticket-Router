# Support Ticket Router

NLP course project: routes a customer message to **billing**, **account_access**, or **technical_support**.

## Setup (Windows PowerShell)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands
```
python evaluate.py        # train + held-out evaluation
pytest -q                 # tests
streamlit run app.py      # web app
```

## Method
TF-IDF (unigrams+bigrams, sublinear tf) + logistic regression. 90 hand-written synthetic tickets (30/class), stratified 70/30 split, seed 42.

## Baseline result (seed 42, 27 held-out tickets)
Accuracy 0.593, macro-F1 0.572 (chance = 0.333). Weakest class: account_access. The test set is tiny, so treat these numbers as noisy.

## Limitations
Synthetic, short, English-only data; very small test set. Tickets are not stored.

## Next experiment
Replace TF-IDF with averaged Skip-gram, CBOW and GloVe vectors, keep the same split and classifier, and compare accuracy and macro-F1. Paraphrased tickets should show where dense vectors help (needs embeddings trained on a larger corpus or pretrained vectors).
