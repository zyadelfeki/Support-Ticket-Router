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
python cv_eval.py         # repeated 5-fold CV for TF-IDF
python compare.py         # TF-IDF vs pretrained GloVe vs hybrid (CV)
python -m pytest -q       # tests
streamlit run app.py      # web app
```

## Method
TF-IDF (word 1-2 grams + character 2-5 grams, sublinear tf) + logistic regression (C=10). 273 hand-written synthetic tickets (91/class). Stratified 70/30 hold-out (seed 42) plus repeated 5-fold CV.

## Results
- Hold-out (82 tickets): accuracy 0.951, macro-F1 0.952.
- Repeated 5-fold CV (15 folds): accuracy 0.946 +/- 0.023.
- First prototype (90 tickets, word TF-IDF only): hold-out accuracy 0.593 on 27 tickets. Most of the gain comes from more and more varied training data; the word+char features add a smaller gain (CV ~0.91 -> ~0.95 on the same data).
- Pretrained GloVe (100-d, averaged) on the 90-ticket prototype split: accuracy 0.704. Re-run `python compare.py` for the current dataset.

## Limitations
The tickets are synthetic and written by the same author, so they share vocabulary and style; real customer tickets will be harder. English only. Tickets are not stored.
