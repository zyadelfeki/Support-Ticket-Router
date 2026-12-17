"""Run: python evaluate.py"""
from src.router import LABELS, evaluate, train_and_save

pipe, x_te, y_te = train_and_save()
r = evaluate(pipe, x_te, y_te)
print(f"Held-out tickets: {len(y_te)}")
print(f"Accuracy: {r['accuracy']:.3f}")
print(f"Macro-F1: {r['macro_f1']:.3f}")
print(r["report"])
print("Confusion matrix (rows=true, cols=pred):", LABELS)
print(r["confusion"])
