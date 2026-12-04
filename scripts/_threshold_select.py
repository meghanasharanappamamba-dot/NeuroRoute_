"""Threshold selection helper — run once, results inform the constant in hybrid.py."""
import sys
sys.path.insert(0, '.')

import joblib
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from scripts.train_classifier import load_dataset, group_aware_split
from backend.router.analyzer import QueryAnalyzer

queries, labels, groups = load_dataset()
train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)
X_val = [queries[i] for i in val_idx]
y_val = [labels[i]  for i in val_idx]

pipeline = joblib.load('models/complexity_classifier.joblib')
classes  = list(pipeline.classes_)
proba    = pipeline.predict_proba(X_val)
CLASSES  = ['LOW', 'MEDIUM', 'HIGH']

analyzer = QueryAnalyzer()
h_preds  = [analyzer.analyze(q).complexity.value for q in X_val]
n_high   = sum(1 for y in y_val if y == 'HIGH')
n_low    = sum(1 for y in y_val if y == 'LOW')

print(f"Val: {len(X_val)} queries | HIGH={n_high} LOW={n_low} MED={len(X_val)-n_high-n_low}")
print()
header = f"{'Thresh':>7}  {'Acc':>5}  {'MacF1':>5}  {'HIGHrec':>7}  {'ML%':>5}  {'Under':>8}  {'Over':>8}"
print(header)
print("-" * len(header))

order = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}

for thresh in [0.0, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.01]:
    hybrid = []
    ml_used = 0
    for pv, h in zip(proba, h_preds):
        max_p   = max(pv)
        ml_pred = classes[list(pv).index(max(pv))]
        if max_p >= thresh:
            final = ml_pred if order[ml_pred] >= order[h] else h
            ml_used += 1
        else:
            final = h
        hybrid.append(final)

    acc    = accuracy_score(y_val, hybrid)
    _, _, f, _ = precision_recall_fscore_support(y_val, hybrid, labels=CLASSES,
                                                  average='macro', zero_division=0)
    high_r = precision_recall_fscore_support(y_val, hybrid, labels=['HIGH'],
                                              average=None, zero_division=0)[1][0]
    under  = sum(1 for t, p in zip(y_val, hybrid) if t == 'HIGH' and order[p] < order[t])
    over   = sum(1 for t, p in zip(y_val, hybrid) if t == 'LOW'  and order[p] > order[t])

    t_str = f"{thresh:.2f}" if thresh <= 1.0 else "1.0 (heur)"
    print(f"{t_str:>9}  {acc:.3f}  {f:.3f}  {high_r:.3f}    {ml_used/len(X_val)*100:>4.0f}%"
          f"  {under}/{n_high}={under/n_high:.2f}  {over}/{n_low}={over/n_low:.2f}")
