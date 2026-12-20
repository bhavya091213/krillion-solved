"""Is the Krillion's quip type predictable from the PROMPT alone? (dev prompts, harness folds, 1 thread)
Multinomial logistic regression on the prompt embedding, out of fold; compares to the class prior.
Run: python prompt_type.py
"""
import json
import os
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA, OUT = ROOT / "data" / "dataset", ROOT / "data" / "experiments" / "tastetypes"
L = [json.loads(x) for x in (OUT / "quips_dev.jsonl").open(encoding="utf-8")]
lab = np.load(OUT / "quip_type6.npy")
order = {p: i for i, p in enumerate(json.loads((DATA / "features.json").read_text(encoding="utf-8"))["ranges"])}
EP = np.load(DATA / "emb_prompts.npy")
per = {}
for x, t in zip(L, lab):
    if x["is_gem"] and x["pid"] not in per:
        per[x["pid"]] = (int(t), x["fold"])
pids = list(per)
y = np.array([per[p][0] for p in pids]); f = np.array([per[p][1] for p in pids])
X = EP[[order[p] for p in pids]]
K = lab.max() + 1
for C_ in (0.3, 1.0, 3.0):
    P = np.zeros((len(y), K)); prior = np.zeros((len(y), K))
    for k in range(5):
        tr, te = f != k, f == k
        m = LogisticRegression(C=C_, max_iter=2000).fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])
        prior[te] = np.bincount(y[tr], minlength=K) / tr.sum()
    print(f"C={C_}: n={len(y)} acc {np.mean(P.argmax(1) == y):.3f} vs majority {np.mean(prior.argmax(1) == y):.3f} | "
          f"logloss {log_loss(y, P, labels=range(K)):.3f} vs prior {log_loss(y, prior, labels=range(K)):.3f}")
# also: do quipped non-Krillions in the same prompt share the Krillion's type? (type 'stickiness' per prompt)
same = Counter()
for x, t in zip(L, lab):
    if not x["is_gem"] and x["pid"] in per:
        same[int(t) == per[x["pid"]][0]] += 1
print("quipped non-Krillions sharing the prompt's Krillion type:", round(same[True] / max(1, sum(same.values())), 3),
      "(chance ~", round(float(np.sum((np.bincount(lab) / len(lab)) ** 2)), 3), ")")
