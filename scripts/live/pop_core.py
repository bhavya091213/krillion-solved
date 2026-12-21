"""Order guesses from a day's answer-popularity list (pop_extract.py output). No language model.

Facts this rests on (day 158, the only day with both lists; docs/wiki/experiments/popularity.md):
every listed answer is an accepted answer (59,072 of 59,072, exact strings), and tier falls with pick
count: answers picked by under ~20 players were deep cuts in 26,265 of 26,265 cases. Tiers are correlated
with pick share, not thresholds on it (deep cuts reach 2.3% share, rares go down to 16 picks).

Model, kept tiny: two 1-D tables of P(class | bin), one on log pick share, one on the popularity quantile
(share of the prompt's answers picked more often, ties at mid-rank), averaged. Classes follow the tier
model: common (plankton / tooclever / schooler), rare, deep, krillion. Optionally multiplied by the tier
model's own split for the answer (naive Bayes against the model's mean split). Within a prompt both
features fall monotonically with count, so without the tier model the order is simply least-picked first;
the tables set the expected points, and ties (to 0.1 point) go to plain-ASCII strings, then the lowest count, then the shortest.
"""

from __future__ import annotations

import math
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments" / "coverage"))
from history import norm_key as strict_key  # noqa: E402  (casefold + collapsed spaces; the history pack's key)
from cov_common import norm_key as loose_key  # noqa: E402  (accents, punctuation, articles, qualifiers)

CLASSES = ("common", "rare", "deep", "krillion")
TIER_CLASS = {"plankton": 0, "tooclever": 0, "schooler": 0, "rare": 1, "deepcut": 2, "krillion": 3}
TIER_POINTS = {"plankton": 10, "tooclever": 15, "schooler": 30, "rare": 60, "deepcut": 85, "krillion": 100}
CLASS_POINTS_DEFAULT = (26.1, 60.0, 85.0, 100.0)  # common = the tier model's average common points
SHARE_EDGES = (-1e9, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 1e9)  # log10 parts-per-million
QUANT_EDGES = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0 + 1e-9)
ALPHA = 2.0  # pseudo-counts per bin, spread as the pooled class mix


class PopModelError(ValueError):
    """Bad table, labels or inputs."""


def quantiles(counts: np.ndarray) -> np.ndarray:
    """Share of answers picked more often, plus half the ties (0 = most picked)."""
    counts = np.asarray(counts, np.float64)
    n = len(counts)
    if n == 0:
        return np.zeros(0)
    order = np.sort(counts)[::-1]
    more = np.searchsorted(-order, -counts, side="left")
    ties = np.searchsorted(-order, -counts, side="right") - more
    return (more + 0.5 * (ties - 1)) / max(n - 1, 1) if n > 1 else np.zeros(1)


def features(counts) -> dict:
    """Per-answer features of one prompt's popularity counts."""
    c = np.asarray(counts, np.float64)
    if c.ndim != 1 or (c < 0).any():
        raise PopModelError("counts must be a 1-D array of non-negative numbers")
    total = c.sum()
    if total <= 0:
        raise PopModelError("a prompt's counts sum to zero")
    share_ppm = c / total * 1e6
    return {"count": c, "log_share": np.log10(np.maximum(share_ppm, 1e-9)), "quant": quantiles(c)}


@dataclass(frozen=True)
class Table:
    """P(class | bin) on one feature."""
    feature: str
    edges: tuple
    probs: tuple  # bins x classes, nested tuples

    def predict(self, values: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(np.asarray(self.edges), values, side="right") - 1, 0, len(self.probs) - 1)
        return np.asarray(self.probs)[idx]


def fit_table(feature: str, edges: tuple, values: np.ndarray, labels: np.ndarray, alpha: float = ALPHA) -> Table:
    """Bin counts per class, smoothed toward the pooled class mix."""
    if len(values) != len(labels) or len(values) == 0:
        raise PopModelError("fit_table needs equal, non-empty values and labels")
    k = len(CLASSES)
    pooled = np.bincount(labels, minlength=k) + 1.0
    pooled = pooled / pooled.sum()
    idx = np.clip(np.searchsorted(np.asarray(edges), values, side="right") - 1, 0, len(edges) - 2)
    probs = []
    for b in range(len(edges) - 1):
        cnt = np.bincount(labels[idx == b], minlength=k) + alpha * pooled
        probs.append(tuple((cnt / cnt.sum()).tolist()))
    return Table(feature, tuple(edges), tuple(probs))


@dataclass(frozen=True)
class PopModel:
    share: Table
    quant: Table
    class_points: tuple = CLASS_POINTS_DEFAULT

    def predict(self, feats: dict) -> np.ndarray:
        return 0.5 * self.share.predict(feats["log_share"]) + 0.5 * self.quant.predict(feats["quant"])

    def to_json(self) -> dict:
        return {"class_points": list(self.class_points),
                "tables": {t.feature: {"edges": list(t.edges), "probs": [list(p) for p in t.probs]}
                           for t in (self.share, self.quant)}}

    @staticmethod
    def from_json(d: dict) -> "PopModel":
        try:
            tabs = {f: Table(f, tuple(v["edges"]), tuple(tuple(p) for p in v["probs"]))
                    for f, v in d["tables"].items()}
            model = PopModel(tabs["log_share"], tabs["quant"], tuple(d["class_points"]))
        except (KeyError, TypeError) as exc:
            raise PopModelError(f"bad pop model: {exc}") from exc
        for t in (model.share, model.quant):
            if len(t.probs) != len(t.edges) - 1 or any(len(p) != len(CLASSES) for p in t.probs):
                raise PopModelError(f"table {t.feature} has the wrong shape")
        return model


def label_index(reveal_round: dict) -> tuple[dict, dict]:
    """strict-key -> tier and loose-key -> tier for one reveal round (answer and displayAnswer)."""
    strict, loose = {}, {}
    for a in reveal_round.get("answers", []):
        names = [a["answer"]] + ([a["displayAnswer"]] if a.get("displayAnswer") else [])
        for s in names:
            strict.setdefault(strict_key(s), a["tier"])
            loose.setdefault(loose_key(s), a["tier"])
    return strict, loose


def lookup(answer: str, index: tuple[dict, dict]):
    """Tier of an answer (strict key first, then loose key); None if not listed."""
    strict, loose = index
    return strict.get(strict_key(answer)) or loose.get(loose_key(answer))


def fit(rounds: list[tuple[list, list]]) -> PopModel:
    """rounds: [(counts, tiers)] with tiers as reveal tier names (every answer labelled)."""
    vals = {"log_share": [], "quant": []}
    labels, pts = [], [[] for _ in CLASSES]
    for counts, tiers in rounds:
        f = features(counts)
        vals["log_share"].append(f["log_share"])
        vals["quant"].append(f["quant"])
        for t in tiers:
            if t not in TIER_CLASS:
                raise PopModelError(f"unknown tier {t!r}")
            labels.append(TIER_CLASS[t])
            pts[TIER_CLASS[t]].append(TIER_POINTS[t])
    lab = np.asarray(labels, np.int64)
    cp = tuple(float(np.mean(p)) if p else d for p, d in zip(pts, CLASS_POINTS_DEFAULT))
    return PopModel(fit_table("log_share", SHARE_EDGES, np.concatenate(vals["log_share"]), lab),
                    fit_table("quant", QUANT_EDGES, np.concatenate(vals["quant"]), lab), cp)


def with_tier_model(p_pop: np.ndarray, p_model: np.ndarray | None, weight: float = 1.0) -> np.ndarray:
    """Naive Bayes: P(class | pop) x (model split / model's mean split)^weight, rows renormalised.
    p_model rows are the tier model's P(class | accepted); NaN rows (answer unknown to the model) keep p_pop."""
    if p_model is None or weight == 0:
        return p_pop
    known = ~np.isnan(p_model).any(axis=1)
    if not known.any():
        return p_pop
    prior = p_model[known].mean(axis=0)
    ratio = np.ones_like(p_pop)
    ratio[known] = (np.clip(p_model[known], 1e-4, 1) / np.clip(prior, 1e-4, 1)) ** weight
    out = p_pop * ratio
    return out / out.sum(axis=1, keepdims=True)


def is_plain(text: str) -> bool:
    """ASCII letters, digits, spaces, hyphens and apostrophes only (easiest to type and match)."""
    return bool(text.strip()) and all(ord(ch) < 128 and (ch.isalnum() or ch in " -'")
                                      for ch in unicodedata.normalize("NFC", text))


def order_round(answers: list[str], counts, model: PopModel, p_model: np.ndarray | None = None,
                p_accept: float = 1.0, tries: int = 16, weight: float = 1.0,
                known: dict | None = None) -> list[dict]:
    """Guesses for one prompt, best expected points first: [{guess, count, ep, p}] (new dicts).
    known: strict key -> tier seen accepted earlier the same day (our own plays); those answers get their
    exact tier points."""
    if len(answers) != len(counts):
        raise PopModelError("answers and counts differ in length")
    if not answers:
        return []
    f = features(counts)
    p = with_tier_model(model.predict(f), p_model, weight)
    ep = p_accept * (p @ np.asarray(model.class_points))
    is_known = np.zeros(len(answers), bool)
    for i, a in enumerate(answers):
        tier = (known or {}).get(strict_key(a))
        if tier in TIER_CLASS:
            p[i] = np.eye(len(CLASSES))[TIER_CLASS[tier]]
            ep[i] = TIER_POINTS[tier]
            is_known[i] = True
    plain = np.array([is_plain(a) for a in answers])
    keys = sorted(range(len(answers)), key=lambda i: (-round(float(ep[i]), 1), not is_known[i], not plain[i],
                                                      f["count"][i], len(answers[i]), answers[i]))
    out, seen = [], set()
    for i in keys:
        k = strict_key(answers[i])
        if k in seen:
            continue
        seen.add(k)
        out.append({"guess": answers[i], "count": int(f["count"][i]), "ep": round(float(ep[i]), 3),
                    "p": [round(float(x), 4) for x in p[i]]})
        if len(out) >= tries:
            break
    return out


def log_loss(model: PopModel, counts, tiers) -> float:
    """Mean negative log-likelihood of the classes of one labelled prompt."""
    p = model.predict(features(counts))
    lab = np.asarray([TIER_CLASS[t] for t in tiers])
    return float(-np.mean(np.log(np.clip(p[np.arange(len(lab)), lab], 1e-9, 1))))


def entropy_bits(p: np.ndarray) -> float:
    return float(-sum(x * math.log2(x) for x in p if x > 0))
