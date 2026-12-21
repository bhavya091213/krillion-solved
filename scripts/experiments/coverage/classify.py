"""Point 2/3: heuristic classes for rare / deepcut / krillion answers the pool misses
(levels 0 and 4 of coverage.py, i.e. not matched even after norm + plural), plus extra
cheap matchers (no-space key, sorted-token key, one-word trim) to bound what better
matching could still recover. Writes misses_classified.jsonl, classes.json and a
prompt-stratified hand-reading sample (hand_sample.tsv, 50 per tier).
Run after coverage.py.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from wordfreq import zipf_frequency

from cov_common import prompt_words, OUT, TIER_NAMES, dev_prompts, norm_key, pool_strings, prompt_group

TIERS = {3: "rare", 4: "deepcut", 5: "krillion"}
_DIGIT = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")
_FUNC = frozenset("of the and a an in on for to with from by at or de la".split())
_OTHER_LANGS = ("es", "fr", "de", "it", "pt", "nl")


def build_keys():
    nospace, sorted_tok, norms = set(), set(), set()
    for s in pool_strings():
        k = norm_key(s)
        norms.add(k)
        nospace.add(k.replace(" ", ""))
        sorted_tok.add(" ".join(sorted(k.split())))
    return norms, nospace, sorted_tok


def zipf(w: str) -> float:
    return zipf_frequency(w, "en")


def classify(ans: str, level: int, group: str, pwords: frozenset, keys) -> str:
    norms, nospace, sorted_tok = keys
    k = norm_key(ans)
    toks = k.split()
    if not k:
        return "symbol / empty after normalising"
    if k.replace(" ", "") in nospace or " ".join(sorted(toks)) in sorted_tok:
        return "variant: spacing / word order"
    if level == 4:
        return "in English Wikipedia, below floor or junk-filtered"
    if _DIGIT.search(ans) and len(_LETTER.findall(ans)) <= 3:
        return "number / date / code"
    last = toks[-1]
    if len(toks) > 1 and (last in pwords or last.rstrip("s") in pwords):
        return "modifier + the prompt's own noun (e.g. 'X bag')"
    if len(toks) > 2 and (" ".join(toks[1:]) in norms or " ".join(toks[:-1]) in norms):
        return "variant: multi-word pool title plus/minus a word"
    if group == "wordplay / letter pattern":
        return "wordplay-prompt answer"
    if any(ord(c) > 127 for c in ans) and not ans.isascii():
        return "foreign / non-ASCII"
    if len(toks) == 1:
        w = toks[0]
        if zipf(w) >= 2.5:
            return "dictionary word (single)"
        for suf in ("ing", "ed", "er", "ers", "ly", "ness"):
            if w.endswith(suf) and len(w) > len(suf) + 2 and w[: -len(suf)] in norms:
                return "inflected / derived form"
        if max(zipf_frequency(w, lg) for lg in _OTHER_LANGS) >= 2.5:
            return "foreign word"
        return "rare single token (name / coinage)"
    content = [t for t in toks if t not in _FUNC]
    lower_words = [w for w in ans.split()[1:] if w[:1].islower() and w.lower() not in _FUNC]
    if len(toks) >= 4 and lower_words:
        return "descriptive phrase (4+ words)"
    if lower_words and all(zipf(t) >= 2.5 for t in content):
        return "common-word phrase (generic compound)"
    return "proper-name-shaped (person/place/work/brand/character)"


def main() -> None:
    prompts = {p["id"]: p for p in dev_prompts()}
    keys = build_keys()
    print("keys built", flush=True)
    rows = []
    with open(OUT / "levels.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            p = prompts[r["id"]]
            g = prompt_group(p["text"])
            for a, t, lv in zip(p["answers"], p["tiers"], r["levels"]):
                if t in TIERS and lv in (0, 4):
                    rows.append({"id": p["id"], "tier": t, "answer": a, "level": lv, "group": g})
    print(f"misses: {Counter(TIERS[r['tier']] for r in rows)}", flush=True)
    cache = {}
    pw = {i: prompt_words(p['text']) for i, p in prompts.items()}
    for r in rows:
        key = (r["answer"], r["level"], r["id"])
        if key not in cache:
            cache[key] = classify(r["answer"], r["level"], r["group"], pw[r["id"]], keys)
        r["cls"] = cache[key]
    with open(OUT / "misses_classified.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    res = {}
    for t, name in TIERS.items():
        sub = [r for r in rows if r["tier"] == t]
        per_prompt = Counter(r["id"] for r in sub)
        micro = Counter(r["cls"] for r in sub)
        macro = defaultdict(float)
        for r in sub:
            macro[r["cls"]] += 1 / per_prompt[r["id"]]
        n, m = len(sub), len(per_prompt)
        res[name] = {"n_miss": n, "n_prompts": m,
                     "micro": {c: v / n for c, v in micro.most_common()},
                     "macro": {c: macro[c] / m for c in sorted(macro, key=lambda c: -macro[c])}}
        print(f"\n== {name}: {n} misses in {m} prompts (micro / prompt-macro)")
        for c in res[name]["macro"]:
            print(f"  {c:58s} {res[name]['micro'].get(c, 0):6.1%} {res[name]['macro'][c]:6.1%}")
    (OUT / "classes.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    rng = random.Random(7)
    with open(OUT / "hand_sample.tsv", "w", encoding="utf-8") as fh:
        fh.write("tier\tcls\tprompt\tanswer\n")
        for t, name in TIERS.items():
            by_prompt = defaultdict(list)
            for r in rows:
                if r["tier"] == t:
                    by_prompt[r["id"]].append(r)
            for pid in rng.sample(sorted(by_prompt), min(50, len(by_prompt))):
                r = rng.choice(by_prompt[pid])
                fh.write(f"{name}\t{r['cls']}\t{prompts[pid]['text'][:70]}\t{r['answer']}\n")


if __name__ == "__main__":
    main()
