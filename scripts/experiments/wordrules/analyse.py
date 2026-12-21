"""How literally does the game apply each spelling / sound rule? (dev prompts only)

For every dev prompt with a parsed rule: share of accepted answers (and of deep-cut-or-better answers)
passing the rule under the default checker and under alternative semantics.

    python scripts/experiments/wordrules/analyse.py  -> data/experiments/wordrules/analyse.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rules as R  # noqa: E402
import phon  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
OUT = ROOT / "data" / "experiments" / "wordrules"
KW = re.compile(r"(?i)letter|start|begin|end(s|ing)? (with|in)|contain|rhym|syllab|palindrom|double|spell|"
                r"vowel|consonant|anagram|without|silent|one[- ]word|single[- ]word|sound")


def dev_rows():
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    dev = {p for f in split["dev_folds"] for p in f}
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        return [r for r in map(json.loads, h) if r["id"] in dev]


def variants(rule: R.Rule):
    """Alternative checkers: name -> fn(term) -> bool."""
    k, v = rule.kind, rule.values
    raw = lambda t: re.sub(r"[^a-z0-9 ]", "", R.fold(t))
    out = {}
    if k == "start":
        out["first word only"] = lambda t: any(R._starts(R.letters(R.words(R.fold(t))[0]) if R.words(R.fold(t)) else "", x) for x in v)
        out["any word"] = lambda t: any(R._starts(R.letters(w), x) for w in R.words(R.fold(t)) for x in v)
        out["the kept"] = lambda t: any(R._starts(R.letters(re.sub(r"[^a-z ]", "", t.lower())), x) for x in v)
    if k == "end":
        out["whole string only"] = lambda t: any(R.letters(R.fold(t)).endswith(x) if x not in ("vowel", "consonant")
                                                 else (R.letters(R.fold(t))[-1:] in R.VOWELS) == (x == "vowel") for x in v)
    if k in ("contain", "contain_all"):
        f = any if k == "contain" else all
        out["within one word"] = lambda t: f(any(x in R.letters(w) for w in R.words(R.fold(t))) for x in v)
    if k == "exclude":
        out["first word only"] = lambda t: not any(x in R.letters(R.words(R.fold(t))[0]) for x in v) if R.words(R.fold(t)) else False
    if k == "length":
        out["spaces count"] = lambda t: R._cmp(len(raw(t)), rule.op, rule.n)
        out["first word"] = lambda t: R._cmp(len(R.letters((R.words(R.fold(t)) or [""])[0])), rule.op, rule.n)
    if k == "one_word":
        out["hyphen splits"] = lambda t: len(re.split(r"[ -]+", R.fold(t))) == 1
    if k == "syllables":
        out["first pronunciation"] = lambda t: _syll_first(R.fold(t)) == rule.n
        out["cmu-known only (share known)"] = lambda t: all(phon.known(w) for w in R.words(R.fold(t)))
    return out


def _syll_first(s):
    n = 0
    for w in R.words(s):
        p = phon.phones(w)
        n += sum(x[-1].isdigit() for x in p[0]) if p else phon._guess_syll(w)
    return n


def main() -> None:
    rows = dev_rows()
    by_kind = defaultdict(lambda: dict(prompts=0, acc=0, ok=0, deep=0, deep_ok=0, var=defaultdict(int), low=[]))
    n_rule, unparsed = 0, []
    per_prompt = {}
    for r in rows:
        rules = R.parse_rules(r["text"])
        if not rules:
            if KW.search(r["text"]):
                unparsed.append(r["text"])
            continue
        n_rule += 1
        per_prompt[r["id"]] = [x.describe() for x in rules]
        for rule in rules:
            b = by_kind[rule.kind]
            b["prompts"] += 1
            ok = [R.satisfies(a, rule) for a in r["answers"]]
            deep = [t >= 4 for t in r["tiers"]]
            b["acc"] += len(ok)
            b["ok"] += sum(ok)
            b["deep"] += sum(deep)
            b["deep_ok"] += sum(o for o, d in zip(ok, deep) if d)
            for name, fn in variants(rule).items():
                b["var"][name] += sum(bool(fn(a)) for a in r["answers"])
            share = sum(ok) / max(len(ok), 1)
            fails = [a for a, o in zip(r["answers"], ok) if not o][:4]
            b["low"].append((round(share, 3), r["text"], rule.describe(), fails))
    print(f"dev prompts {len(rows)}; with a rule {n_rule}")
    summary = {}
    for k, b in sorted(by_kind.items(), key=lambda kv: -kv[1]["prompts"]):
        var = {n: round(c / max(b["acc"], 1), 4) for n, c in b["var"].items()}
        summary[k] = dict(prompts=b["prompts"], answers=b["acc"], share=round(b["ok"] / max(b["acc"], 1), 4),
                          deep_share=round(b["deep_ok"] / max(b["deep"], 1), 4), variants=var)
        print(f"{k:13s} prompts {b['prompts']:3d} answers {b['acc']:6d} pass {summary[k]['share']:.3f} "
              f"deep+ pass {summary[k]['deep_share']:.3f} {var}")
        for low in sorted(b["low"])[:3]:
            print("     ", low)
    print(f"\nkeyword prompts without a rule: {len(unparsed)}")
    for t in unparsed:
        print("   ", t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analyse.json").write_text(json.dumps(dict(n_dev=len(rows), n_rule=n_rule, kinds=summary,
                                                      per_prompt=per_prompt, unparsed=unparsed), indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
