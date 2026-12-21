"""Hand-written patterns that label dev prompts as opinion / property / association sub-types.

Sub-types (first match wins, in this order):
  b  evaluative or popularity-defined works / people ("overrated film", "top-25 anime by MAL popularity",
     "a YouTuber with more than 10 million subscribers")
  d  abstract or behavioural (habits, chores, traditions, ways to do something, gestures, feelings)
  c  everyday association / situational ("something found in a bathroom", "a snack people buy at ...")
  a  subjective or perceptual property + class ("a gray animal", "a classic prank", "something sold in a tube")
  e  other soft prompts: lexical synonyms ("a word that means cold", "another word for the toilet")
  f  fact-style (everything else)

    python scripts/experiments/opinion/classify.py   -> data/experiments/opinion/labels.json
No language models; regexes only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "opinion"

NAMES = {"a": "subjective/perceptual property + class", "b": "evaluative / popularity-defined works or people",
         "c": "everyday association / situational", "d": "abstract / behavioural", "e": "lexical synonym",
         "f": "fact-style"}

# letter / spelling rules make a prompt a rule prompt; they never turn it into an opinion prompt
LETTER = re.compile(r"\b(starts? with|begins? with|ends? (in|with)|letters?|vowel|syllable|silent [a-z]\b|"
                    r"has an? [a-z] in its name|-ish|-ian|-an\b)", re.I)

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("b", re.compile(r"\b(overrated|underrated|over-rated|under-rated|best|worst|favou?rite|most popular|"
                     r"top[- ]\d+\b(?! mph)|popularity|\d[\d,.]*\s*(k|m|million|billion)?\+?\s*(ratings|votes|followers|"
                     r"subscribers|monthly listeners|downloads)|guilty pleasure|beloved|iconic|cult classic|"
                     r"overhyped|underappreciated|grossed|earned over)\b(?! picture)", re.I)),
    ("d", re.compile(r"\b(habit|chore|reason|excuse|tradition|prank|gesture|facial expression|"
                     r"term of endearment|ways? (to|people|a person)|a person can feel|feel,|emotion|"
                     r"problem|offen[cs]e|command people|activity|celebration|ceremony|pet peeve|"
                     r"people pretend|bad at|good at|annoy\w*|interjection|exclamation|"
                     r"(things?|something) (you|people) (do|say)\b)", re.I)),
    ("c", re.compile(r"(^something (found|in|at|on|stuck|people|you|your|a |associated)|"
                     r"\byou'?d (find|see)\b|\bfound in\b(?! (earth|space))|\byou might find\b|\byou (pack|bring|take)\b|"
                     r"\bpeople (keep|put|buy|teach|call|take|use)\b|\bserved at\b|\bat (a|an|the) "
                     r"(restaurant|school|airport|party|wedding|kids|bar|pub|fair|carnival|movie|hair salon|gym|"
                     r"courtroom|construction|playground|summer camp)|\bin (a|an|the) (courtroom|kitchen|bathroom|"
                     r"office|classroom|toolbox|first aid kit|hotel)|\bfor a new baby\b|\bcafeteria\b|"
                     r"\b(Halloween|Christmas|Thanksgiving|birthday|wedding|camping|summer camp|school) "
                     r"(decoration|tradition|food|dish|gear|activity|supply|event|club|party)|"
                     r"\b(a cowboy|a storybook witch)\b|\bat a kids\b|\bcamping gear\b)", re.I)),
    ("e", re.compile(r"\b(a word (that means|meaning|for)|another (english )?word for|slang (word|term) for|"
                     r"synonym)\b", re.I)),
    ("a", re.compile(r"\b(scary|creepy|cute|ugly|beautiful|gross|smelly|stinky|loud|noisy|spicy|sweet|"
                     r"comfort|cozy|luxury|luxurious|fancy|cheap|expensive|healthy|unhealthy|weird|strange|"
                     r"funny|romantic|boring|dangerous|fun|cool|classic|nostalgic|childhood|retro|trendy|"
                     r"gray|grey|green|blue|pink|red|yellow|white|black|orange|purple|golden|naturally|"
                     r"known for|shaped like|bigger than|smaller than|sold (as|in)|that (has|uses|comes)|"
                     r"with (wheels|a hole|a filling|a spinning blade|physical pages|stripes|a shell|"
                     r"horns|tusks|a core)|you (shake|light|drink out|ride|empty|can measure|can see)|"
                     r"designed for protection|used to (block|grip|hit|sweeten|tell time|magnify)|"
                     r"made to blow|that is designed|deep[- ]fried|\bhot drink|frozen dessert|"
                     r"prized for|that can (fly|run|regrow|grow)|that (stings|sprays|hibernates|feeds)|"
                     r"filled with air|typically made of|has a needle|uses steam|has a saddle)\b")),
]

# fact markers that override a soft match (named works, numeric facts, official lists)
FACT_OVERRIDE = re.compile(r"\b(Pokémon|Minecraft|Mario|Oscar|Olympic|NBA|Spotify|IMDb|MAL|MyAnimeList|"
                           r"Tranco|Instagram followers|Fortune 500|world champion|Premier League|"
                           r"national flag|constellation|official|must be|species|breed)\b", re.I)
# factual-property phrasings that the colour / "that has" patterns would otherwise catch
A_EXCLUDE = re.compile(r"(has been|that has (won|hosted|sold|reached|performed|ever|part|territories|a vaccine|"
                       r"a goalkeeper|an emoji|a book)|\bflag|logo|by area|uses the dollar|built into|preinstalled|"
                       r"starring|character|country|shade of|sold (at least|over)|caramel|than earth|writing system)", re.I)
FACT_OK_FOR = {"b"}  # popularity-defined prompts mention IMDb / Spotify / MAL by design


def label(text: str) -> str:
    body = re.sub(r"^name\s+", "", text.strip(), flags=re.I)
    body = re.sub(r"\(.*?\)", "", body)  # parenthetical clarifications are rules, not the class
    for sub, pat in PATTERNS:
        if pat.search(body):
            if sub not in FACT_OK_FOR and FACT_OVERRIDE.search(body):
                continue
            if sub == "a" and (LETTER.search(body) or A_EXCLUDE.search(body)):
                continue
            return sub
    return "f"


def dev_rows() -> list[dict]:
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    dev = {p for f in split["dev_folds"] for p in f}
    test = set(split["test"])
    out = []
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["id"] in dev and r["id"] not in test:
                out.append(r)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = dev_rows()
    labels = {r["id"]: label(r["text"]) for r in rows}
    (OUT / "labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")
    from collections import Counter
    cnt = Counter(labels.values())
    n = len(labels)
    for k in "abcdef":
        print(f"{k} {NAMES[k]:48s} {cnt[k]:5d} {cnt[k] / n:6.1%}")
    print(n, "dev prompts")


if __name__ == "__main__":
    main()
