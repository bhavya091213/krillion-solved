"""Fact, franchise, association, opinion and lexical rules for prompt_parser.py (regex + word lists)."""

from __future__ import annotations

import re

import pp_lexicon as L

CAP = r"(?:[A-Z0-9][\w'\u2019.&!:-]*|of|the|de|la|le|von|van|in|on|at)"
CAPS = rf"[A-Z0-9][\w'\u2019.&!:-]*(?:\s+{CAP})*"
GEO = {"Africa", "Asia", "Europe", "America", "North America", "South America", "Central America", "Oceania",
       "Antarctica", "Australia", "the US", "US", "USA", "the USA", "United States", "the United States", "UK",
       "the UK", "United Kingdom", "Canada", "England", "Scotland", "Wales", "Ireland", "Japan", "China",
       "India", "France", "Germany", "Italy", "Spain", "Mexico", "Brazil", "Russia", "the Caribbean",
       "the Middle East", "Scandinavia", "the Mediterranean", "the Pacific", "the Atlantic", "the world",
       "the Balkans", "Latin America", "Southeast Asia", "the Arctic", "London", "Paris", "New York",
       "New York State", "New York City", "California", "Texas", "Florida", "Hawaii", "Alaska",
       "the Alps", "the Andes", "the Himalayas", "the Amazon", "the Sahara", "the Northern Hemisphere",
       "the Southern Hemisphere", "the American Midwest", "the Midwest", "New England", "Korea", "Egypt",
       "Greece", "Turkey", "Asia Pacific", "the Philippines", "Indonesia", "Africa's", "Nigeria", "Kenya"}

NOT_DEMONYM = {"Christian", "Muslim", "Hindu", "Olympic", "Catholic", "Gothic", "Classic", "Epic", "Magic",
               "Titanic", "Public", "Music", "Republic", "Electric", "Comic", "Toxic", "Arctic", "Atlantic",
               "Pacific", "Antarctic", "Baltic", "Islamic", "Jurassic", "Hispanic", "Mechanic", "Fantastic",
               "Sonic", "Plastic", "Graphic", "Basic", "Logic", "Panic", "Mosaic", "Organic", "Tropic"}
YEAR = re.compile(r"(?<![\d,.$])(1[0-9]\d\d|20\d\d)s?(?![\d,])")
DECADE = re.compile(r"(?i)\b(?:the\s+)?'?(\d0)s\b|\b(sixties|seventies|eighties|nineties|noughties)\b")
CENTURY = re.compile(r"(?i)\b(\d{1,2}(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|"
                     r"ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
                     r"eighteenth|nineteenth|twentieth|twenty-first)[- ]century\b|\bmillennium\b")
DATEWORD = re.compile(r"(?i)\b(?:before|after|since|until|between|during|prior to|post-|pre-)\s*(?:the\s+)?"
                      r"(?:\d{4}|\d0s|World War|WWI|WWII|the war|the Cold War)")
STATUS = re.compile(rf"(?i)\b(?:{L.STATUS})\b")
NUMBER = re.compile(
    rf"(?i)(?:\b(?:more than|over|at least|fewer than|less than|under|exactly|above|below|at most|up to|"
    rf"higher than|lower than|greater than)\s+(?:a\s+)?(?:US)?\$?{L.NUM}(?:\.\d+)?\s*(?:[a-z%]+)?|"
    rf"\$?\b{L.NUM}\s*\+|\$?\b{L.NUM}(?:\.\d+)?\s*(?:or (?:more|higher|fewer|less|above|over|greater|better))|"
    rf"\$?\b\d[\d,.]*\s*(?:million|billion|thousand|trillion|%|percent|kg|km|mph|feet|ft|meters|metres|"
    rf"miles|pounds|lbs|tons?|tonnes?)\b|\brated\s+\d+(?:\.\d+)?(?:\s+or (?:higher|more|above|better))?|\btop\s+\d+|\b\d[\d,]*\s+most\b|"
    rf"\ba (?:metric )?ton\b|\bmillions?\b|\bbillions?\b)")
NOT_NUMBER_TAIL = re.compile(r"(?i)\s*(?:letters?|syllables?|words?|vowels?|consonants?)\b")
AWARD = re.compile(rf"(?:\b(?:{L.AWARDS})\b|(?i:\bwon\b|\bwinners?\b|\bwinning\b|\bnominated\b|\bnominees?\b|"
                   rf"\bawarded\b|\baward[- ]winning\b|\bchampions?\b|\btitle[- ]holders?\b))")
MEMBER = re.compile(rf"\b(?:{L.BLOCS}|{L.LEAGUES})\b|(?i:\bmember of\b|\bteammates?\b|\bplayed for\b|"
                    rf"\bfamily\b|\bpart of the (?-i:[A-Z])|\bbelonged to\b|\bsigned to\b|\bon an? \w+ team\b)")
EVENT = re.compile(rf"\b(?:{L.EVENTS})\b|(?i:\bhosted\b|\bperformed (?:at|during)\b|\bcompeted in\b)")
PLACE_PREP = re.compile(rf"(?:\b(?:in|from|native to|across|throughout|off the coast of|near|on the "
                        rf"continent of|located in|found in|based in|born in|grown in|made in|set in)\s+)"
                        rf"(?:the\s+)?({CAPS})")
DEMONYM = re.compile(rf"\b([A-Z][a-z]+{L.DEMONYM_SUFFIX}|Thai|Greek|Swiss|French|Dutch|Swedish|Danish|"
                     rf"Polish|Czech|Irish|Welsh|Scottish|British|Spanish|Turkish|Finnish|Iraqi|US|UK|"
                     rf"U\.S\.|Hawaiian|Asian|European|African)\b(?:\s+(\w+))?")
PLACE_LOWER = re.compile(r"(?i)\b(?:in|from|native to) (?:the )?(?:ocean|sea|desert|jungle|rainforest|"
                         r"arctic|tropics|wild|mountains?|savanna|outback|countryside)\b|\b(?:south|north|east|"
                         r"west) of the (?:equator|\w+)\b|\b(?:northern|southern) hemisphere\b|\bMiddle Eastern\b")
APPEARS = re.compile(rf"^(?:movie|film|show|TV show|series|song|album)s?\s+({CAPS})\s+(?:has\s+)?(?:appears?|"
                     rf"appeared|stars?|starred|acted|sings?|sang|played|directed|wrote)\b")
FR_HEAD = re.compile(r"\b(Pok[eé]mon|Jedi|Sith|Muppets?|Disney|Pixar|Marvel|DC|Avengers?|Transformers?|"
                     r"Smurfs?|Simpsons|Hogwarts|Lego|LEGO|Barbie|Nintendo|PlayStation|Xbox|Apple|Google|"
                     r"Microsoft|Minecraft|Fortnite|Mario|Zelda|Sonic|Star Wars|Star Trek|Harry Potter|"
                     r"Batman|Spider-Man|Looney Tunes|Sesame Street|Wii|Roblox|McDonald's|Starbucks|IKEA|Oreo)\b")
COLOUR = re.compile(rf"(?i)\b(?:naturally |usually |typically |mostly )?(?:{L.COLOURS})\b(?! (?:carpet|card|"
                    rf"house|sox|wings|jays|jackets|sea|light district|cross))")
PROPERTY = re.compile(rf"(?i)\b{L.COMPARE}\b|\bweighs?\b|\bshaped like\b|\bmade (?:of|from|with)\b|"
                      rf"\bcan\b|\bcan't\b|\bcannot\b|\bable to\b|\bnaturally\b|\bon the inside\b|"
                      rf"\bbotanically\b|\bnon-[A-Za-z]+\b|\bproduces?\b|\blives? in\b|\bwritten in\b|"
                      rf"\buses? an?\b|\bflag\b|\bspeakers\b|\bpopulation\b|\bwhose\b")
OPINION = re.compile(rf"(?i)\b(?:{L.OPINION_STRONG})\b(?!-)")
POPULAR = re.compile(rf"(?i)\b(?:{L.POPULAR})\b(?!-)")
ASSOC = re.compile(L.ASSOC)
LEXICAL = re.compile(rf"(?i){L.LEXICAL}")
DOMAIN = re.compile(r"(?i)\b(?:a|an)\s+(?:(.{2,30}?)\s+)?(?:term|jargon|lingo)\b(?:\s+(?:used\s+)?(?:in|from|"
                    r"for|on)\s+(?:the\s+)?(.+?))?(?=$|[,(.])")
WORK_HEAD = re.compile(rf"^(?:(?:current|former|classic|famous|popular|released|real|main|recurring|"
                       rf"non-human|human|female|male|animated|original|major|minor)\s+)*({CAPS})\s+"
                       rf"(?:(?:[a-z]+)\s+)?({L.WORK_NOUNS})\b")
WORK_OF = re.compile(rf"\b({L.WORK_NOUNS}|protagonists?|antagonists?|teams?|villains?|characters?|players?|"
                     rf"places?|locations?|parts?|pieces?|terms?)\s+(?:from|in|of|on|within|featured in|"
                     rf"appearing in)\s+(?:the\s+|an?\s+)?({CAPS}(?:(?:,\s*or\s+|,\s*|\s+or\s+|\s+and\s+)(?:the\s+)?{CAPS})*)")
CREATOR = re.compile(rf"(?i:\b(?:by|starring|featuring|directed by|written by|sung by|performed by|"
                     rf"voiced by|released by|made by|developed by|published by|with)\s+)({CAPS})")
CREATOR_HEADS = re.compile(rf"(?i)\b(?:{L.WORK_NOUNS}|movie|film|song|album|book|novel|show)\b")
PERSONISH = re.compile(r"(?i)\b(song|single|album|track|book|novel|movie|film|poem|painting|play)s?\b")


def _franchise(main: str, thing: str, out: list) -> None:
    m = WORK_HEAD.match(re.sub(r"(?i)^(?:the|an?|any)\s+", "", main))
    if m:
        name = m.group(1)
        first = name.split()[0]
        demonym = re.fullmatch(rf"[A-Z][a-z]+{L.DEMONYM_SUFFIX}", first) and len(name.split()) == 1
        if first not in L.NOT_FRANCHISE and not demonym and name not in GEO and not first[0].isdigit():
            typ = "creator" if PERSONISH.search(m.group(2)) and len(name.split()) >= 2 else "franchise"
            out.append({"type": typ, "arg": name})
    for m in WORK_OF.finditer(main):
        name = m.group(2).strip()
        if name in GEO or name.split()[0] in L.NOT_FRANCHISE or re.fullmatch(r"[A-Z]|\d[\d,.]*", name):
            continue
        if m.group(1).startswith(("place", "location", "part", "piece", "term")) and not re.search(
                r"(?i)universe|franchise|series|saga|world|game|movie|film|show", name + main[m.end():m.end() + 12]):
            continue
        names = [n.strip() for n in re.split(r",\s*or\s+|,\s*and\s+|,\s*|\s+or\s+", name) if n.strip()]
        out.append({"type": "franchise", "arg": "|".join(re.sub(r"^the\s+", "", n) for n in names)})
    if m := APPEARS.match(thing + " " + main[len(thing) + 2:]) or APPEARS.search(main):
        out.append({"type": "creator", "arg": m.group(1)})
    if not out and (m := FR_HEAD.search(main)):
        out.append({"type": "franchise", "arg": m.group(1)})
    if CREATOR_HEADS.search(thing):
        for m in CREATOR.finditer(main):
            name = m.group(1).strip()
            if re.search(r"(?i)(?:start|begin|end)s?\s*$|(?:start|begin|end)s? with\s*$", main[:m.start()]):
                continue
            if name.split()[0] not in L.NOT_FRANCHISE and name not in GEO and not re.match(r"\d|(?:January|February|"
                    r"March|April|May|June|July|August|September|October|November|December)\b", name):
                out.append({"type": "creator", "arg": name})


def _place(main: str, thing: str, out: list, taken: str) -> None:
    for m in PLACE_PREP.finditer(main):
        name = m.group(1).strip()
        if name in taken or re.match(r"\d", name) or name.split()[0] in ("IMDb", "Spotify", "Wikipedia"):
            continue
        out.append({"type": "era" if re.search(r"\b(?:Age|Era|Period|Dynasty|War|Revolution)\b", name) else "place",
                    "arg": name})
    for m in DEMONYM.finditer(main):
        nxt = (m.group(2) or "").lower()
        prev = main[:m.start()].split()[-1:] or [""]
        if prev[0][:1].isupper() and prev[0].lower() not in ("a", "an", "the"):
            continue
        if nxt in L.PLACE_HEAD_SKIP or m.group(1) in taken or m.group(1) in NOT_DEMONYM or main[m.end(1):m.end(1) + 1] == "$":
            continue
        before, after = main[max(0, m.start() - 12):m.start()].lower(), main[m.end(1):m.end(1) + 30].lower()
        if re.search(r"speaks?\s*$|spoken\s*$|in\s*$", before) or re.match(
                r"\s+(?:is|as)\s+(?:an?\s+|the\s+)?(?:official|national|main|primary)|\s+(?:language|speakers)", after):
            out.append({"type": "language", "arg": m.group(1)})
            continue
        out.append({"type": "place", "arg": m.group(1), "how": "demonym"})
    if m := PLACE_LOWER.search(main):
        out.append({"type": "place", "arg": m.group(0).lower()})


def _era(main: str, out: list) -> None:
    for m in YEAR.finditer(main):
        out.append({"type": "era", "arg": m.group(0)})
    for m in DECADE.finditer(main):
        out.append({"type": "era", "arg": m.group(0).strip()})
    for pat in (CENTURY, DATEWORD):
        for m in pat.finditer(main):
            out.append({"type": "era", "arg": m.group(0).lower()})
    for m in STATUS.finditer(main):
        out.append({"type": "status", "arg": m.group(0).lower()})


def _numbers(main: str, out: list) -> None:
    for m in NUMBER.finditer(main):
        if NOT_NUMBER_TAIL.match(main, m.end()) or YEAR.fullmatch(m.group(0).strip(" +")):
            continue
        unit = re.search(r"(?i)(followers|subscribers|streams|speakers|votes|people|views|copies|"
                         r"population|grossed|gross|\$|kg|ton|km|feet|meters|mph|rated|imdb|members|"
                         r"medals|titles|goals|points|colou?rs|sides|legs|wheels|strings|players)",
                         main[max(0, m.start() - 25):m.end() + 25])
        out.append({"type": "number", "arg": m.group(0).strip(), "what": unit.group(1).lower() if unit else None})


def fact_rules(main: str, thing: str) -> list[dict]:
    out: list[dict] = []
    _franchise(main, thing, out)
    taken = " ".join(r["arg"] for r in out)
    _place(main, thing, out, taken)
    _era(main, out)
    _numbers(main, out)
    for typ, pat in (("award", AWARD), ("membership", MEMBER), ("event", EVENT), ("popularity", POPULAR)):
        for m in pat.finditer(main):
            out.append({"type": typ, "arg": m.group(0)})
    if m := COLOUR.search(main):
        if not re.search(r"(?i)\b(?:shade|colou?r|hue|tint) of\b|\bwine\b|\bbelt\b", main):
            out.append({"type": "property", "arg": m.group(0).lower(), "what": "colour"})
    for m in PROPERTY.finditer(main):
        out.append({"type": "property", "arg": m.group(0).lower()})
    return out


def soft_rules(main: str, thing: str) -> list[dict]:
    """Association, opinion, lexical and domain rules."""
    out = []
    vague = re.match(r"(?i)(something|someone|anything|thing)s?\b", thing)
    for m in ASSOC.finditer(main):
        w = m.group(0).lower()
        if w.startswith("used") and not vague:
            continue
        if w.startswith(("at a", "at an", "on a", "on an")) and not vague and not re.search(
                r"(?i)\byou|\bpeople|found|kept|stuck|seen|sold", main):
            continue
        out.append({"type": "association", "arg": w})
    if vague and not any(r["type"] == "association" for r in out):
        out.append({"type": "association", "arg": thing.split()[0].lower()})
    for m in OPINION.finditer(main):
        out.append({"type": "opinion", "arg": m.group(0).lower()})
    for m in LEXICAL.finditer(main):
        out.append({"type": "lexical", "arg": m.group(0).lower()})
    if m := DOMAIN.search(main):
        out.append({"type": "domain", "arg": (m.group(2) or m.group(1) or "").strip()})
    return out
