"""Executor: run an fx_parse query against the fact index (fx_index.FX). No language model of any kind.

    eng = Engine(FX.load())
    res = eng.run(parse_fact(text))  # -> Result(rows, rank, why) or None when a name / class cannot be resolved

Modelling quirks handled: continent = FIRST P30 value (preferred rank first; transcontinental countries count once),
Oceania variants (Q538 Insular Oceania, Q3960 Australia continent -> Q55643), Central America / Caribbean
-> North America, Eurasia -> Europe + Asia; regions without a P30 value (Latin America, Middle East, Scandinavia)
via a hand list of member countries; deprecated statements are already dropped by the extractor; "country"
means not dissolved (no P576) unless the prompt asks for former ones.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

import fx_parse
from fx_index import FX, norm_key, plural_variants
from fx_parse import CLASSES, DATA

COUNTRY, SOVEREIGN, HUMAN = 6256, 3624078, 5
CONTINENTS = {int(k): v for k, v in DATA["continents"].items()}
ALIAS = {int(k): v for k, v in DATA["continent_alias"].items()}
KNOWN = {k: v for k, v in DATA["known_qids"].items() if not k.startswith("_")}
REGION_MEMBERS = {int(k): v for k, v in DATA["region_members"].items()}
ORG_MEMBERS = {k: v for k, v in DATA.get("org_members", {}).items() if not k.startswith("_")}
CASE_MIN_SITELINKS = 20  # case restoration: ignore obscure items whose label happens to equal a common word
KIND_MIN_ROWS = 15  # a resolved kind (fx_parse KINDS) with fewer rows is too thin to be a useful lookup
KIND_MAX_ROWS = 1_500  # ... and one with more is too generic (dev: precision 0.11 -> 0.24 against 20,000)
TAXON = 16521
KIND_MAX_NODES = 60_000  # P279 closure size at which a candidate class counts as too generic


@dataclass
class Result:
    rows: np.ndarray                      # result rows, most sitelinks first
    rank: dict = field(default_factory=dict)  # row -> rank within its group (ranking prompts)
    base: np.ndarray | None = None        # class rows before the filters (for fact_filter "fail")
    filters: list = field(default_factory=list)  # resolved filters: (kind, payload)
    closed: bool = False                  # the query defines the answer set exactly (small and complete)
    info: dict = field(default_factory=dict)  # pattern, v2 sub-patterns, n_terms, completeness hints


def kinds_enabled() -> bool:
    """Dynamic kind lookup (fx_parse._dyn_class) is opt-in: KRILLION_FACT_KINDS=1."""
    return os.environ.get("KRILLION_FACT_KINDS", "0").strip() == "1"


class Engine:
    def __init__(self, fx: FX):
        self.fx = fx
        self._cls: dict[str, np.ndarray] = {}
        self._countries: np.ndarray | None = None
        self._first30: np.ndarray | None = None
        self._first17: np.ndarray | None = None
        self._org_rows: dict[str, np.ndarray] = {}
        self._case: dict[str, str | None] = {}
        self._kinds: dict[str, list[int] | None] = {}
        fx_parse.set_namer(self.case_name)  # lowercase hand-typed prompts: restore names from the labels
        # kinds outside the hand class table, by Wikidata class label: changes the engine output of ~118 dev
        # prompts, so it stays off (KRILLION_FACT_KINDS=1 turns it on) until points6 is refitted and measured
        fx_parse.set_kinder(self.kind_qids if kinds_enabled() else None)

    # ------------------------------------------------------------------ classes
    def class_rows(self, cls: str) -> np.ndarray:
        if cls not in self._cls:
            fx, d = self.fx, fx_parse.class_def(cls)
            if "occ" in d:
                occ = fx.descendants(d["occ"])
                rows = np.intersect1d(fx.p["P31"].rows_with([HUMAN]), fx.p["P106"].rows_with(occ))
            elif d.get("p31") == [HUMAN]:
                rows = fx.p["P31"].rows_with([HUMAN])
            else:
                cl = fx.descendants(d["p31"])
                rows = fx.p["P31"].rows_with(cl)
                if d.get("sub"):
                    rows = np.union1d(rows, fx.rows_of(cl - set(d["p31"])))
            if d.get("current"):
                rows = rows[np.isnan(fx.num["P576"][rows])]
            self._cls[cls] = rows
        return self._cls[cls]

    def kind_qids(self, phrase: str) -> list[int] | None:
        """The Wikidata class a kind phrase names ("noodle dish", "martial art"), for fx_parse; None if unsure.

        Candidates: items whose label / alias / enwiki key is the phrase (or a singular / plural of it) and that
        have a P279 parent (a class, not a film or band named like the phrase) and are not taxa; a match on an
        alias only counts when the label keeps the phrase's head noun. Size = instances of its P279 closure plus
        its subclasses. Choice: exact label match first, then the largest class. Refused when the
        chosen class has fewer than KIND_MIN_ROWS rows (too thin to be useful) or more than KIND_MAX_ROWS
        (too generic: "object", "product")."""
        k = norm_key(phrase)
        if k not in self._kinds:
            self._kinds[k] = self._resolve_kind(k)
        return self._kinds[k]

    def _resolve_kind(self, k: str) -> list[int] | None:
        fx = self.fx
        keys = [k] + plural_variants(k)
        hits = fx.lookup(keys)
        best = None
        heads = {k.rpartition(" ")[2]} | {v.rpartition(" ")[2] for v in plural_variants(k)}
        for r in fx.rows_of(sorted({q for v in keys for q in hits.get(v, ())})).tolist():
            if not len(fx.p["P279"].of(r)) or TAXON in fx.p["P31"].of(r).tolist():
                continue  # not a class, or a taxon (its species hang off P171, not P279 / P31)
            lab = norm_key(re.sub(r"\s*\([^()]*\)\s*$", "", fx.labels[r] or ""))
            exact = lab in keys or k in plural_variants(lab)
            if not exact and not heads & set(lab.split()):
                continue  # an alias match must keep the head noun ("amphibian" is no amphibious aircraft)
            q = int(fx.qid[r])
            d = fx.descendants([q], max_nodes=KIND_MAX_NODES)
            if len(d) >= KIND_MAX_NODES:
                n = KIND_MAX_ROWS + 1
            else:
                n = len(np.union1d(fx.p["P31"].rows_with(d), fx.rows_of(d - {q})))
            if n >= KIND_MIN_ROWS and (best is None or (exact, n) > best[:2]):
                best = (exact, n, q)
        if best is None or best[1] > KIND_MAX_ROWS:
            return None
        return [best[2]]

    def countries(self) -> np.ndarray:
        """Current countries (P31 under Q6256 country, no P576)."""
        if self._countries is None:
            self._countries = self.class_rows("country")
        return self._countries

    def first30(self) -> np.ndarray:
        """First continent per row (aliased), else the first continent of its first country; -1 if none."""
        if self._first30 is None:
            fx = self.fx
            f = fx.p["P30"].first()
            f = _alias(f)
            c17 = fx.p["P17"].first()
            crow = np.full(len(c17), -1, np.int64)
            has = c17 >= 0
            r = fx.rows_of(c17[has])
            # rows_of drops missing qids; map back per value
            lut = dict(zip(fx.qid[r].tolist(), f[r].tolist()))
            crow[has] = [lut.get(int(q), -1) for q in c17[has]]
            self._first30 = np.where(f >= 0, f, crow)
        return self._first30

    # ------------------------------------------------------------------ names
    def _usage(self, row: int, props: list[str]) -> int:
        q = int(self.fx.qid[row])
        return sum(len(self.fx.p[p].rows_with([q])) for p in props)

    def entity(self, name: str, props: list[str], human: bool = False, k: int = 12) -> int | None:
        """The item named name that is most used as a value of props (ties: sitelinks)."""
        fx = self.fx
        nk = " ".join(re.sub(r"[^a-z0-9 ]+", " ", name.lower().replace(".", "")).split())
        if nk in KNOWN:
            return int(KNOWN[nk])
        rows = fx.by_name(name)[:k]
        if human:
            hum = set(fx.p["P31"].rows_with([HUMAN]).tolist()) if rows else set()
            rows = [r for r in rows if r in hum]
        best = max(((self._usage(r, props), int(fx.sitelinks[r]), r) for r in rows), default=None)
        return None if best is None or best[0] == 0 else int(fx.qid[best[2]])

    def case_name(self, phrase: str) -> str | None:
        """Cased form of a lowercase phrase when the most-linked item named so has a capitalised label
        ("nato" -> "NATO", "turkey" -> "Turkey": the country outranks the bird); None for common nouns
        (the top item's label is lowercase) and for obscure items."""
        k = norm_key(phrase)
        if k not in self._case:
            fx, out = self.fx, None
            rows = fx.by_name(phrase)[:1]
            if rows and int(fx.sitelinks[rows[0]]) >= CASE_MIN_SITELINKS:
                lab = re.sub(r"\s*\([^()]*\)\s*$", "", fx.labels[rows[0]] or fx.enwiki[rows[0]] or "")
                if lab and lab != lab.lower():
                    out = lab if norm_key(lab) == k else fx_parse.title_name(phrase)
            self._case[k] = out
        return self._case[k]

    def org_member_rows(self, name: str) -> np.ndarray | None:
        """Rows of the current member countries of an organisation in fx_data org_members (None if not listed)."""
        if name not in ORG_MEMBERS:
            return None
        if name not in self._org_rows:
            qids = [self.place(n) for n in ORG_MEMBERS[name]]
            self._org_rows[name] = np.unique(self.fx.rows_of([q for q in qids if q is not None]))
        return self._org_rows[name]

    def place(self, name: str) -> int | None:
        k = re.sub(r"[^a-z0-9 ]+", " ", name.lower().replace(".", ""))
        k = " ".join(k.split())
        if k in DATA["places"]:
            return int(DATA["places"][k])
        fx = self.fx
        cset = set(self.countries().tolist())
        for r in fx.by_name(name)[:12]:
            if r in cset or len(fx.p["P17"].of(r)) or len(fx.p["P30"].of(r)):
                return int(fx.qid[r])
        return None

    def _is_country(self, qid: int) -> bool:
        r = self.fx.row(qid)
        return r is not None and bool(np.isin(r, self.countries()))

    # ------------------------------------------------------------------ filters
    def _country_set(self, qid: int) -> set[int] | None:
        """QIDs of countries in a continent or region; None when qid is neither."""
        if qid in REGION_MEMBERS:
            out = set()
            for n in REGION_MEMBERS[qid]:
                q = self.place(n)
                if q:
                    out.add(q)
            return out
        if qid in CONTINENTS:
            cs = self.countries()
            ok = np.isin(self.first30()[cs], CONTINENTS[qid])
            return set(self.fx.qid[cs[ok]].tolist())
        return None

    def f_place(self, rows: np.ndarray, qid: int, mode: str) -> np.ndarray:
        fx = self.fx
        props = ["P495", "P27", "P17"] if mode == "from" else ["P17"]
        cset = self._country_set(qid)
        if cset is not None and mode == "in" and qid in CONTINENTS:
            ok = np.isin(self.first30()[rows], CONTINENTS[qid])
            return rows[ok]
        if cset is not None:
            hit = np.unique(np.concatenate([fx.p[p].rows_with(cset) for p in props]))
            if mode == "in":
                hit = np.union1d(hit, fx.rows_of(cset))
            return np.intersect1d(rows, hit)
        hit = np.unique(np.concatenate([fx.p[p].rows_with([qid]) for p in props]))
        if mode == "in":
            r = fx.row(qid)
            is_country = r is not None and r in set(self.countries().tolist())
            inside = fx.descendants([qid], "P131", max_nodes=50_000) if not is_country else {qid}
            hit = np.union1d(hit, fx.p["P131"].rows_with(inside))
            if is_country:
                hit = np.union1d(hit, fx.p["P131"].rows_with([qid]))
        return np.intersect1d(rows, hit)

    def f_rank(self, rows: np.ndarray, prop: str, n: int, group: str | None) -> tuple[np.ndarray, dict]:
        x = self.fx.num[prop][rows]
        rows, x = rows[~np.isnan(x)], x[~np.isnan(x)]
        if group == "P30":
            g = self.first30()[rows]
        elif group == "P17":
            g = self.fx.p["P17"].first()[rows]
        else:
            g = np.zeros(len(rows), np.int64)
        keep, rank = [], {}
        for gv in np.unique(g[g >= 0]):
            idx = np.flatnonzero(g == gv)
            idx = idx[np.argsort(-x[idx], kind="stable")][:n]
            for i, j in enumerate(idx):
                keep.append(rows[j])
                rank[int(rows[j])] = i + 1
        return np.array(sorted(keep), np.int64), rank

    def _value(self, name: str, prop: str) -> float | None:
        q = self.place(name)
        r = None if q is None else self.fx.row(q)
        v = None if r is None else self.fx.num[prop][r]
        return None if v is None or np.isnan(v) else float(v)

    # ------------------------------------------------------------------ run
    def base_rows(self, q: dict) -> np.ndarray | None:
        kinds = {f["k"] for f in q["filters"]}
        if "capital" in kinds:
            return self.class_rows("sovereign state")
        if "position" in kinds:
            return None
        if q["cls"] is None and kinds == {"award"}:
            return self.award_rows(q["filters"][0]["name"])
        rows = self.class_rows(q["cls"])
        if q["cls"] in ("country", "nation") and "rank" in kinds:
            rows = self.class_rows("sovereign state")
        return rows

    def run(self, q: dict | None) -> Result | None:
        if q is None:
            return None
        fx = self.fx
        if any(f["k"] == "position" for f in q["filters"]):
            return self._finish(q, self._positions(q))
        if q["filters"] and q["filters"][0]["k"] in ("members", "parts"):
            return self._finish(q, self._group_parts(q["filters"][0]))
        return self._finish(q, self._run(q))

    def _run(self, q: dict) -> Result | None:
        fx = self.fx
        base = self.base_rows(q)
        if base is None or not len(base):
            return None
        rows, rank, done = base, {}, []
        for f in sorted(q["filters"], key=lambda f: f["k"] == "rank"):
            k = f["k"]
            if k == "place":
                qid = f.get("qid") or (self.demonym_place(f["demonym"]) if f.get("demonym") else self.place(f["name"]))
                if qid is None:
                    return None
                rows = self.f_place(rows, int(qid), f["mode"])
                f = {**f, "qid": int(qid), "coarse": int(qid) in CONTINENTS or int(qid) in REGION_MEMBERS
                     or self._is_country(int(qid))}
            elif k == "rel" and f.get("props") == ["P463"] and f.get("name") in ORG_MEMBERS:
                hit = self.org_member_rows(f["name"])  # membership table (see fx_data org_members)
                rows = np.intersect1d(rows, hit)
                f = {**f, "table": True, "qids": [int(x) for x in fx.qid[hit]]}
            elif k == "rel":
                props = f["props"]
                if not all(p in fx.p for p in props):
                    return None  # a v2 property on a v1 table
                if f.get("qids"):
                    ents = [int(x) for x in f["qids"]]
                elif f.get("names"):
                    ents = [self.place(n) if f.get("place") else self.entity(n, props) for n in f["names"]]
                    if any(e is None for e in ents):
                        return None
                else:
                    ent = self.entity(f["name"], props, f.get("human", False))
                    if ent is None and f.get("alt"):
                        ent = self.entity(f["alt"], props)
                    if ent is None and f.get("or_props") and all(p in fx.p for p in f["or_props"]):
                        props = f["or_props"]  # "a Pixar film": the production company
                        ent = self.entity(f["name"], props)
                        f = {**f, "props": props, "v2": f.get("v2_alt")}
                    if ent is None:
                        return None
                    ents = [ent]
                if f.get("first"):  # current value only: preferred-rank values come first (P1622 driving side)
                    hit = np.unique(np.concatenate([np.flatnonzero(np.isin(fx.p[p].first(), ents)) for p in props]))
                else:
                    hit = np.unique(np.concatenate([fx.p[p].rows_with(ents) for p in props]))
                if "P47" in props:  # symmetric: also the named country's own P47 values
                    own = [v for e in ents if fx.row(e) is not None for v in fx.p["P47"].of(fx.row(e)).tolist()]
                    hit = np.union1d(hit, fx.rows_of(own))
                rows = np.intersect1d(rows, hit)
                f = {**f, "qid": ents[0], "qids": ents}
            elif k in ("count", "currency", "award"):
                rows = self._v2_filter(rows, f)
                if rows is None:
                    return None
                if k == "award" and getattr(self, "_award_family", 0) == 1 and q.get("cls"):
                    f = {**f, "closed": True}  # one specific award (no subclasses / instances): an exact list
            elif k == "num":
                x = fx.num[f["prop"]][rows]
                with np.errstate(invalid="ignore"):
                    rows = rows[(x > f["value"]) if f["op"] == ">" else (x < f["value"])]
            elif k == "num_ref":
                v = self._value(f["name"], f["prop"])
                if v is None:
                    return None
                x = fx.num[f["prop"]][rows]
                with np.errstate(invalid="ignore"):
                    rows = rows[(x > v) if f["op"] == ">" else (x < v)]
                f = {**f, "value": v}
            elif k == "time":
                m = np.zeros(len(rows), bool)
                for p in f["props"]:
                    y = fx.num[p][rows]
                    with np.errstate(invalid="ignore"):
                        m |= (y >= f["lo"]) & (y <= f["hi"])
                rows = rows[m]
            elif k == "status":
                has = ~np.isnan(fx.num[f["prop"]][rows])
                rows = rows[has if f["present"] else ~has]
            elif k == "rank":
                rows, rank = self.f_rank(rows, f["prop"], f["n"], f.get("group"))
            elif k == "capital":
                continue
            else:
                return None
            done.append(f)
        if any(f["k"] == "capital" for f in q["filters"]):
            caps = fx.p["P36"].vals[np.isin(fx.p["P36"].rows(), rows)]
            rows = np.unique(fx.rows_of(caps))
            base = np.unique(fx.rows_of(fx.p["P36"].vals[np.isin(fx.p["P36"].rows(), base)]))
        rows = rows[np.argsort(-fx.sitelinks[rows], kind="stable")]
        return Result(rows=rows, rank=rank, base=base, filters=done)

    def _positions(self, q: dict) -> Result | None:
        fx = self.fx
        sport = q["filters"][0]["sport"]
        srow = self.entity(sport, ["P641"])
        if srow is None:
            return None
        pos_q = np.unique(fx.p["P413"].vals)
        pos = fx.rows_of(pos_q)
        rows = np.intersect1d(pos, fx.p["P641"].rows_with([srow]))
        rows = rows[np.argsort(-fx.sitelinks[rows], kind="stable")]
        return Result(rows=rows, base=pos, filters=[{"k": "position", "qid": srow}])


    # ------------------------------------------------------------------ schema v2 patterns
    def demonym_place(self, word: str) -> int | None:
        """The current country whose P1549 demonym is word (most sitelinks); None on a v1 table."""
        strs = getattr(self.fx, "strs", {})
        if "P1549" not in strs:
            return None
        named = strs["P1549"].rows_named(_nk(word))
        rows = np.intersect1d(named, self.class_rows("sovereign state"))  # Egypt before Medieval Egypt
        if not len(rows):
            rows = np.intersect1d(named, self.countries())
        if not len(rows):
            return None
        return int(self.fx.qid[rows[np.argmax(self.fx.sitelinks[rows])]])

    def award_rows(self, name: str) -> np.ndarray | None:
        """Rows with P166 = the award, a subclass of it or an instance of it (an award family)."""
        fx = self.fx
        ent = self.entity(name, ["P166"])
        if ent is None:
            return None
        fam = fx.descendants([ent])
        fam |= set(fx.qid[fx.p["P31"].rows_with(fam)].tolist())
        self._award_family = len(fam)
        return fx.p["P166"].rows_with(fam)

    def _v2_filter(self, rows: np.ndarray, f: dict) -> np.ndarray | None:
        fx, k = self.fx, f["k"]
        if k == "award":
            a = self.award_rows(f["name"])
            return None if a is None else np.intersect1d(rows, a)
        if k == "count":
            if f["prop"] not in fx.p:
                return None
            cq = set(fx.qid[self.countries()].tolist())
            n = np.array([sum(int(v) in cq for v in fx.p[f["prop"]].of(r)) for r in rows], np.int64)
            ops = {">": n > f["value"], ">=": n >= f["value"], "<": n < f["value"], "==": n == f["value"]}
            return rows[ops[f["op"]] & (n > 0)]
        if k == "currency":
            if "P38" not in fx.p:
                return None
            vals = np.unique(np.concatenate([fx.p["P38"].of(r) for r in rows] or [np.zeros(0, np.int64)]))
            word = _nk(f["word"])
            want = [int(q) for q, r in zip(vals.tolist(), (fx.row(int(v)) for v in vals))
                    if r is not None and re.search(rf"\b{re.escape(word)}\b", _nk(fx.labels[r] or ""))]
            if not want:
                return None
            return np.intersect1d(rows, fx.p["P38"].rows_with(want))
        return None

    def _group_parts(self, f: dict) -> Result | None:
        fx = self.fx
        if f["k"] == "members":
            has527 = "P527" in fx.p
            best = None
            for r in fx.by_name(f["name"])[:12]:
                q = int(fx.qid[r])
                n = (len(fx.p["P527"].of(r)) if has527 else 0) + len(fx.p["P463"].rows_with([q]))
                if n and (best is None or (n, fx.sitelinks[r]) > best[:2]):
                    best = (n, int(fx.sitelinks[r]), r)
            if best is None:
                return None
            g = best[2]
            p527 = fx.rows_of(fx.p["P527"].of(g)) if has527 else np.zeros(0, np.int64)
            p463 = fx.p["P463"].rows_with([int(fx.qid[g])])
            rows = np.union1d(p527, p463)
            info = {"group": int(fx.qid[g]), "n_P527": int(len(p527)), "n_P463": int(len(p463))}
        else:
            if "P150" not in fx.p:
                return None
            q = self.place(f["name"]) or self.entity(f["name"], ["P150"])
            r = None if q is None else fx.row(q)
            if r is None:
                return None
            parts = fx.rows_of(fx.p["P150"].of(r))
            keep = [p for p in parts.tolist() if any(
                f["word"] in _nk(fx.labels[c] or "").split()
                for c in (fx.row(int(v)) for v in fx.p["P31"].of(p)) if c is not None)]
            rows = np.array(sorted(keep), np.int64)
            info = {"place": int(q), "n_P150": int(len(parts))}
        if not len(rows):
            return None
        rows = rows[np.argsort(-fx.sitelinks[rows], kind="stable")]
        return Result(rows=rows, base=rows, filters=[{**f, **info}])

    def _has(self, p: str, rows: np.ndarray) -> np.ndarray:
        fx = self.fx
        if p in fx.num:
            return ~np.isnan(fx.num[p][rows])
        c = fx.p[p]
        if hasattr(c, "nz"):
            return np.isin(rows, np.asarray(c.nz))
        return (c.ptr[rows + 1] - c.ptr[rows]) > 0

    def _finish(self, q: dict, res: Result | None) -> Result | None:
        """Mark the result closed or open and attach completeness hints."""
        if res is None:
            return None
        base = res.base if res.base is not None else res.rows
        cov = {}
        for f in res.filters:
            k = f["k"]
            props = (f.get("props") if k == "rel" else [f["prop"]] if k in ("num", "num_ref", "rank", "count")
                     else f["props"] if k == "time" else ["P38"] if k == "currency" else ["P166"] if k == "award"
                     else (["P17", "P30"] if f.get("mode") == "in" else ["P495", "P27", "P17"]) if k == "place"
                     else [])
            props = [p for p in props or [] if p in self.fx.num or p in self.fx.p]
            if props and len(base):
                m = np.zeros(len(base), bool)
                for p in props:
                    m |= self._has(p, base)
                cov["+".join(props)] = round(float(m.mean()), 3)
        complete = bool(cov) and min(cov.values()) >= 0.9
        n = int(len(res.rows))
        intrinsic = any(f.get("closed") for f in res.filters) or any(f["k"] == "rank" for f in res.filters)
        bare_closed = not res.filters and q.get("cls") in DATA.get("closed_classes", [])
        small_complete = len(base) <= 600 and complete and q.get("cls") in DATA.get("closed_classes", [])
        res.closed = bool(n and n <= 300 and (intrinsic or bare_closed or small_complete))
        res.info = {"pattern": q["patterns"][0], "patterns": q["patterns"],
                    "v2": sorted({f["v2"] for f in q["filters"] if f.get("v2")}), "closed": res.closed,
                    "n_terms": n, "n_base": int(len(base)), "coverage": cov, "all_have_property": complete,
                    "why": "intrinsic" if intrinsic else "closed class" if bare_closed else
                    "small complete class" if small_complete else "open"}
        for f in res.filters:
            for key in ("n_P527", "n_P463", "n_P150"):
                if key in f:
                    res.info[key] = f[key]
        return res


def _nk(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace(".", "")).split())


def _alias(f: np.ndarray) -> np.ndarray:
    out = f.copy()
    for a, b in ALIAS.items():
        out[f == a] = b
    return out
