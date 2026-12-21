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

import re
from dataclasses import dataclass, field

import numpy as np

from fx_index import FX
from fx_parse import CLASSES, DATA

COUNTRY, SOVEREIGN, HUMAN = 6256, 3624078, 5
CONTINENTS = {int(k): v for k, v in DATA["continents"].items()}
ALIAS = {int(k): v for k, v in DATA["continent_alias"].items()}
KNOWN = {k: v for k, v in DATA["known_qids"].items() if not k.startswith("_")}
REGION_MEMBERS = {int(k): v for k, v in DATA["region_members"].items()}


@dataclass
class Result:
    rows: np.ndarray                      # result rows, most sitelinks first
    rank: dict = field(default_factory=dict)  # row -> rank within its group (ranking prompts)
    base: np.ndarray | None = None        # class rows before the filters (for fact_filter "fail")
    filters: list = field(default_factory=list)  # resolved filters: (kind, payload)


class Engine:
    def __init__(self, fx: FX):
        self.fx = fx
        self._cls: dict[str, np.ndarray] = {}
        self._countries: np.ndarray | None = None
        self._first30: np.ndarray | None = None
        self._first17: np.ndarray | None = None

    # ------------------------------------------------------------------ classes
    def class_rows(self, cls: str) -> np.ndarray:
        if cls not in self._cls:
            fx, d = self.fx, CLASSES[cls]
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
        rows = self.class_rows(q["cls"])
        if q["cls"] in ("country", "nation") and "rank" in kinds:
            rows = self.class_rows("sovereign state")
        return rows

    def run(self, q: dict | None) -> Result | None:
        if q is None:
            return None
        fx = self.fx
        if any(f["k"] == "position" for f in q["filters"]):
            return self._positions(q)
        base = self.base_rows(q)
        if base is None or not len(base):
            return None
        rows, rank, done = base, {}, []
        for f in sorted(q["filters"], key=lambda f: f["k"] == "rank"):
            k = f["k"]
            if k == "place":
                qid = f.get("qid") or self.place(f["name"])
                if qid is None:
                    return None
                rows = self.f_place(rows, int(qid), f["mode"])
                f = {**f, "qid": int(qid), "coarse": int(qid) in CONTINENTS or int(qid) in REGION_MEMBERS
                     or self._is_country(int(qid))}
            elif k == "rel":
                ent = self.entity(f["name"], f["props"], f.get("human", False))
                if ent is None and f.get("alt"):
                    ent = self.entity(f["alt"], f["props"])
                if ent is None:
                    return None
                hit = np.unique(np.concatenate([fx.p[p].rows_with([ent]) for p in f["props"]]))
                rows = np.intersect1d(rows, hit)
                f = {**f, "qid": ent}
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


def _alias(f: np.ndarray) -> np.ndarray:
    out = f.copy()
    for a, b in ALIAS.items():
        out[f == a] = b
    return out
