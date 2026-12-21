"""Query layer over the compact Wikidata table written by extract.py. No language model of any kind.

    from wd import WD
    wd = WD.load()                       # committed shards only (progress.json)
    wd.by_label("Belgium")               # -> [31, ...] QIDs (ints), normalised match on label/alias/enwiki
    wd.subclasses(7187)                  # transitive P279 closure (set of ints, includes the class itself)
    wd.instances_of(6256)                # rows whose P31 is the class or a subclass
    wd.find_class("dog breed")           # [(qid, label, n_instances), ...]

QIDs are plain ints (Q42 -> 42). Rows are positions in the loaded table; wd.qid[row] gives the QID.

Which table: WD.load(table_dir) takes "v1" / "table", "v2" / "table_v2" or a folder path. Without it the
environment variable WD_TABLE (same values) decides, then WD_TABLE_DIR (a folder); otherwise the v2 table
when its progress.json says done, else the v1 table. On a v2 table the name keys also cover English P1843
common names.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "coverage"))

from cov_common import norm_key, plural_variants  # noqa: E402
from wd_keys import load_keys, lookup, qids_to_rows  # noqa: E402
from wd_schema import KEY_TEXT_PROPS_V2, SCHEMA_DIRS, TABLE_DIR  # noqa: E402

BASE_COLUMNS = ["qid", "label", "aliases", "enwiki", "n_sitelinks", "desc"]
_TABLE_NAMES = {"v1": "v1", "table": "v1", "v2": "v2", "table_v2": "v2"}


def _progress(table_dir: Path) -> dict:
    p = Path(table_dir) / "progress.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def resolve_table_dir(table: str | Path | None = None) -> Path:
    """Folder of the table to load: explicit argument, else WD_TABLE, else WD_TABLE_DIR, else v2 when its
    progress.json says done, else v1."""
    if table is None:
        table = os.environ.get("WD_TABLE") or None
    if table is None and os.environ.get("WD_TABLE_DIR"):
        return Path(os.environ["WD_TABLE_DIR"])
    if table is None:
        return SCHEMA_DIRS["v2"] if _progress(SCHEMA_DIRS["v2"]).get("done") else SCHEMA_DIRS["v1"]
    name = _TABLE_NAMES.get(str(table).lower())
    return SCHEMA_DIRS[name] if name else Path(table)


def _flat(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """(values, row index) of a list<uint32> column."""
    arr = col.combine_chunks()
    vals = pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    rows = pc.list_parent_indices(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    return vals, rows


class WD:
    def __init__(self, table: pa.Table, aux: pa.Table):
        self.t = table
        self.aux = aux
        self.qid = table["qid"].to_numpy().astype(np.int64)
        self._order = np.argsort(self.qid, kind="stable")
        self._sorted = self.qid[self._order]
        self.labels = table["label"].to_pylist()
        self._flat_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._keys: pa.Table | None = None
        self.table_dir: Path = TABLE_DIR
        self.schema = "v1"
        self.key_text_cols: tuple[str, ...] = ()
        self.shards: list[str] = []
        self.filtered = False
        self._children: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self._aux_label = dict(zip(aux["qid"].to_pylist(), aux["label"].to_pylist())) if aux.num_rows else {}
        self._p31_counts: dict[int, int] | None = None

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, table_dir: str | Path | None = None, props: list[str] | None = None,
             max_shards: int | None = None, min_sitelinks: int = 0) -> "WD":
        """Load committed shards of the table chosen by resolve_table_dir(table_dir). props limits the
        property columns (base columns always load);
        min_sitelinks > 0 drops items with fewer sitelinks (saves memory on the full dump, but drops
        sitelink-less classes from the P279 tree and sitelink-less answers from by_label)."""
        table_dir = resolve_table_dir(table_dir)
        prog = json.loads((Path(table_dir) / "progress.json").read_text(encoding="utf-8"))
        shards = [s["name"] for s in prog["shards"]][:max_shards]
        cols = None if props is None else BASE_COLUMNS + [p for p in props if p not in BASE_COLUMNS]
        filt = [("n_sitelinks", ">=", min_sitelinks)] if min_sitelinks > 0 else None
        parts = [pq.read_table(Path(table_dir) / f"{n}.parquet", columns=cols, filters=filt) for n in shards]
        auxs = [pq.read_table(Path(table_dir) / f"aux-{n.split('-')[1]}.parquet") for n in shards]
        wd = cls(pa.concat_tables(parts), pa.concat_tables(auxs))
        wd.table_dir, wd.shards, wd.filtered = Path(table_dir), shards, min_sitelinks > 0
        wd.schema = prog.get("schema", "v1")
        wd.key_text_cols = tuple(KEY_TEXT_PROPS_V2) if wd.schema == "v2" else ()
        return wd

    # ---------------------------------------------------------------- basics
    def row(self, qid: int) -> int | None:
        i = np.searchsorted(self._sorted, qid)
        return int(self._order[i]) if i < len(self._sorted) and self._sorted[i] == qid else None

    def label(self, qid: int) -> str:
        r = self.row(qid)
        if r is not None:
            return self.labels[r]
        return self._aux_label.get(qid) or f"Q{qid}"

    def get(self, qid: int, prop: str):
        r = self.row(qid)
        return None if r is None else self.t[prop][r].as_py()

    def flat(self, prop: str) -> tuple[np.ndarray, np.ndarray]:
        if prop not in self._flat_cache:
            self._flat_cache[prop] = _flat(self.t[prop])
        return self._flat_cache[prop]

    # ---------------------------------------------------------------- labels
    @property
    def keys(self) -> pa.Table:
        """(key, qid) table of normalised label / alias / enwiki keys (cached per shard on disk)."""
        if self._keys is None:
            k = load_keys(self.table_dir, self.shards, self.key_text_cols)
            if self.filtered:
                k = k.filter(pc.is_in(k["qid"], value_set=self.t["qid"].combine_chunks()))
            self._keys = k
        return self._keys

    def lookup_keys(self, wanted: list[str]) -> dict[str, list[int]]:
        """{normalised key: [qid, ...]} for the given normalised keys (bulk, one hash join)."""
        return lookup(self.keys, wanted)

    def existing_keys(self, wanted) -> set[str]:
        return set(self.lookup_keys(list(wanted)))

    def rows_of(self, qids) -> np.ndarray:
        return qids_to_rows(self._sorted, self._order, qids)

    def row_keys(self, rows) -> set[str]:
        """Normalised label / alias / enwiki keys (and v2 key text columns, if loaded) of the given rows."""
        keys: set[str] = set()
        rows = np.asarray(rows, dtype=np.int64)
        extra = [c for c in self.key_text_cols if c in self.t.column_names]
        sub = self.t.select(["aliases", "enwiki", *extra]).take(pa.array(rows)).to_pydict()
        ex = list(zip(*(sub[c] for c in extra))) if extra else [()] * len(rows)
        for r, ew, al, xs in zip(rows.tolist(), sub["enwiki"], sub["aliases"], ex):
            for s in [self.labels[r], ew, *(al or ()), *(v for vs in xs for v in (vs or ()))]:
                if s:
                    keys.add(norm_key(s))
        keys.discard("")
        return keys

    def by_label(self, text: str, plurals: bool = False) -> list[int]:
        """QIDs whose label, alias or enwiki title normalises to the same key, most sitelinks first."""
        k = norm_key(text)
        wanted = [k] + (plural_variants(k) if plurals else [])
        hits = self.lookup_keys(wanted)
        qids = hits.get(k) or [q for v in wanted[1:] for q in hits.get(v, ())]
        rows = self.rows_of(set(qids)).tolist()
        nsl = self.t["n_sitelinks"]
        rows = sorted(set(rows), key=lambda r: -nsl[r].as_py())
        return [int(self.qid[r]) for r in rows]

    # ---------------------------------------------------------------- class tree
    def _build_children(self, prop: str = "P279") -> tuple[np.ndarray, np.ndarray]:
        """CSR-style reverse edges: (parents sorted, children aligned), aux stubs included."""
        vals, rows = self.flat(prop)
        par, chi = [vals], [self.qid[rows]]
        if prop in self.aux.column_names and self.aux.num_rows:
            av, ar = _flat(self.aux[prop])
            par.append(av)
            chi.append(self.aux["qid"].to_numpy().astype(np.int64)[ar])
        par, chi = np.concatenate(par), np.concatenate(chi)
        o = np.argsort(par, kind="stable")
        return par[o], chi[o]

    def _kids(self, prop: str, q: int) -> np.ndarray:
        par, chi = self._children[prop]
        lo, hi = np.searchsorted(par, q, "left"), np.searchsorted(par, q, "right")
        return chi[lo:hi]

    def descendants(self, qid: int, prop: str = "P279", max_nodes: int = 200_000) -> set[int]:
        """Transitive closure below qid along prop (P279 subclass, P171 parent taxon, P361 part of); includes qid."""
        if self._children is None:
            self._children = {}
        if prop not in self._children:
            self._children[prop] = self._build_children(prop)
        seen = {qid}
        stack = [qid]
        while stack and len(seen) < max_nodes:
            for c in self._kids(prop, stack.pop()).tolist():
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return seen

    def subclasses(self, qid: int, max_nodes: int = 200_000) -> set[int]:
        """Transitive closure of P279 below qid (includes qid)."""
        return self.descendants(qid, "P279", max_nodes)

    def is_taxon(self, qid: int) -> bool:
        return bool(self.get(qid, "P105"))

    def members(self, class_qid: int) -> np.ndarray:
        """Rows that belong to a class: taxon descendants (P171) for a taxon, else instances_of (P31/P279)."""
        if self.is_taxon(class_qid):
            qs = np.fromiter(self.descendants(class_qid, "P171", max_nodes=3_000_000), dtype=np.int64)
            i = np.searchsorted(self._sorted, qs).clip(0, len(self._sorted) - 1)
            return np.unique(self._order[i[self._sorted[i] == qs]])
        return self.instances_of(class_qid)

    def superclasses(self, qid: int, depth: int = 6) -> set[int]:
        out, frontier = set(), {qid}
        for _ in range(depth):
            nxt = set()
            for q in frontier:
                nxt.update(self.get(q, "P279") or ())
            frontier = nxt - out
            out |= frontier
        return out

    def instances_of(self, class_qid: int, transitive: bool = True, prop: str = "P31") -> np.ndarray:
        """Rows whose P31 (or prop) value is class_qid or (transitive) one of its subclasses."""
        classes = self.subclasses(class_qid) if transitive else {class_qid}
        vals, rows = self.flat(prop)
        mask = np.isin(vals, np.fromiter(classes, dtype=np.int64))
        return np.unique(rows[mask])

    def p31_counts(self) -> dict[int, int]:
        if self._p31_counts is None:
            vals, _ = self.flat("P31")
            u, c = np.unique(vals, return_counts=True)
            self._p31_counts = dict(zip(u.tolist(), c.tolist()))
        return self._p31_counts

    def n_instances(self, class_qid: int, transitive: bool = True) -> int:
        if transitive and self.is_taxon(class_qid):
            return len(self.descendants(class_qid, "P171", max_nodes=3_000_000)) - 1
        counts = self.p31_counts()
        classes = self.subclasses(class_qid, max_nodes=20_000) if transitive else {class_qid}
        return sum(counts.get(c, 0) for c in classes)

    # ---------------------------------------------------------------- filters
    def rows_where(self, prop: str, qids, rows: np.ndarray | None = None) -> np.ndarray:
        """Rows whose list property prop contains any of qids (optionally within rows)."""
        qids = [qids] if isinstance(qids, int) else list(qids)
        vals, rr = self.flat(prop)
        hit = np.unique(rr[np.isin(vals, np.asarray(qids, dtype=np.int64))])
        return hit if rows is None else np.intersect1d(hit, rows)

    def numeric(self, prop: str) -> np.ndarray:
        return self.t[prop].to_numpy(zero_copy_only=False).astype(np.float64)

    def rows_cmp(self, prop: str, op: str, value: float, rows: np.ndarray | None = None) -> np.ndarray:
        x = self.numeric(prop)
        ops = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal, "==": np.equal}
        with np.errstate(invalid="ignore"):
            hit = np.nonzero(ops[op](x, value))[0]
        return hit if rows is None else np.intersect1d(hit, rows)

    def top_n_by_group(self, rows: np.ndarray, prop: str, group_prop: str, n: int = 5,
                       first_only: bool = False) -> dict[int, list[int]]:
        """Top-n rows by numeric prop within each value of a list property. An item with several group values
        counts in each of them, unless first_only (then only its first value: preferred rank first)."""
        x = self.numeric(prop)
        rset = set(rows.tolist())
        vals, rr = self.flat(group_prop)
        if first_only:
            _, first = np.unique(rr, return_index=True)
            vals, rr = vals[first], rr[first]
        groups: dict[int, list[int]] = defaultdict(list)
        for g, r in zip(vals.tolist(), rr.tolist()):
            if r in rset and not np.isnan(x[r]):
                groups[g].append(r)
        return {g: sorted(rs, key=lambda r: -x[r])[:n] for g, rs in groups.items()}

    # ---------------------------------------------------------------- class finder
    def find_class(self, phrase: str, k: int = 5, min_instances: int = 1) -> list[tuple[int, str, int]]:
        """Candidate class QIDs for a noun phrase, by label/alias match (singular and plural forms),
        ranked by transitive instance count, with a x10 boost when the item's own label (not just an alias)
        matches: an alias hit on a broad class ("song" as an alias of "part of a work") must have ten times
        more instances to beat the item actually named so."""
        key = norm_key(phrase)
        forms = {key, *plural_variants(key)}
        hits = self.lookup_keys(list(forms))
        rows = set(self.rows_of({q for qs in hits.values() for q in qs}).tolist())
        out = []
        for r in rows:
            q = int(self.qid[r])
            n = self.n_instances(q)
            if n >= min_instances:
                boost = 10 if norm_key(self.labels[r] or "") in forms else 1
                out.append((n * boost, q, self.labels[r], n))
        out.sort(key=lambda t: -t[0])
        return [(q, lab, n) for _, q, lab, n in out[:k]]

    def values_counts(self, prop: str, rows: np.ndarray | None = None) -> list[tuple[int, int]]:
        vals, rr = self.flat(prop)
        if rows is not None:
            vals = vals[np.isin(rr, rows)]
        u, c = np.unique(vals, return_counts=True)
        o = np.argsort(-c)
        return list(zip(u[o].tolist(), c[o].tolist()))
