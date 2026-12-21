"""Step 2 of the Wikipedia-category kind index: work/wpcat/*.parquet -> index/wpcat.parquet.

    python scripts/kinds/wpcat_build.py   (after wpcat_extract.py)

Per kind category K (a non-meta, non-container category name, wpcat_names.category_kinds):
  depth 1  articles directly in K;
  depth 2  articles in a subcategory C of K that is "the same kind": C's singular head noun equals K's
           ("French cheeses" under "Cheeses"). "<X> by <Y>" containers between K and C are transparent (at most 2 in a row).
  Depth is capped at 2: one level further mostly reaches topic categories (dishes, makers, festivals).
Articles dropped: redirects, disambiguation / set-index pages, people (Living people, births, deaths), list /
overview / "X in Y" pages (wpcat_names.member_label), the topic article itself (member key == kind key).
Categories dropped: hidden (maintenance) categories, those whose direct articles are mostly people.
Per kind key only the best-ranked categories are used (plural set category > "Types of" > singular topic);
kinds with fewer than MIN or more than MAX members after cleaning are dropped.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments" / "coverage"))
from cov_common import norm_key, plural_variants  # noqa: E402
from wpcat_names import category_kinds, head_modifier, head_noun, is_container, member_label, split_head  # noqa: E402

WORK = Path(r"D:\Data\krillion-solved\kinds\work\wpcat")
OUT = Path(r"D:\Data\krillion-solved\kinds\index\wpcat.parquet")
MIN, MAX, MAX_DEPTH, RAW_CAP = 5, 3000, 2, 20_000


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def flags(edges: dict, cls_of: np.ndarray, page_top: int, c: int) -> np.ndarray:
    out = np.zeros(page_top, bool)
    out[edges["page_id"][cls_of[edges["lt_id"]] == c]] = True
    return out


def qualifies(child: str, k_noun: str, k_mod: str) -> bool:
    name = child.replace("_", " ")
    # k_mod (shared modifier) was tried: it pulled in events and drinks. "<X> in <place>" children are topic
    # categories; excluding them was tried too: depth-2 krillion recall 34% -> 28%, precision not better.
    return head_noun(name) == k_noun


class Graph:
    """Category -> articles and category -> subcategories, as sorted numpy arrays."""

    def __init__(self, parent: np.ndarray, child: np.ndarray):
        o = np.argsort(parent, kind="stable")
        self.p, self.c = parent[o], child[o]

    def of(self, k: int) -> np.ndarray:
        lo, hi = np.searchsorted(self.p, np.array([k, k + 1], self.p.dtype))  # same dtype: no haystack copy
        return self.c[lo:hi]


def load():
    cats = pq.read_table(WORK / "cats.parquet").to_pydict()
    e = pq.read_table(WORK / "edges.parquet")
    edges = {k: e[k].to_numpy() for k in ("page_id", "lt_id", "subcat")}
    pages = pq.read_table(WORK / "pages.parquet").to_pydict()
    return cats, edges, pages


def member_index(arts: Graph, ptitle: dict, page_top: int) -> tuple[np.ndarray, list[str], list[str]]:
    """page id -> member-key index (-1 = dropped), plus key and first label per index."""
    kidx = np.full(page_top, -1, np.int32)
    key_id: dict[str, int] = {}
    labels: list[str] = []
    for p in np.unique(arts.c).tolist():
        lab = member_label(ptitle.get(p, ""))
        k = norm_key(lab) if lab else ""
        if k:
            if k not in key_id:
                key_id[k] = len(labels)
                labels.append(lab)
            kidx[p] = key_id[k]
    return kidx, list(key_id), labels


def kind_members(groups: list, kidx: np.ndarray, kill: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique member indexes (min depth) of one kind key."""
    mem = np.concatenate([kidx[a] for parts in groups for a, _ in parts])
    dep = np.concatenate([np.full(len(a), d, np.int16) for parts in groups for a, d in parts])
    ok = (mem >= 0) & ~np.isin(mem, kill)
    mem, dep = mem[ok], dep[ok]
    o = np.lexsort((dep, mem))
    mem, dep = mem[o], dep[o]
    first = np.ones(len(mem), bool)
    first[1:] = mem[1:] != mem[:-1]
    return mem[first], dep[first]


def kind_categories(cats, title_of, hidden, tot, npers, subs: Graph, arts: Graph) -> dict[str, list]:
    by_key: dict[str, list] = {}
    limit = int(os.environ.get("WPCAT_LIMIT", "0")) or None
    for n, (lt, c) in enumerate(zip(cats["lt_id"][:limit], cats["cls"][:limit])):
        if n % 250_000 == 0:
            log(f"  category {n:,}, kind keys {len(by_key):,}")
        if c != 1 or lt in hidden:
            continue
        name = title_of[lt].replace("_", " ")
        kinds = category_kinds(name)
        if not kinds or (tot[lt] >= 5 and npers[lt] > 0.5 * tot[lt]):
            continue
        k_noun, k_mod = head_noun(name), head_modifier(name)
        d2, frontier = set(), [(int(x), 0) for x in subs.of(lt)]
        while frontier:
            ch, hops = frontier.pop()
            if ch in hidden or ch == lt or ch in d2:
                continue
            cname = title_of[ch]
            if is_container(cname.replace("_", " ")):
                if hops < 2:
                    frontier.extend((int(x), hops + 1) for x in subs.of(ch))
            elif qualifies(cname, k_noun, k_mod):
                d2.add(ch)
        parts = [(arts.of(lt), 1)] + [(arts.of(ch), MAX_DEPTH) for ch in d2]
        if not MIN <= sum(len(a) for a, _ in parts) <= RAW_CAP:  # an empty category must not claim its key
            continue
        for label, syn, rank in kinds:
            key = norm_key(label)
            if not key:
                continue
            cur = by_key.get(key)
            if cur is None or rank < cur[0]:
                by_key[key] = [rank, label, syn, [parts]]
            elif rank == cur[0]:
                cur[3].append(parts)
    return by_key


def main() -> None:
    t0 = time.time()
    cats, edges, pages = load()
    lt_top = max(cats["lt_id"]) + 1
    cls_of = np.zeros(lt_top, np.int8)
    cls_of[np.array(cats["lt_id"])] = cats["cls"]
    title_of = dict(zip(cats["lt_id"], cats["title"]))
    lt_by_title = {t: i for i, t, c in zip(cats["lt_id"], cats["title"], cats["cls"]) if c == 1}
    pid = np.array(pages["page_id"], np.int64)
    page_top = int(max(pid.max(), edges["page_id"].max())) + 1
    ns = np.full(page_top, -1, np.int16)
    ns[pid] = pages["ns"]
    redirect = np.zeros(page_top, bool)
    redirect[pid] = pages["redirect"]
    ptitle = dict(zip(pages["page_id"], pages["title"]))
    del pages, pid
    person, disamb, setidx = (flags(edges, cls_of, page_top, c) for c in (2, 3, 5))
    hidden = {lt_by_title.get(ptitle.get(int(p), "")) for p in edges["page_id"][cls_of[edges["lt_id"]] == 4]}
    hidden.discard(None)
    log(f"loaded: {len(cats['lt_id']):,} cats, {len(edges['page_id']):,} edges, hidden {len(hidden):,} "
        f"({time.time() - t0:.0f}s)")

    tg, src, sub = edges["lt_id"], edges["page_id"], edges["subcat"]
    del edges
    is_kind_t = cls_of[tg] == 1
    art = is_kind_t & ~sub & (ns[src] == 0) & ~redirect[src]
    a_src, a_tg = src[art], tg[art]
    tot = np.bincount(a_tg, minlength=lt_top)
    npers = np.bincount(a_tg, weights=person[a_src].astype(np.float32), minlength=lt_top)
    keep_art = ~person[a_src] & ~disamb[a_src] & ~setidx[a_src]
    arts = Graph(a_tg[keep_art], a_src[keep_art])
    sc = is_kind_t & sub & (ns[src] == 14)
    child_lt = np.array([lt_by_title.get(ptitle.get(int(p), ""), -1) for p in src[sc]], np.int64)
    ok = child_lt >= 0
    subs = Graph(tg[sc][ok], child_lt[ok])
    del src, tg, sub, a_src, a_tg, art, sc, child_lt, person, disamb, setidx, ns, redirect, lt_by_title
    kidx, mkeys, mlabels = member_index(arts, ptitle, page_top)
    del ptitle
    log(f"articles {len(arts.p):,}, subcat links {len(subs.p):,}, member keys {len(mkeys):,} "
        f"({time.time() - t0:.0f}s)")

    by_key = kind_categories(cats, title_of, hidden, tot, npers, subs, arts)
    log(f"{len(by_key):,} kind keys ({time.time() - t0:.0f}s)")
    key_of = {k: i for i, k in enumerate(mkeys)}
    k_lab, k_key, k_syn, out_k, out_m, out_d = [], [], [], [], [], []
    for key, (rank, label, syn, groups) in by_key.items():
        kill = np.array([key_of[v] for v in (key, *plural_variants(key)) if v in key_of], np.int32)
        mem, dep = kind_members(groups, kidx, kill)
        if not MIN <= len(mem) <= MAX:
            continue
        out_k.append(np.full(len(mem), len(k_key), np.int32)), out_m.append(mem), out_d.append(dep)
        k_key.append(key), k_lab.append(label), k_syn.append(syn)
    del by_key, kidx
    ki, mi, dep = np.concatenate(out_k), np.concatenate(out_m), np.concatenate(out_d)
    n_of = np.bincount(ki, minlength=len(k_key)).astype(np.int32)
    take_k, take_m = pa.array(ki), pa.array(mi)
    table = pa.table({"source": pa.array(np.full(len(ki), "wpcat", object), pa.string()),
                      "kind_key": pa.array(k_key, pa.string()).take(take_k),
                      "kind_label": pa.array(k_lab, pa.string()).take(take_k),
                      "member_key": pa.array(mkeys, pa.string()).take(take_m),
                      "member_label": pa.array(mlabels, pa.string()).take(take_m),
                      "depth": pa.array(dep, pa.int16()),
                      "n_members": pa.array(n_of[ki], pa.int32()),
                      "kind_is_synonym": pa.array(np.array(k_syn, bool)[ki], pa.bool_())})
    table = table.sort_by([("kind_key", "ascending"), ("depth", "ascending"), ("member_key", "ascending")])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT, compression="zstd", row_group_size=65_536)
    log(f"wrote {OUT}: {len(k_key):,} kinds ({sum(k_syn):,} synonym keys), {len(ki):,} rows, "
        f"depth1 {int((dep == 1).sum()):,} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
