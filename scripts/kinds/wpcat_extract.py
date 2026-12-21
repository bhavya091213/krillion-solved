"""Step 1 of the Wikipedia-category kind index: stream the enwiki SQL dumps into three small parquet files.

    python scripts/kinds/wpcat_extract.py   (about 30-40 min, < 4 GB RAM; one dump read at a time)

Reads (untrusted data, parsed only) D:/Data/krillion-solved/kinds/raw/wpcat/enwiki-<date>-{linktarget,
categorylinks,page}.sql.gz and writes to D:/Data/krillion-solved/kinds/work/wpcat/:
  cats.parquet   lt_id, title, cls   category link targets kept (cls 1 = candidate kind / container,
                                     2 person marker, 3 disambiguation marker, 4 hidden-category marker,
                                     5 set-index marker)
  edges.parquet  page_id, lt_id, subcat   category memberships into those targets (files skipped)
  pages.parquet  page_id, ns, title, redirect   every page id that appears in edges (ns 0 and 14)
"""

from __future__ import annotations

import re
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wpcat_names import category_kinds, is_container  # noqa: E402
from wpcat_sqlparse import decode, rows  # noqa: E402

RAW = Path(r"D:\Data\krillion-solved\kinds\raw\wpcat")
WORK = Path(r"D:\Data\krillion-solved\kinds\work\wpcat")
DATE = "20261201"
PERSON = re.compile(r"^(Living_people|\d+s?(_BC)?_births|\d+s?(_BC)?_deaths|Year_of_birth_\w+|Year_of_death_\w+)$")
MARKERS = {"All_disambiguation_pages": 3, "Disambiguation_pages": 3, "Hidden_categories": 4,
           "All_set_index_articles": 5, "Set_index_articles": 5}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def dump(name: str) -> Path:
    return RAW / f"enwiki-{DATE}-{name}.sql.gz"


def classify(title: str) -> int:
    if title in MARKERS:
        return MARKERS[title]
    if PERSON.match(title):
        return 2
    name = title.replace("_", " ")
    return 1 if (category_kinds(name) or (is_container(name) and not name[:1].isdigit())) else 0


def read_cats() -> tuple[bytearray, list[int], list[str], list[int]]:
    ids, titles, classes = [], [], []
    for lt_id, ns, title in rows(dump("linktarget"), ["lt_id", "lt_namespace", "lt_title"], raw=True):
        if ns == b"14":
            title = decode(title)
            c = classify(title)
            if c:
                ids.append(int(lt_id)), titles.append(title), classes.append(c)
    cls = bytearray(max(ids) + 1)
    for i, c in zip(ids, classes):
        cls[i] = c
    return cls, ids, titles, classes


def read_edges(cls: bytearray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frm, tgt, sub = array("i"), array("i"), array("b")
    n_all = 0
    top = len(cls)
    for cl_from, cl_type, target in rows(dump("categorylinks"), ["cl_from", "cl_type", "cl_target_id"], raw=True):
        n_all += 1
        if cl_type == b"'file'":
            continue
        t = int(target)
        if t < top and cls[t]:
            frm.append(int(cl_from)), tgt.append(t), sub.append(cl_type == b"'subcat'")
        if n_all % 20_000_000 == 0:
            log(f"  categorylinks {n_all:,} rows, kept {len(frm):,}")
    log(f"categorylinks: {n_all:,} rows, kept {len(frm):,}")
    return np.frombuffer(frm, np.int32), np.frombuffer(tgt, np.int32), np.frombuffer(sub, np.int8).astype(bool)


def read_pages(need: np.ndarray) -> pa.Table:
    want = np.zeros(int(need.max()) + 1, bool)
    want[need] = True
    top = len(want)
    ids, nss, titles, redir = array("q"), array("h"), [], array("b")
    for pid, ns, title, is_redirect in rows(dump("page"), ["page_id", "page_namespace", "page_title",
                                                           "page_is_redirect"], raw=True):
        if ns in (b"0", b"14"):
            pid = int(pid)
            if pid < top and want[pid]:
                ids.append(pid), nss.append(int(ns)), titles.append(decode(title)), redir.append(is_redirect == b"1")
    return pa.table({"page_id": np.frombuffer(ids, np.int64), "ns": np.frombuffer(nss, np.int16),
                     "title": titles, "redirect": np.frombuffer(redir, np.int8).astype(bool)})


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cls, ids, titles, classes = read_cats()
    pq.write_table(pa.table({"lt_id": np.array(ids, np.int64), "title": titles, "cls": np.array(classes, np.int8)}),
                   WORK / "cats.parquet")
    log(f"linktarget: {len(ids):,} category targets kept ({time.time() - t0:.0f}s)")
    del ids, titles, classes
    frm, tgt, sub = read_edges(cls)
    pq.write_table(pa.table({"page_id": frm, "lt_id": tgt, "subcat": sub}), WORK / "edges.parquet")
    log(f"edges written ({time.time() - t0:.0f}s)")
    pages = read_pages(np.unique(frm))
    del frm, tgt, sub
    pq.write_table(pages, WORK / "pages.parquet")
    log(f"page: {pages.num_rows:,} pages kept ({time.time() - t0:.0f}s); done")


if __name__ == "__main__":
    main()
