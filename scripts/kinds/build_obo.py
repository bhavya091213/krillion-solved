"""OBO ontologies -> index/<source>.parquet (uberon, doid, hpo).

Stream-parses [Term] stanzas (id, name, EXACT synonyms, is_a, relationship: part_of; obsolete terms dropped).
Kinds:
  - is_a: every term with subclasses -> all subclasses below it (depth = is_a distance).
  - part_of (UBERON only): "part of <X>" and "<X> part" -> terms that are part_of X, then anything below those
    by part_of or is_a ("part of the head" -> mouth, nose, upper lip ...).
Only terms of the ontology's own prefix are members (UBERON imports a few CL / GO terms); UBERON members must
have an FMA xref, which keeps human anatomy and drops fish / insect-only structures.

    python -I scripts/kinds/build_obo.py uberon doid hpo
"""
from __future__ import annotations

import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinds_common import RAW, PartWriter, descendants  # noqa: E402

ONE_WORD_SYN_OFF = {"hpo"}
ROOTS = {"hpo": "HP:0000118"}  # Phenotypic abnormality; drops modifiers ("Position"), inheritance, frequency
HUMAN_ONLY = {"uberon"}  # members must carry an FMA xref (human anatomy); kinds may be any term
FILES = {"uberon": ("uberon/basic.obo", "UBERON:", True),
         "doid": ("doid/doid.obo", "DOID:", False),
         "hpo": ("hpo/hp.obo", "HP:", False)}
_SYN = re.compile(r'^synonym:\s+"((?:[^"\\]|\\.)*)"\s+EXACT')
MAX_SYN = 12


def parse_obo(path: Path, prefix: str) -> dict[str, dict]:
    """id -> {name, syns, is_a, part_of}; one stanza in memory at a time."""
    terms: dict[str, dict] = {}
    cur: dict | None = None

    def done():
        if cur and cur.get("id", "").startswith(prefix) and not cur.get("obsolete") and cur.get("name"):
            terms[cur["id"]] = cur

    with path.open(encoding="utf-8", errors="replace") as h:
        for line in h:
            line = line.rstrip("\n")
            if line.startswith("["):
                done()
                cur = {"syns": [], "is_a": [], "part_of": []} if line == "[Term]" else None
                continue
            if cur is None or ":" not in line:
                continue
            tag, _, val = line.partition(": ")
            if tag == "id":
                cur["id"] = val.strip()
            elif tag == "name":
                cur["name"] = val.strip()
            elif tag == "is_obsolete" and val.strip() == "true":
                cur["obsolete"] = True
            elif tag == "is_a":
                cur["is_a"].append(val.split("!")[0].split("{")[0].strip())
            elif tag == "relationship" and val.startswith("part_of "):
                cur["part_of"].append(val.split()[1])
            elif tag == "xref" and val.startswith("FMA:"):
                cur["fma"] = True
            elif tag == "synonym":
                m = _SYN.match(line)
                if m and len(cur["syns"]) < MAX_SYN:
                    cur["syns"].append(m.group(1).replace('\\"', '"'))
        done()
    return terms


def build(source: str) -> None:
    t0 = time.time()
    rel, prefix, use_part = FILES[source]
    terms = parse_obo(RAW / rel, prefix)
    sub: dict[str, list[str]] = defaultdict(list)
    parts: dict[str, list[str]] = defaultdict(list)
    for tid, t in terms.items():
        for p in t["is_a"]:
            if p in terms:
                sub[p].append(tid)
        for p in t["part_of"]:
            if p in terms:
                parts[p].append(tid)
    if source in ROOTS:
        keep = descendants(sub, [ROOTS[source]], cap=10**7) or {}
        sub = {k: [c for c in v if c in keep] for k, v in sub.items() if k in keep}
    label = {tid: t["name"] for tid, t in terms.items() if source not in HUMAN_ONLY or t.get("fma")}
    print(f"{source}: {len(terms)} terms [{time.time() - t0:.0f}s]", flush=True)
    w = PartWriter(source)
    skipped = 0
    for tid, kids in sub.items():
        mem = descendants(sub, kids)
        if mem is None:
            skipped += 1
            continue
        mem.pop(tid, None)
        w.add_kind(terms[tid]["name"], terms[tid]["syns"], mem, label)
    if use_part:
        both: dict[str, list[str]] = {k: sub.get(k, []) + parts.get(k, []) for k in set(sub) | set(parts)}
        for tid, kids in parts.items():
            mem = descendants(both, kids)
            if mem is None:
                skipped += 1
                continue
            mem.pop(tid, None)
            name = terms[tid]["name"]
            syns = [f"{name} part"] + [f"part of {s}" for s in terms[tid]["syns"][:4]]
            w.add_kind(f"part of {name}", syns, mem, label)
    print(f"{source}: skipped {skipped} kinds over the member cap", flush=True)
    w.close()


def main() -> None:
    for s in sys.argv[1:] or list(FILES):
        build(s)


if __name__ == "__main__":
    main()
