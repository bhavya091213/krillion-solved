"""MeSH descriptors -> index/mesh.parquet.

Kinds: every descriptor with children in a MeSH tree (members = descriptors below it, depth = tree distance),
plus pharmacological actions (pa2027.xml: "Anti-Bacterial Agents" -> its substances, descriptors and
supplementary records alike). Entry terms of a kind become synonym rows. Only the medical trees in KEEP_TREES.
Member labels are un-inverted ("Fractures, Bone" -> "Bone Fractures").

    python -I scripts/kinds/build_mesh.py      (reads raw/mesh/desc2027.xml + pa2027.xml, stream-parsed)
"""
from __future__ import annotations

import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinds_common import RAW, PartWriter, descendants, uninvert  # noqa: E402

YEAR = "2027"
# medical trees only: anatomy, diseases, chemicals and drugs, techniques / procedures / equipment, mental
# disorders, health occupations; organisms, geography, food, people, languages are left to Wikidata
# (A13 animal, A18 plant, A19 fungal structures dropped: "fruit" and "flower" are not medical kinds here)
KEEP_TREES = tuple(f"A{i:02d}" for i in range(1, 18) if i != 13) + ("C", "D", "E", "F03", "H02")
MAX_SYN = 40


def read_descriptors(path: Path) -> dict[str, dict]:
    """UI -> {name, terms, trees}; ElementTree never fetches the external DTD."""
    out: dict[str, dict] = {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != "DescriptorRecord":
            continue
        ui = el.findtext("DescriptorUI")
        name = el.findtext("DescriptorName/String") or ""
        trees = [t.text for t in el.iterfind("TreeNumberList/TreeNumber") if t.text]
        terms = []
        for t in el.iterfind("ConceptList/Concept/TermList/Term/String"):
            if t.text and t.text != name and t.text not in terms:
                terms.append(t.text)
        out[ui] = {"name": name, "terms": terms[:MAX_SYN], "trees": trees}
        el.clear()
    return out


def plain_name(name: str) -> bool:
    """Supplementary substances are kept only with a short, digit-free name (drug names, not IUPAC strings)."""
    return len(name) <= 30 and not any(c.isdigit() or c in ",()[]" for c in name)


def read_actions(path: Path) -> dict[str, list[tuple[str, str]]]:
    """PA descriptor UI -> [(substance UI, substance name)]."""
    out: dict[str, list[tuple[str, str]]] = {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != "PharmacologicalAction":
            continue
        ui = el.findtext("DescriptorReferredTo/DescriptorUI")
        subs = [(s.findtext("RecordUI"), s.findtext("RecordName/String") or "")
                for s in el.iterfind("PharmacologicalActionSubstanceList/Substance")]
        out[ui] = [(u, n) for u, n in subs if u and n and (u.startswith("D") or plain_name(n))]
        el.clear()
    return out


def main() -> None:
    t0 = time.time()
    desc = read_descriptors(RAW / "mesh" / f"desc{YEAR}.xml")
    pa_map = read_actions(RAW / "mesh" / f"pa{YEAR}.xml")
    print(f"{len(desc)} descriptors, {len(pa_map)} actions [{time.time() - t0:.0f}s]", flush=True)
    by_tree = {tn: ui for ui, d in desc.items() for tn in d["trees"] if tn.startswith(KEEP_TREES)}
    children: dict[str, list[str]] = defaultdict(list)
    for tn, ui in by_tree.items():
        if "." in tn:
            parent = by_tree.get(tn.rsplit(".", 1)[0])
            if parent and parent != ui and ui not in children[parent]:
                children[parent].append(ui)
    label = {ui: uninvert(d["name"]) for ui, d in desc.items()}
    for pa_ui, subs in pa_map.items():
        for su, sn in subs:
            label.setdefault(su, uninvert(sn))
            if su != pa_ui:
                children[pa_ui].append(su)
    w = PartWriter("mesh")
    skipped = 0
    for ui, kids in children.items():
        d = desc.get(ui)
        if d is None or not kids:
            continue
        mem = descendants(children, kids)
        if mem is None:
            skipped += 1
            continue
        mem.pop(ui, None)
        w.add_kind(d["name"], d["terms"], mem, label)
    print(f"skipped {skipped} kinds over the member cap", flush=True)
    w.close()
    print(f"done [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
