"""Column schema for the compact Wikidata table (see docs/wiki/experiments/wikidata.md).

Item-valued properties are stored as list<uint32> of numeric QIDs (Q42 -> 42), capped at 30 values,
preferred-rank statements first, deprecated statements dropped. Quantity properties are one float
(preferred rank, else most recent point-in-time P585, else first), converted to a fixed unit.
Time properties are one int32 year (negative = BCE).
"""

from __future__ import annotations

import os
from pathlib import Path

RAW = Path(r"D:\Data\krillion-solved\wikidata\raw\latest-all.json.gz")
FINAL_SIZE = 157_851_532_969
# WD_TABLE_DIR overrides the output folder (used for throughput tests so the real table is untouched)
TABLE_DIR = Path(os.environ.get("WD_TABLE_DIR", r"D:\Data\krillion-solved\wikidata\table"))
LOG_DIR = Path(r"D:\Data\krillion-solved\wikidata\logs")
PROGRESS = TABLE_DIR / "progress.json"

MAX_VALUES = 30
DESC_LEN = 120
SHARD_ROWS = 500_000

# item-valued (list<uint32>)
ITEM_PROPS = [
    "P31", "P279", "P361", "P17", "P30", "P131", "P495", "P27", "P106", "P641", "P413", "P54", "P118",
    "P463", "P166", "P175", "P161", "P57", "P50", "P86", "P170", "P178", "P123", "P136", "P1441",
    "P1080", "P674", "P364", "P407", "P1412", "P37", "P36", "P1376", "P105", "P171",
]
# quantity (float64), with unit conversion table: unit QID -> factor to the canonical unit
QUANTITY_PROPS = ["P1082", "P2046", "P2044", "P2142", "P1098", "P8687"]
# time (int32 year)
TIME_PROPS = ["P571", "P577", "P576", "P569", "P570"]
# English monolingual text (list<str>)
TEXT_PROPS = ["P1843"]

AREA_KM2 = {712226: 1.0, 25343: 1e-6, 35852: 0.01, 232291: 2.589988, 81292: 0.0040468564, 23931040: 1.0}
LENGTH_M = {11573: 1.0, 3710: 0.3048, 828224: 1000.0}
USD = 4917
# canonical unit per quantity property (None = unitless / keep raw amount)
UNIT_TABLE = {"P2046": AREA_KM2, "P2044": LENGTH_M, "P2142": {USD: 1.0}}

# lighter record for items that are dropped (no English label / enwiki) so the class tree stays complete
AUX_PROPS = ["P31", "P279", "P361"]

CLASS_ROOT_HINTS = {"Q5": "human", "Q16521": "taxon", "Q13442814": "scholarly article"}


def main_columns() -> list[str]:
    return ["qid", "label", "aliases", "desc", "enwiki", "n_sitelinks",
            *ITEM_PROPS, *QUANTITY_PROPS, *TIME_PROPS, *TEXT_PROPS]


def aux_columns() -> list[str]:
    return ["qid", "label", *AUX_PROPS]


def arrow_schema(kind: str = "main"):
    import pyarrow as pa
    if kind == "aux":
        fields = [pa.field("qid", pa.uint32()), pa.field("label", pa.string())]
        fields += [pa.field(p, pa.list_(pa.uint32())) for p in AUX_PROPS]
        return pa.schema(fields)
    fields = [
        pa.field("qid", pa.uint32()), pa.field("label", pa.string()),
        pa.field("aliases", pa.list_(pa.string())), pa.field("desc", pa.string()),
        pa.field("enwiki", pa.string()), pa.field("n_sitelinks", pa.uint16()),
    ]
    fields += [pa.field(p, pa.list_(pa.uint32())) for p in ITEM_PROPS]
    fields += [pa.field(p, pa.float64()) for p in QUANTITY_PROPS]
    fields += [pa.field(p, pa.int32()) for p in TIME_PROPS]
    fields += [pa.field(p, pa.list_(pa.string())) for p in TEXT_PROPS]
    return pa.schema(fields)
