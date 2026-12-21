"""Plain-assert tests for the Wikipedia-category kind index (tiny fixture, no network, no real dumps).

    python scripts/kinds/test_wpcat.py
"""

from __future__ import annotations

import gzip
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kind_index  # noqa: E402
import wpcat_build  # noqa: E402
import wpcat_extract  # noqa: E402
from wpcat_names import category_kinds, head_noun, member_label, singularize  # noqa: E402
from wpcat_sqlparse import rows  # noqa: E402


def write_dump(path: Path, table: str, cols: list[tuple[str, str]], tuples: list[str]) -> None:
    body = ",\n".join(f"  `{c}` {t} NOT NULL" for c, t in cols)
    text = (f"-- fixture\nDROP TABLE IF EXISTS `{table}`;\nCREATE TABLE `{table}` (\n{body},\n"
            f"  PRIMARY KEY (`{cols[0][0]}`)\n) ENGINE=InnoDB;\n"
            f"INSERT INTO `{table}` VALUES " + ",".join(tuples[:3]) + ";\n"
            f"INSERT INTO `{table}` VALUES\n" + ",\n".join(tuples[3:]) + ";\n")
    with gzip.open(path, "wt", encoding="utf-8") as h:
        h.write(text)


def test_names() -> None:
    assert category_kinds("Sports_injuries") == [("sports injury", False, 0)]
    assert ("pasta", True, 1) in category_kinds("Types of pasta")
    assert category_kinds("Japanese noodles")[0][0] == "Japanese noodle"
    assert category_kinds("Noodle dishes")[0][0] == "noodle dish"
    assert category_kinds("Cocktails with gin")[0][0] == "cocktail with gin"
    for meta in ["Cheeses by country", "Articles with short description", "Pasta stubs", "1990s births",
                 "Wikipedia categories named after foods", "Lists of cheeses"]:
        assert category_kinds(meta) == [], meta
    assert category_kinds("Pasta") == [("pasta", False, 2)]
    assert ("nut butter", True, 1) in category_kinds("Nut and seed butters")
    assert ("Korean stew", True, 1) in category_kinds("Korean soups and stews")
    assert singularize("Pastries") == "Pastry" and singularize("knives") == "knife"
    assert singularize("glasses") == "glass" and singularize("species") == "species"
    assert head_noun("French cheeses") == "cheese"
    assert member_label("Penne_(pasta)") == "Penne"
    assert member_label("List_of_cheeses") is None and member_label("Cheese in Japan") is None


def test_sqlparse(tmp: Path) -> None:
    p = tmp / "t.sql.gz"
    write_dump(p, "t", [("a", "int(11)"), ("b", "varbinary(255)"), ("c", "int(11)")],
               ["(1,'x',2)", "(3,'it\\'s (odd), ok',4)", "(5,NULL,-6)", "(7,'back\\\\slash',8)"])
    got = list(rows(p, ["c", "b"]))
    assert got == [(2, "x"), (4, "it's (odd), ok"), (-6, None), (8, "back\\slash")], got


def test_end_to_end(tmp: Path) -> None:
    raw, work, idx = tmp / "raw", tmp / "work", tmp / "index"
    for d in (raw, work, idx):
        d.mkdir()
    cats = {1: "Sports_injuries", 2: "Knee_injuries", 3: "Hidden_categories", 4: "Living_people",
            5: "All_disambiguation_pages", 6: "Articles_with_short_description", 7: "Sports_injuries_by_body_part"}
    write_dump(raw / "enwiki-T-linktarget.sql.gz", "linktarget",
               [("lt_id", "bigint(20)"), ("lt_namespace", "int(11)"), ("lt_title", "varbinary(255)")],
               [f"({i},14,'{t}')" for i, t in cats.items()] + ["(99,0,'Not_a_category')"])
    pages = {10: "Concussion", 11: "Sprain", 12: "Fracture", 13: "Whiplash_(injury)", 14: "Turf_toe",
             15: "Torn_meniscus", 16: "List_of_sports_injuries", 17: "Injury_(disambiguation)", 18: "Some_athlete",
             19: "Sports_injury", 20: "Jumper\\'s_knee"}
    prow = [f"({i},0,'{t}',0,100)" for i, t in pages.items()]
    prow += ["(21,0,'Redirected_injury',1,10)", "(30,14,'Knee_injuries',0,5)", "(31,14,'Sports_injuries_by_body_part',0,5)"]
    write_dump(raw / "enwiki-T-page.sql.gz", "page",
               [("page_id", "int(10)"), ("page_namespace", "int(11)"), ("page_title", "varbinary(255)"),
                ("page_is_redirect", "tinyint(1)"), ("page_len", "int(10)")], prow)
    links = [(p, 1, "page") for p in (10, 11, 12, 13, 14, 16, 17, 18, 19, 21)]
    links += [(17, 5, "page"), (18, 4, "page"), (31, 1, "subcat"), (30, 7, "subcat"), (15, 2, "page"),
              (20, 2, "page"), (10, 6, "page"), (12, 99, "file")]
    write_dump(raw / "enwiki-T-categorylinks.sql.gz", "categorylinks",
               [("cl_from", "int(10)"), ("cl_sortkey", "varbinary(230)"), ("cl_timestamp", "timestamp"),
                ("cl_sortkey_prefix", "varbinary(255)"), ("cl_type", "enum('page','subcat','file')"),
                ("cl_collation_id", "smallint(5)"), ("cl_target_id", "bigint(20)")],
               [f"({f},'KEY\\'(x)','2020-01-01 00:00:00','','{t}',1,{c})" for f, c, t in links])
    wpcat_extract.RAW, wpcat_extract.WORK, wpcat_extract.DATE = raw, work, "T"
    wpcat_build.WORK, wpcat_build.OUT = work, idx / "wpcat.parquet"
    wpcat_extract.main()
    wpcat_build.main()
    t = pq.read_table(idx / "wpcat.parquet").to_pylist()
    got = {(r["member_label"], r["depth"]) for r in t if r["kind_key"] == "sports injury"}
    assert got == {("Concussion", 1), ("Sprain", 1), ("Fracture", 1), ("Whiplash", 1), ("Turf toe", 1),
                   ("Torn meniscus", 2), ("Jumper's knee", 2)}, got
    assert {r["n_members"] for r in t} == {7} and {r["source"] for r in t} == {"wpcat"}
    assert not any(r["kind_key"] == "knee injury" for r in t)  # 2 members < MIN
    kind_index.reset(idx)
    assert kind_index.lookup("Sports Injuries") == [("wpcat", "sports injury", 7)]
    assert len(kind_index.members("common sports injury", max_depth=1)) == 5
    kind_index.reset()


if __name__ == "__main__":
    test_names()
    with tempfile.TemporaryDirectory() as d:
        test_sqlparse(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_end_to_end(Path(d))
    print("test_wpcat: all passed")
