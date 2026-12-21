"""Plain-assert tests for the kind index on a tiny fixture (no downloads needed).

    python scripts/kinds/test_kind_index.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_obo  # noqa: E402
import kind_index as KI  # noqa: E402
import kinds_common as KC  # noqa: E402

OBO = """format-version: 1.2

[Term]
id: X:1
name: bone
synonym: "skeletal element" EXACT []

[Term]
id: X:2
name: bone of hand
is_a: X:1 ! bone
relationship: part_of X:9 ! hand

[Term]
id: X:3
name: carpal bone
is_a: X:2 ! bone of hand

[Term]
id: X:4
name: scaphoid
is_a: X:3

[Term]
id: X:5
name: old bone
is_a: X:1
is_obsolete: true

[Term]
id: X:9
name: hand
"""


def test_text_helpers() -> None:
    assert KC.uninvert("Injuries, Athletic") == "Athletic Injuries"
    assert KC.uninvert("Muscle, Smooth, Vascular") == "Vascular Smooth Muscle"
    assert KC.uninvert("1,2-dihydro thing") == "1,2-dihydro thing"
    keys = KC.kind_keys("Injuries, Athletic", ["Sports Injuries"])
    assert keys[0][:2] == ("athletic injuries", "Athletic Injuries") and not keys[0][2]
    assert ("sports injuries", "Sports Injuries", True) in keys
    ch = {"a": ["b", "c"], "b": ["d"], "d": ["a"]}
    assert KC.descendants(ch, ["b", "c"]) == {"b": 1, "c": 1, "d": 2, "a": 3}
    assert KC.descendants(ch, ["b", "c"], cap=2) is None


def test_obo_parse(tmp: Path) -> None:
    p = tmp / "t.obo"
    p.write_text(OBO, encoding="utf-8")
    t = build_obo.parse_obo(p, "X:")
    assert set(t) == {"X:1", "X:2", "X:3", "X:4", "X:9"}  # obsolete dropped
    assert t["X:1"]["syns"] == ["skeletal element"] and t["X:2"]["part_of"] == ["X:9"]
    assert t["X:4"]["is_a"] == ["X:3"]


def build_fixture(tmp: Path) -> None:
    KC.INDEX = tmp
    w = KC.PartWriter("fx")
    lab = {"m1": "Turf toe", "m2": "Jumper's knee", "m3": "Lisfranc injury", "m4": "Scaphoid", "m5": "Upper lip",
           "m6": "Nose"}
    w.add_kind("Injuries, Athletic", ["Sports Injuries"], {"m1": 1, "m2": 1, "m3": 2}, lab)
    w.add_kind("bone of hand", [], {"m4": 2}, lab)
    w.add_kind("part of head", ["head part"], {"m5": 2, "m6": 1}, lab)
    w.add_kind("skin disease", [], {"m1": 1}, lab)
    w.close()
    KI.reset(tmp)


def test_lookup(tmp: Path) -> None:
    build_fixture(tmp)
    assert KI.lookup("athletic injuries") == [("fx", "Athletic Injuries", 3)]
    assert KI.lookup("Sports injury")[0][2] == 3                        # synonym + singular, any case
    assert KI.lookup("common sports injury")[0][2] == 3                 # filler adjective dropped
    assert KI.lookup("type of sports injury")[0][2] == 3
    assert KI.lookup("bones of the hand") == [("fx", "bone of hand", 1)]  # plural before "of", article
    assert KI.lookup("part of the head")[0][2] == 2
    assert KI.lookup("skin condition")[0][1] == "skin disease"          # illness head nouns interchange
    assert KI.lookup("spaceship") == []
    names = [r["member_label"] for r in KI.members("sports injuries")]
    assert names[:2] == ["Jumper's knee", "Turf toe"] and "Lisfranc injury" in names
    assert [r["member_key"] for r in KI.members("sports injury", max_depth=1)] == ["jumpers knee", "turf toe"]
    assert [r["member_label"] for r in KI.members("part of the head", max_depth=1)] == ["Nose"]


def main() -> None:
    old = KC.INDEX
    tmp = Path(tempfile.mkdtemp(prefix="kind_index_test_"))  # left in the OS temp folder (no deletes)
    try:
        test_text_helpers()
        test_obo_parse(tmp)
        test_lookup(tmp)
    finally:
        KC.INDEX = old
        KI.reset()
    print("test_kind_index: all passed")


if __name__ == "__main__":
    main()
