"""Chat command-handling tests (stub engine, scripted input): .venv/Scripts/python.exe scripts/ui/test_chat.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat as C  # noqa: E402
import solver_service as S  # noqa: E402
from test_ui_service import StubEngine  # noqa: E402


def drive(lines, mode="daily", today=None):
    out: list[str] = []
    c = C.Chat(S.SolverService(StubEngine()), mode=mode, fetch_today=today)
    C.run(c, iter(lines), out.append)
    return c, out


def test_daily_round() -> None:
    c, out = drive(["Name a cheese from Spain", "r", "a d"])
    assert any(l.startswith(">") and "Manchego" not in l for l in out[-8:]) or c.total == 85
    assert c.total == 85 and c.rounds_done == 1 and c.sid is None
    assert any("85 / 500" in l for l in out)
    assert any(l.startswith("x") for l in out), "rejected try is marked"


def test_tier_prefix() -> None:
    assert [C.parse_tier(w) for w in "d k r s t p to".split()] == [
        "deepcut", "krillion", "rare", "schooler", "tooclever", "plankton", "tooclever"]
    for bad in ("z", "", "deepcutx"):
        try:
            C.parse_tier(bad)
            raise AssertionError("bad tier accepted")
        except S.ServiceError:
            pass


def test_mode_switch_and_puffer() -> None:
    c, out = drive(["/puffer", "Name a cheese from Spain", "1", "u brie", "rare", "bogus"][:5], mode="daily")
    assert c.mode == "puffer" and c.order == "rare"
    assert len(c.used) == 2 and c.used[1] == "brie"
    names = [r["answer"] for r in c.plist]
    assert "Manchego" not in names and "Brie" not in names
    assert any("1. " in l for l in out)
    c2, _ = drive(["/daily"], mode="puffer")
    assert c2.mode == "daily"


def test_bad_input_keeps_loop_alive() -> None:
    c, out = drive(["/nope", "a", "a z", "r", "x" * 400, "5", "quit", "r"])
    errs = [l for l in out if l.startswith("! ")]
    assert len(errs) == 5, errs
    assert out[-1] == "bye"
    c, out = drive(["/puffer", "99", "u", "Name a cheese from Spain", "99"])
    assert sum(l.startswith("! ") for l in out) == 3


def test_today_queue() -> None:
    data = dict(dayNumber=7, prompts=[dict(id="1", text="Name a cheese"), dict(id="2", text="Name a dog")])
    c, out = drive(["today", "a k", "n"], today=lambda: data)
    assert c.total == 100 and c.rounds_done == 2 and not c.queue
    assert any("next prompt" in l for l in out)


def main() -> int:
    tests = [test_daily_round, test_tier_prefix, test_mode_switch_and_puffer, test_bad_input_keeps_loop_alive,
             test_today_queue]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
