"""Fast tests for the UI (stub solver, no models): .venv/Scripts/python.exe scripts/ui/test_ui_service.py"""

from __future__ import annotations

import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as SV  # noqa: E402
import solver_service as S  # noqa: E402

ANSWERS = ["Manchego", "Brie", "Cabrales", "Idiazabal", "Mahon", "Tetilla", "Roncal", "Torta del Casar"]
# columns: rejected, common, rare, deepcut, krillion
Q = np.array([[.05, .90, .04, .01, 0], [.70, .25, .03, .02, 0], [.10, .30, .40, .15, .05],
              [.12, .20, .30, .30, .08], [.20, .50, .20, .08, .02], [.15, .45, .25, .10, .05],
              [.25, .30, .25, .15, .05], [.40, .20, .20, .15, .05]])


class StubEngine:
    upts = np.array([0.0, 26.1, 60.0, 85.0, 100.0])
    note = "stub"

    def __init__(self) -> None:
        self.calls = 0

    def score(self, text: str) -> dict:
        self.calls += 1
        order = np.argsort(-(Q @ self.upts), kind="stable").tolist()
        return dict(text=text, answers=list(ANSWERS), Q=Q.copy(), order=order, src=np.zeros(len(ANSWERS), np.int8),
                    rules=[], n_pass=0, n_candidates=len(ANSWERS), facts=dict(pattern=None, n_terms=0),
                    neighbours=[dict(text="Name a Spanish cheese", similarity=0.91)],
                    adaptive=dict(answers=list(ANSWERS), order=order))

    def start(self, prep: dict) -> dict:
        return dict(answers=prep["answers"], order=list(prep["order"]), used=set(), last=None)

    def first(self, state: dict) -> str:
        state["last"] = state["order"][0]
        return state["answers"][state["last"]]

    def reject(self, state: dict, index: int) -> str | None:
        # mimics a re-planner: skip used rows and also anything "similar" (same first letter) to the rejected one
        state["used"].add(index)
        bad = state["answers"][index][0]
        rest = [j for j in state["order"] if j not in state["used"] and state["answers"][j][0] != bad]
        state["last"] = rest[0] if rest else None
        return None if state["last"] is None else state["answers"][state["last"]]


def expect_bad(fn, *a) -> str:
    try:
        fn(*a)
    except SV.BadRequest as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{a} should have been rejected")


def test_validation() -> None:
    ok = SV.validate_rank({"prompt": "  Name a   cheese ", "mode": "daily"})
    assert ok == dict(prompt="Name a cheese", mode="daily", order="safe", used=[])
    assert "mode" in expect_bad(SV.validate_rank, {"prompt": "x", "mode": "chess"})
    assert "300" in expect_bad(SV.validate_rank, {"prompt": "x" * 301, "mode": "daily"})
    assert "empty" in expect_bad(SV.validate_rank, {"prompt": "   ", "mode": "daily"})
    assert "text" in expect_bad(SV.validate_rank, {"prompt": 5, "mode": "daily"})
    assert "order" in expect_bad(SV.validate_rank, {"prompt": "x", "mode": "puffer", "order": "wild"})
    assert "used" in expect_bad(SV.validate_rank, {"prompt": "x", "mode": "puffer", "used": "Brie"})
    assert "object" in expect_bad(SV.validate_rank, ["x"])
    assert "session" in expect_bad(SV.validate_replan, {"session": "../x", "rejected": "Brie"})
    assert SV.validate_replan({"session": "abc123", "rejected": " Brie "}) == dict(session="abc123", rejected="Brie")


def test_normalised_inputs() -> None:
    assert SV.validate_rank({"prompt": "x", "mode": "puffer", "used": ["Brie", "!!!"]})["used"] == ["Brie"]
    svc = S.SolverService(StubEngine())
    sid = svc.rank_daily("Name a cheese from Spain")["session"]
    assert svc.replan(sid, "manchego")["rejected"] == ["Manchego"]


def test_envelope() -> None:
    assert json.loads(SV.envelope({"a": 1})) == {"ok": True, "data": {"a": 1}, "error": None}
    assert json.loads(SV.envelope({"a": 1}, "boom")) == {"ok": False, "data": None, "error": "boom"}


def test_puffer() -> None:
    eng = StubEngine()
    svc = S.SolverService(eng)
    safe = svc.rank_puffer("Name a cheese from Spain", [])
    p = [r["p_accept"] for r in safe["rows"]]
    assert p == sorted(p, reverse=True) and safe["rows"][0]["answer"] == "Manchego"
    used = svc.rank_puffer("Name a cheese from Spain", ["manchego", "TORTA-DEL casar!"])
    names = [r["answer"] for r in used["rows"]]
    assert "Manchego" not in names and "Torta del Casar" not in names and used["n_used"] == 2
    assert used["cached"] and eng.calls == 1, "second call must come from the cache"
    rare = svc.rank_puffer("Name a cheese from Spain", [], "rare")
    gain = [r["points_if_accepted"] for r in rare["rows"]]
    assert gain == sorted(gain, reverse=True)
    assert len(rare["rows"]) >= S.RARE_MIN_COUNT and all(r["p_accept"] >= S.RARE_MIN_P for r in rare["rows"])
    # fallback path: raise the floor so only 2 answers clear it (< RARE_MIN_COUNT) -> exactly the top
    # RARE_MIN_COUNT answers by P(accepted), and a long shot is never listed first
    floor, S.RARE_MIN_P = S.RARE_MIN_P, 0.9
    try:
        fb = svc.rank_puffer("Name a cheese from Spain", [], "rare")["rows"]
    finally:
        S.RARE_MIN_P = floor
    top_by_p = sorted(ANSWERS, key=lambda a: -Q[ANSWERS.index(a), 1:].sum())[:S.RARE_MIN_COUNT]
    assert len(fb) == S.RARE_MIN_COUNT and {r["answer"] for r in fb} == set(top_by_p)
    assert fb[0]["p_accept"] >= 0.8
    try:
        svc.rank_puffer("Name a cheese from Spain", [], "wild")
        raise AssertionError("bad order accepted")
    except S.ServiceError:
        pass


def test_daily_and_replan() -> None:
    svc = S.SolverService(StubEngine())
    d = svc.rank_daily("Name a cheese from Spain")
    assert len(d["rows"]) == len(ANSWERS) and d["info"]["confidence"].startswith("medium")
    e = [r["expected_points"] for r in d["rows"]]
    assert e == sorted(e, reverse=True)
    first = d["rows"][0]["answer"]
    r = svc.replan(d["session"], first)
    assert r["rejected"] == [first] and r["next"]["answer"][0] != first[0], "re-planner's next try is used"
    assert first not in [x["answer"] for x in r["rest"]] and r["next"]["answer"] not in [x["answer"] for x in r["rest"]]
    for bad, msg in ((first, "already"), ("Gouda", "not one")):
        try:
            svc.replan(d["session"], bad)
            raise AssertionError("bad rejection accepted")
        except S.ServiceError as err:
            assert msg in str(err)
    try:
        svc.replan("nope", first)
        raise AssertionError("unknown session accepted")
    except S.ServiceError:
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _call(base: str, path: str, body=None, raw: bytes | None = None, ctype="application/json"):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read()), resp.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers


def test_http() -> None:
    import threading
    httpd, backend = SV.serve(_free_port(), StubEngine)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        for _ in range(50):
            if backend.state == "ready":
                break
            time.sleep(0.05)
        st, env, hdr = _call(base, "/api/status")
        assert st == 200 and env["ok"] and env["data"]["state"] == "ready"
        assert hdr.get("Access-Control-Allow-Origin") is None, "no CORS header"
        st, env, _ = _call(base, "/api/rank", {"prompt": "Name a cheese from Spain", "mode": "daily"})
        assert st == 200 and env["ok"] and env["error"] is None and len(env["data"]["rows"]) == len(ANSWERS)
        st, env, _ = _call(base, "/api/replan", {"session": env["data"]["session"], "rejected": "Manchego"})
        assert st == 200 and env["data"]["next"]["answer"][0] != "M"
        st, env, _ = _call(base, "/api/rank", {"prompt": "x", "mode": "chess"})
        assert st == 400 and env == {"ok": False, "data": None, "error": env["error"]} and "mode" in env["error"]
        st, env, _ = _call(base, "/api/rank", raw=b"{" + b" " * (17 * 1024) + b"}")
        assert st == 413 and not env["ok"]
        st, env, _ = _call(base, "/api/rank", raw=b"not json")
        assert st == 400 and "JSON" in env["error"]
        st, env, _ = _call(base, "/api/rank", {"prompt": "x", "mode": "daily"}, ctype="text/plain")
        assert st == 415
        st, env, _ = _call(base, "/api/nothing")
        assert st == 404 and not env["ok"]
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert b"Puffer Party" in resp.read()
        port = httpd.server_address[1]
        for path, body, hdrs in (("/api/status", None, {"Host": "evil.example"}),
                                 ("/api/rank", {"prompt": "x", "mode": "daily"}, {"Host": "evil.example"}),
                                 ("/api/rank", {"prompt": "x", "mode": "daily"}, {"Origin": "http://evil.example"})):
            req = urllib.request.Request(base + path, headers={"Content-Type": "application/json", **hdrs},
                                         data=None if body is None else json.dumps(body).encode())
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError("bad Host/Origin accepted")
            except urllib.error.HTTPError as e:
                env = json.loads(e.read())
                assert e.code == 403 and not env["ok"] and env["data"] is None
        req = urllib.request.Request(base + "/api/status", headers={"Origin": f"http://localhost:{port}"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


def main() -> int:
    tests = [test_validation, test_envelope, test_puffer, test_normalised_inputs, test_daily_and_replan, test_http]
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
