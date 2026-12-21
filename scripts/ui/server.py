"""Local chat-style page for asking the points6 solver (Daily Dive and Puffer Party).

    .venv/Scripts/python.exe scripts/ui/server.py [--port 8765]
    then open http://127.0.0.1:8765/

Standard library only. Binds to 127.0.0.1. The solver loads once in a background thread (tens of seconds,
several GB); /api/status reports "loading" until it is ready. Every reply is {ok, data, error}.

Endpoints
  GET  /api/status                       {state: loading|ready|failed, seconds, note}
  GET  /api/today                        today's Daily Dive prompts (krillion.io /api/today, cached 10 min)
  POST /api/rank    {prompt, mode: daily|puffer, used?: [str], order?: safe|rare}
  POST /api/replan  {session, rejected}  re-planned next try after a rejection (daily)

Shared mode (--shared, off by default): for a Cloudflare quick tunnel, run
    cloudflared tunnel --url http://localhost:8765 --http-host-header localhost:8765
Every /api/* call then needs an X-Access-Code header (printed once at start-up, or taken from the environment
variable KRILLION_UI_CODE); the page asks for it. Repeated wrong codes are throttled (429). Still binds 127.0.0.1.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver_service as S  # noqa: E402

LOG = logging.getLogger("ui.server")
STATIC = Path(__file__).resolve().parent
STATIC_FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
MAX_BODY = 16 * 1024
MAX_PROMPT = 300
MAX_ANSWER = 120
MAX_USED = 200
MODES = ("daily", "puffer")
ORDERS = ("safe", "rare")
TODAY_URL = "https://krillion.io/api/today"
TODAY_TTL = 600
USER_AGENT = "krillion-research/0.1"
CODE_ENV = "KRILLION_UI_CODE"
FAIL_LIMIT = 10      # wrong codes tolerated within FAIL_WINDOW seconds
FAIL_WINDOW = 60.0
LOCKOUT = 60.0       # seconds of 429 after the limit is hit
DENY_DELAY = 0.3     # sleep before each 401


class BadRequest(ValueError):
    """Invalid client input; the message is safe to show."""


# -- validation (pure functions, tested in test_ui_service.py) ------------------------------------------------
def _text(v, name: str, limit: int) -> str:
    if not isinstance(v, str):
        raise BadRequest(f"{name} must be text")
    t = " ".join(v.split())
    if not t:
        raise BadRequest(f"{name} is empty")
    if len(t) > limit:
        raise BadRequest(f"{name} is longer than {limit} characters")
    return t


def validate_rank(body: dict) -> dict:
    if not isinstance(body, dict):
        raise BadRequest("request body must be a JSON object")
    mode = body.get("mode")
    if mode not in MODES:
        raise BadRequest(f"mode must be one of {', '.join(MODES)}")
    order = body.get("order", "safe")
    if order not in ORDERS:
        raise BadRequest(f"order must be one of {', '.join(ORDERS)}")
    used = body.get("used", [])
    if not isinstance(used, list) or len(used) > MAX_USED:
        raise BadRequest(f"used must be a list of at most {MAX_USED} answers")
    texts = [_text(u, "used answer", MAX_ANSWER) for u in used]
    return dict(prompt=_text(body.get("prompt"), "prompt", MAX_PROMPT), mode=mode, order=order,
                used=[u for u in texts if S.normalise(u)])  # an answer that normalises to "" is ignored


def validate_replan(body: dict) -> dict:
    if not isinstance(body, dict):
        raise BadRequest("request body must be a JSON object")
    sid = body.get("session")
    if not isinstance(sid, str) or not (1 <= len(sid) <= 64) or not sid.isalnum():
        raise BadRequest("session is missing or malformed")
    return dict(session=sid, rejected=_text(body.get("rejected"), "rejected answer", MAX_ANSWER))


def envelope(data=None, error: str | None = None) -> bytes:
    return json.dumps(dict(ok=error is None, data=data if error is None else None, error=error),
                      ensure_ascii=False).encode("utf-8")


# -- solver lifecycle -------------------------------------------------------------------------------------------
class Backend:
    """Holds the SolverService once it has loaded (engine_factory runs in a background thread)."""

    def __init__(self, engine_factory) -> None:
        self._factory, self.service, self.state, self.note = engine_factory, None, "loading", None
        self.t0, self.seconds = time.time(), None
        self._today: tuple[float, dict] | None = None
        self._today_lock = threading.Lock()

    def load(self) -> None:
        try:
            self.service = S.SolverService(self._factory())
            self.note = getattr(self.service.engine, "note", None)
            self.state = "ready"
        except Exception:  # noqa: BLE001 (reported through /api/status, detail in the log)
            LOG.exception("solver failed to load")
            self.state, self.note = "failed", "the solver could not load; see the server log"
        self.seconds = round(time.time() - self.t0, 1)
        LOG.info("solver %s after %.1fs", self.state, self.seconds)

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.load, name="solver-load", daemon=True)
        t.start()
        return t

    def status(self) -> dict:
        secs = self.seconds if self.seconds is not None else round(time.time() - self.t0, 1)
        return dict(state=self.state, seconds=secs, note=self.note)

    def today(self) -> dict:
        with self._today_lock:
            if self._today and time.time() - self._today[0] < TODAY_TTL:
                return self._today[1]
            req = urllib.request.Request(TODAY_URL, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 (fixed https URL)
                raw = json.loads(resp.read(256 * 1024).decode("utf-8"))
            prompts = [dict(id=str(p.get("id", "")), text=str(p.get("text", ""))[:MAX_PROMPT])
                       for p in (raw.get("prompts") or []) if isinstance(p, dict) and p.get("text")]
            data = dict(dayNumber=raw.get("dayNumber"), prompts=prompts)
            self._today = (time.time(), data)
            return data


class AccessGuard:
    """Shared-mode access code check with a simple in-memory throttle on wrong guesses."""

    def __init__(self, code: str) -> None:
        self._code = code.encode("utf-8")
        self._lock = threading.Lock()
        self._fails: list[float] = []
        self._locked_until = 0.0

    def check(self, supplied: str | None) -> str:
        """Return "ok", "denied" or "locked"."""
        now = time.monotonic()
        with self._lock:
            if now < self._locked_until:
                return "locked"
            if supplied is not None and hmac.compare_digest(supplied.encode("utf-8"), self._code):
                return "ok"
            self._fails = [t for t in self._fails if now - t < FAIL_WINDOW] + [now]
            if len(self._fails) >= FAIL_LIMIT:
                self._locked_until, self._fails = now + LOCKOUT, []
            return "denied"


# -- HTTP -----------------------------------------------------------------------------------------------------
def make_handler(backend: Backend, guard: AccessGuard | None = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "krillion-ui/0.1"
        timeout = 10  # socket timeout (seconds) so a stalled client cannot pin a thread

        def _port(self) -> int:
            return self.server.server_address[1]

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in (f"127.0.0.1:{self._port()}", f"localhost:{self._port()}")

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is None or origin in (f"http://127.0.0.1:{self._port()}", f"http://localhost:{self._port()}")

        def _api_allowed(self) -> bool:
            """Shared mode: require the access code on an /api/* request; sends the refusal itself."""
            if guard is None:
                return True
            verdict = guard.check(self.headers.get("X-Access-Code"))
            if verdict == "ok":
                return True
            if verdict == "locked":
                self._json(429, error="too many wrong codes; wait a minute")
            else:
                time.sleep(DENY_DELAY)
                self._json(401, error="access code required")
            return False

        def log_message(self, fmt, *args):  # route the access log through logging
            LOG.debug("%s %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data=None, error: str | None = None) -> None:
            self._send(status, envelope(data, error))

        def do_GET(self):  # noqa: N802
            if not self._host_ok():
                return self._json(403, error="forbidden host")
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/") and not self._api_allowed():
                return None
            if path in STATIC_FILES:
                name, ctype = STATIC_FILES[path]
                return self._send(200, (STATIC / name).read_bytes(), ctype)
            if path == "/api/status":
                return self._json(200, backend.status())
            if path == "/api/today":
                try:
                    return self._json(200, backend.today())
                except Exception:  # noqa: BLE001
                    LOG.exception("today fetch failed")
                    return self._json(502, error="could not load today's prompts; paste them instead")
            return self._json(404, error="not found")

        def do_POST(self):  # noqa: N802
            if not self._host_ok() or (guard is None and not self._origin_ok()):
                return self._json(403, error="forbidden host or origin")
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/") and not self._api_allowed():
                return None
            routes = {"/api/rank": self._rank, "/api/replan": self._replan}
            if path not in routes:
                return self._json(404, error="not found")
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(415, error="send JSON (Content-Type: application/json)")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._json(400, error="bad Content-Length")
            if n <= 0 or n > MAX_BODY:
                return self._json(413, error=f"request body must be 1 to {MAX_BODY} bytes")
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._json(400, error="request body is not valid JSON")
            if backend.state != "ready":
                return self._json(503, error=f"the solver is {backend.state}; try again shortly")
            try:
                return self._json(200, routes[path](body))
            except (BadRequest, S.ServiceError) as e:
                return self._json(400, error=str(e))
            except Exception:  # noqa: BLE001
                LOG.exception("request %s failed", path)
                return self._json(500, error="the solver hit an internal error; see the server log")

        def _rank(self, body: dict) -> dict:
            req = validate_rank(body)
            svc = backend.service
            if req["mode"] == "daily":
                return svc.rank_daily(req["prompt"])
            return svc.rank_puffer(req["prompt"], req["used"], req["order"])

        def _replan(self, body: dict) -> dict:
            req = validate_replan(body)
            return backend.service.replan(req["session"], req["rejected"])

    return Handler


def serve(port: int, engine_factory, host: str = "127.0.0.1",
          shared: bool = False) -> tuple[ThreadingHTTPServer, Backend]:
    """Start the server (not yet serving). In shared mode the code is on the returned server as .access_code."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("the UI server binds to the loopback interface only")
    backend = Backend(engine_factory)
    code = (os.environ.get(CODE_ENV) or secrets.token_urlsafe(9)) if shared else None
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, AccessGuard(code) if code else None))
    httpd.access_code = code
    httpd.daemon_threads = True
    backend.start()
    return httpd, backend


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--shared", action="store_true",
                    help=f"require an access code (env {CODE_ENV} or generated) on /api/*, for a tunnel")
    args = ap.parse_args()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    httpd, _ = serve(args.port, S.RealEngine, shared=args.shared)
    if httpd.access_code:
        print(f"access code: {httpd.access_code}", flush=True)
        print("anyone with the tunnel link AND this code can use the solver", flush=True)
    LOG.info("serving http://127.0.0.1:%d/ (solver loading in the background)", httpd.server_address[1])
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
