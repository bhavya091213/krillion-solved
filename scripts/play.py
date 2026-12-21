"""Play one dive with prepared guesses, then save its reveal.

    python scripts/play.py daily --guesses data/live/day-158.guesses.json
    python scripts/play.py archive --game 157 --guesses data/live/day-157.guesses.json

The guesses file maps a round id ("p1") or the prompt text to an ordered list
of answers. In each round the first guess is typed and submitted; if the round
stays open (the answer was not accepted) the next guess is tried, up to
--tries. A round with no guesses is left to run out.

    python scripts/play.py daily --guesses <name>.points3.guesses.json --adaptive <name>.points3.adaptive.npz --tries 16

--adaptive re-plans each round's next guess after every rejection (solve.py --policy points3 --adaptive src,
or solve.py --policy points5, whose file is played with points5_adaptive_play); a round without usable adaptive
data plays the fixed list.

Playing the daily dive uses up that day's game on the signed-in account.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from contextlib import contextmanager

from playwright.sync_api import Page, Response, Route, sync_playwright

from common import ROOT, SITE
from dive import INPUT_SELECTOR, PROGRESS_BUTTONS, _click_if_visible, _quietly, choose_archive_day
from session import signed_in_context

LIVE_DIR = ROOT / "data" / "live"
PRIVATE_API_PARTS = ("/api/account/",)
SETTLE_MS = 3500
STEP_MS = 400
AFTER_SUBMIT_MS = 1500
PLAY_TIMEOUT_SECONDS = 420
REVEAL_FETCH_TIMEOUT_MS = 120_000
IDLE_NUDGE_SECONDS = 8


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class Recorder:
    """Keeps the game's prompts, its reveal and every small API reply."""

    def __init__(self, page: Page) -> None:
        self.prompts: list[dict] = []
        self.reveal: dict | None = None
        self.replies: list[dict] = []
        page.on("response", self._on_response)
        page.route(lambda url: url.split("?")[0].endswith("/reveal"), self._on_reveal)

    def _on_response(self, response: Response) -> None:
        url = response.url.split("?")[0]
        if "/api/" not in url or url.endswith("/reveal") or any(p in url for p in PRIVATE_API_PARTS):
            return
        try:
            payload = response.json()
        except Exception:  # not JSON, or the body is gone: nothing to keep
            return
        if isinstance(payload, dict) and isinstance(payload.get("prompts"), list) and not self.prompts:
            self.prompts = payload["prompts"]
        self.replies.append({"url": url, "method": response.request.method, "status": response.status, "body": payload})

    def _on_reveal(self, route: Route) -> None:
        try:
            response = route.fetch(timeout=REVEAL_FETCH_TIMEOUT_MS)
        except Exception as exc:
            print(f"reveal fetch failed: {type(exc).__name__}")
            _quietly(route.abort)
            return
        try:
            if response.status == 200:
                self.reveal = response.json()
            _quietly(lambda: route.fulfill(response=response))
        finally:
            _quietly(response.dispose)


def current_round(page: Page, prompts: list[dict]) -> dict | None:
    """The prompt whose text is on screen right now, if any."""
    shown = normalise(page.locator("body").inner_text())
    matches = [p for p in prompts if normalise(p["text"]) in shown]
    return matches[-1] if matches else None


def guesses_for(prompt: dict, guesses: dict[str, list[str]]) -> list[str]:
    by_text = {normalise(k): v for k, v in guesses.items()}
    return guesses.get(prompt["id"]) or by_text.get(normalise(prompt["text"])) or []


class Adaptive:
    """Per-round adaptive guesses from solve.py --adaptive (scripts/live/points3_adaptive_play.py).

    next() returns the answer to type at try `index` of a round, or None to stop typing in that round. A round
    with no prepared data, or whose next_guess raises, falls back to the fixed list (answers not yet typed)."""

    def __init__(self, preps: dict, tries: int, mode: str | None = None, AP=None) -> None:
        if AP is None:
            import points3_adaptive_play as AP
        self.AP, self.preps, self.tries, self.mode = AP, preps, tries, mode
        self.states: dict[str, dict] = {}
        self.typed: dict[str, list[str]] = {}
        self.fallback: set[str] = set()
        # optional "text" key (newer solve.py files): also match a round by its normalised prompt text
        self.by_text = {normalise(str(p["text"])): rid for rid, p in preps.items() if "text" in p}

    def key(self, prompt: dict) -> str:
        """The prepared round for this prompt: by id, else by normalised text (as guesses_for), else the id."""
        if prompt["id"] in self.preps:
            return prompt["id"]
        return self.by_text.get(normalise(prompt["text"]), prompt["id"])

    def _fixed(self, rid: str, options: list[str], why: str) -> str | None:
        if rid not in self.fallback:
            self.fallback.add(rid)
            print(f"{rid}: adaptive off for this round ({why}); using the fixed guesses", flush=True)
        done = self.typed.setdefault(rid, [])
        return next((o for o in options if o not in done), None)

    def next(self, rid: str, index: int, options: list[str]) -> str | None:
        if index >= self.tries:
            return None
        if rid in self.fallback or rid not in self.preps:
            answer = self._fixed(rid, options, "no prepared data")
        else:
            try:
                st = self.states.get(rid)
                if st is None:
                    prep = self.preps[rid]
                    mode = self.mode or str(prep.get("mode", "src"))
                    st = self.states[rid] = self.AP.start_from({**prep, "tries": self.tries}, mode)
                answer = self.AP.next_guess(st, None if index == 0 else "rejected")
            except Exception as exc:  # never crash mid-game: finish the round with the fixed list
                answer = self._fixed(rid, options, f"{type(exc).__name__}: {exc}")
            else:
                done = self.typed.get(rid, [])
                if answer is None:  # re-planner gave up with tries left: keep going with the fixed list
                    if any(o not in done for o in options):
                        answer = self._fixed(rid, options, "re-planner stopped with tries left")
                elif not isinstance(answer, str) or not answer:
                    answer = self._fixed(rid, options, f"re-planner answer {answer!r} is not a non-empty string")
                elif answer in done:
                    answer = self._fixed(rid, options, f"re-planner repeated {answer!r}")
        if answer is not None:
            self.typed.setdefault(rid, []).append(answer)
        return answer


def load_adaptive(path: Path, tries: int | None, mode: str | None) -> tuple[Adaptive | None, int | None]:
    """Adaptive guesser from a .adaptive.npz (None if missing or unreadable) and the try budget: --tries if
    given, else the budget the file was solved for."""
    try:
        sys.path.append(str(Path(__file__).parent / "live"))
        import points3_adaptive_play as AP
        t0 = time.perf_counter()
        preps = AP.load(path)
        if any(str(p.get("kind", "")) == "points5" for p in preps.values()):  # solve.py --policy points5
            import points5_adaptive_play as AP  # its own update model and fixed first guess
        file_tries = max(int(p["tries"]) for p in preps.values())
        print(f"adaptive: {len(preps)} rounds from {path} in {1000 * (time.perf_counter() - t0):.0f} ms "
              f"(solved for {file_tries} tries)", flush=True)
    except Exception as exc:
        print(f"adaptive file {path} not usable ({type(exc).__name__}: {exc}); playing the fixed guesses", flush=True)
        return None, tries
    tries = file_tries if tries is None else tries
    why = warm_models(AP, preps, mode)
    if why is not None:  # the file's try budget still applies to the fixed lists
        print(f"adaptive off for the whole game ({why}); playing the fixed guesses", flush=True)
        return None, tries
    return Adaptive(preps, tries, mode, AP), tries


_WARM_FAILED: dict[str, str] = {}  # module name -> reason a model load failed (never retried in this process)


def warm_models(AP, preps: dict, mode: str | None) -> str | None:
    """Load the update model(s) the rounds' modes need now, before the browser opens (a first load inside a timed
    round took 25 s). None when ready (or no model needed), else why not; a failure is cached per module."""
    if not any((mode or str(p.get("mode", "src"))) == "learned" for p in preps.values()):
        return None  # same mode rule as Adaptive.next: only "learned" needs a model
    name = getattr(AP, "__name__", "adaptive")
    if name in _WARM_FAILED:
        return _WARM_FAILED[name]
    t0 = time.perf_counter()
    try:
        if hasattr(AP, "booster"):  # points5 / points6 files: one model per history
            for history in sorted({str(p.get("history", "all")) for p in preps.values()}):
                AP.booster(history)
        else:
            AP._booster()  # points3 files
    except Exception as exc:
        _WARM_FAILED[name] = f"update model not loadable: {type(exc).__name__}: {exc}"
        return _WARM_FAILED[name]
    print(f"adaptive: update model ready in {1000 * (time.perf_counter() - t0):.0f} ms", flush=True)
    return None


def play(page: Page, recorder: Recorder, guesses: dict[str, list[str]], tries: int,
         adaptive: Adaptive | None = None) -> list[dict]:
    typed: list[dict] = []
    used: dict[str, int] = {}
    started = idle_since = time.monotonic()
    while recorder.reveal is None:
        now = time.monotonic()
        if now - started > PLAY_TIMEOUT_SECONDS:
            raise RuntimeError(f"no reveal after {PLAY_TIMEOUT_SECONDS}s")
        clicked = any(_click_if_visible(page, text) for text in PROGRESS_BUTTONS)
        box = page.locator(INPUT_SELECTOR)
        if box.count() > 0:
            idle_since = now
            prompt = current_round(page, recorder.prompts)
            if prompt is not None:
                options = guesses_for(prompt, guesses)
                index = used.get(prompt["id"], 0)
                if adaptive is not None:  # reaching here again in the same round: the last guess was rejected
                    answer = adaptive.next(adaptive.key(prompt), index, options)
                else:
                    answer = options[index] if index < min(tries, len(options)) else None
                if answer is not None:
                    used[prompt["id"]] = index + 1
                    try:
                        box.first.fill(answer, timeout=2000)
                        box.first.press("Enter", timeout=2000)
                        typed.append({"round": prompt["id"], "text": prompt["text"], "try": index + 1, "answer": answer})
                        print(f"{prompt['id']} try {index + 1}: {answer}", flush=True)
                    except Exception as exc:  # the round closed while typing
                        print(f"{prompt['id']}: could not type ({type(exc).__name__})", flush=True)
                    page.wait_for_timeout(AFTER_SUBMIT_MS)
                    continue
        elif clicked:
            idle_since = now
        elif now - idle_since > IDLE_NUDGE_SECONDS:
            _click_if_visible(page, re.compile(r"^\s*1\s+NAME", re.IGNORECASE))
            idle_since = now
        page.wait_for_timeout(STEP_MS)
    return typed


@contextmanager
def signed_out_context(headless: bool = True):
    """A throwaway browser with no profile: no cookies, no sign-in."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=headless)
        try:
            yield browser.new_context()
        finally:
            browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("daily", "unlimited", "archive"))
    parser.add_argument("--game", type=int, help="unlimited game number or archive day")
    parser.add_argument("--guesses", type=Path, required=True)
    parser.add_argument("--tries", type=int, default=None,
                        help="guesses per round (default 3; with --adaptive the budget it was solved for)")
    parser.add_argument("--adaptive", type=Path, help="<name>.adaptive.npz from solve.py --adaptive: re-plan "
                        "after each rejection; --guesses stays the fallback")
    parser.add_argument("--adaptive-mode", choices=("src", "learned", "fixed"),
                        help="override the mode stored in the adaptive file")
    parser.add_argument("--name", help="output name under data/live (default: from source and game)")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--signed-out", action="store_true", help="play in a fresh browser without the saved sign-in")
    args = parser.parse_args()
    if args.source != "daily" and args.game is None:
        parser.error(f"{args.source} needs --game")

    guesses = json.loads(args.guesses.read_text(encoding="utf-8"))
    adaptive = None
    if args.adaptive is not None:  # loaded before the browser opens, never during a timed round
        adaptive, args.tries = load_adaptive(args.adaptive, args.tries, args.adaptive_mode)
    if args.tries is None:
        args.tries = 3
    urls = {"daily": SITE, "unlimited": f"{SITE}/unlimited/classic?game={args.game}", "archive": f"{SITE}/archive"}
    url = urls[args.source]
    name = args.name or ("daily" if args.source == "daily" else f"{args.source}-{args.game}")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)

    opener = signed_out_context if args.signed_out else signed_in_context
    with opener(headless=not args.headed) as context:
        page = context.pages[0] if context.pages else context.new_page()
        recorder = Recorder(page)
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(SETTLE_MS)
        if args.source == "archive":
            choose_archive_day(page, args.game)
        try:
            typed = play(page, recorder, guesses, args.tries, adaptive)
        finally:
            (LIVE_DIR / f"{name}.replies.json").write_text(json.dumps(recorder.replies, indent=1), encoding="utf-8")
        (LIVE_DIR / f"{name}.typed.json").write_text(json.dumps(typed, indent=1), encoding="utf-8")
        (LIVE_DIR / f"{name}.reveal.json").write_text(json.dumps(recorder.reveal), encoding="utf-8")
    print(f"saved {name}.typed.json, {name}.replies.json, {name}.reveal.json in {LIVE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
