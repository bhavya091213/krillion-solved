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
data plays the fixed list. Each re-plan is made for the tries that still fit in the round (round_clock.py), so a
slow site shortens the plan instead of cutting off its safe end.

Playing the daily dive uses up that day's game on the signed-in account.

--signed-out plays in a throwaway browser. Such a game has no reveal: it ends once the site has answered
/api/today/complete (plus a short wait for the day's answer counts), and <name>.reveal.json holds null.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

from contextlib import contextmanager

from playwright.sync_api import Page, Request, Response, Route, sync_playwright

from common import ROOT, SITE
from daily_ledger import write_json_atomic
from dive import INPUT_SELECTOR, PROGRESS_BUTTONS, _click_if_visible, _quietly, choose_archive_day
from round_clock import RoundClock
from session import signed_in_context

LIVE_DIR = ROOT / "data" / "live"
PRIVATE_API_PARTS = ("/api/account/",)
SETTLE_MS = 3500
STEP_MS = 400
AFTER_SUBMIT_MS = 1500  # pause after an accepted answer; also the longest wait for a submit request to appear
PENDING_MAX_MS = 6000  # longest wait for the reply to a submit that was sent: no second answer goes in meanwhile
PENDING_LOOK_MS = 250  # after AFTER_SUBMIT_MS, how often to look whether the round on screen changed
MIN_SUBMIT_SPACING_MS = 300  # between two submit requests, whatever the try budget
REPLY_POLL_MS = 25
REJECT_SETTLE_MS = 200  # after a rejection the round stays open: only let the page clear its input
TYPE_TIMEOUT_MS = 500  # short, so a box that closes mid-type is not waited for into the next round
POPULARITY_GRACE_SECONDS = 10
PLAY_TIMEOUT_SECONDS = 420
REVEAL_FETCH_TIMEOUT_MS = 120_000
IDLE_NUDGE_SECONDS = 8
ANSWER_KEY = "answer"  # the field of a submit request that holds the answer


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [text for child in children for text in _strings(child)]


def carries_answer(request: Request, answer: str | None) -> bool | None:
    """Whether a submit request holds this typed answer; None if its body cannot tell (unreadable, or no answer
    field and no matching text), so that a changed request format never turns our own tries into the page's."""
    try:
        body = json.loads(request.post_data or "")
    except Exception:  # no body, or not JSON
        return None
    if answer is None or not isinstance(body, dict):
        return None
    if normalise(answer) in {normalise(text) for text in _strings(body)}:
        return True
    return False if isinstance(body.get(ANSWER_KEY), str) else None


def stub_reply(request: Request, status: int | None, error: str, sent: dict | None) -> dict:
    """Stands in for a reply that could not be read, so that the result is marked uncertain."""
    tag = {"round": sent["round"], "auto": sent["auto"]} if sent is not None else {}
    return {"url": request.url.split("?")[0], "method": request.method, "status": status, "body": None,
            "error": error, **tag}


class Recorder:
    """Keeps the game's prompts, its reveal, what was typed and every small API reply."""

    def __init__(self, page: Page) -> None:
        self.prompts: list[dict] = []
        self.reveal: dict | None = None
        self.replies: list[dict] = []
        self.round: str | None = None  # the round on screen, set by play()
        self.entering = False  # True from pressing Enter until that answer's request is seen (or given up on)
        self.answer: str | None = None  # the answer being entered
        self.typed: list[dict] = []  # filled by play(), kept here so it survives an exception
        # one per answer sent: {request, round, accepted (None until judged), auto, at, replied}
        self.submits: list[dict] = []
        page.on("request", self._on_request)
        page.on("requestfailed", self._on_failed)
        page.on("response", self._on_response)
        page.route(lambda url: url.split("?")[0].endswith("/reveal"), self._on_reveal)

    def _on_request(self, request: Request) -> None:
        if request.method == "POST" and request.url.split("?")[0].endswith("/submit"):
            # the page sends one submit by itself when a round's clock runs out: that is not a try
            ours = self.entering and carries_answer(request, self.answer) is not False
            self.submits.append({"request": request, "round": self.round, "accepted": None, "auto": not ours,
                                 "at": time.monotonic(), "replied": False})
            if ours:
                self.entering = False

    def _sent(self, request: Request) -> dict | None:
        return next((s for s in self.submits if s["request"] == request), None)

    def _on_failed(self, request: Request) -> None:
        sent = self._sent(request)
        if sent is not None and not sent["replied"]:
            sent["replied"] = True
            self.replies.append(stub_reply(request, None, "request failed", sent))

    def _on_response(self, response: Response) -> None:
        url = response.url.split("?")[0]
        if "/api/" not in url or url.endswith("/reveal") or any(p in url for p in PRIVATE_API_PARTS):
            return
        sent = self._sent(response.request)
        try:
            payload = response.json()
        except Exception:  # not JSON, or the body is gone: only the replies that make up the result leave a trace
            if sent is not None or url.endswith("/complete"):
                self.replies.append(stub_reply(response.request, response.status, "unreadable reply", sent))
            if sent is not None:
                sent["replied"] = True
            return
        if isinstance(payload, dict) and isinstance(payload.get("prompts"), list) and not self.prompts:
            self.prompts = payload["prompts"]
        reply = {"url": url, "method": response.request.method, "status": response.status, "body": payload}
        if sent is not None:  # matched by request, so a late reply never counts for a later answer
            reply["round"], reply["auto"] = sent["round"], sent["auto"]
            verdict = payload.get("accepted") if isinstance(payload, dict) and response.status == 200 else None
            sent["accepted"] = verdict if isinstance(verdict, bool) else None
            sent["replied"] = True
        self.replies.append(reply)

    def all_replies(self) -> list[dict]:
        """The replies to save: those received, and a stub for each submit that was never answered."""
        return [*self.replies, *(stub_reply(s["request"], None, "no reply", s) for s in self.submits if not s["replied"])]

    def has_reply(self, ending: str) -> bool:
        return any(r["status"] == 200 and r["url"].endswith(ending) for r in self.replies)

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


def fixed_guess(options: list[str], done: list[str], tries: int, fit: int | None) -> str | None:
    """The next unused guess of a solver's fixed list. The list ends in its safe answers, so when the clock (fit)
    leaves one more try, the last unused guess within the budget is played instead of the next one."""
    unused = [o for o in options[:tries] if o not in done] or [o for o in options if o not in done]
    if not unused:
        return None
    return unused[-1] if fit is not None and fit <= 1 else unused[0]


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

    def _fixed(self, rid: str, options: list[str], why: str, fit: int | None) -> str | None:
        if rid not in self.fallback:
            self.fallback.add(rid)
            print(f"{rid}: adaptive off for this round ({why}); using the fixed guesses", flush=True)
        return fixed_guess(options, self.typed.setdefault(rid, []), self.tries, fit)

    def next(self, rid: str, index: int, options: list[str], fit: int | None = None) -> str | None:
        """fit: how many more tries the round's clock allows (None = no limit)."""
        if index >= self.tries:
            return None
        if rid in self.fallback or rid not in self.preps:
            answer = self._fixed(rid, options, "no prepared data", fit)
        else:
            try:
                st = self.states.get(rid)
                if st is None:
                    prep = self.preps[rid]
                    mode = self.mode or str(prep.get("mode", "src"))
                    st = self.states[rid] = self.AP.start_from({**prep, "tries": self.tries}, mode)
                if fit is not None:
                    st["fit"] = fit
                answer = self.AP.next_guess(st, None if index == 0 else "rejected")
            except Exception as exc:  # never crash mid-game: finish the round with the fixed list
                answer = self._fixed(rid, options, f"{type(exc).__name__}: {exc}", fit)
            else:
                done = self.typed.get(rid, [])
                if answer is None:  # re-planner gave up with tries left: keep going with the fixed list
                    if any(o not in done for o in options):
                        answer = self._fixed(rid, options, "re-planner stopped with tries left", fit)
                elif not isinstance(answer, str) or not answer:
                    answer = self._fixed(rid, options, f"re-planner answer {answer!r} is not a non-empty string", fit)
                elif answer in done:
                    answer = self._fixed(rid, options, f"re-planner repeated {answer!r}", fit)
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


def wait_for_verdict(page: Page, recorder: Recorder, sent_before: int, round_id: str) -> bool | None:
    """The site's verdict on the answer just entered: accepted, rejected, or None if there is none. Once the submit
    is on its way the wait goes on (up to PENDING_MAX_MS) while its round is on screen, so that a slow reply never
    leads to a second submit."""
    for waited in range(0, PENDING_MAX_MS, REPLY_POLL_MS):
        sent = next((s for s in recorder.submits[sent_before:] if not s.get("auto")), None)
        if sent is not None and (sent["accepted"] is not None or sent.get("replied")):
            return sent["accepted"]
        if waited >= AFTER_SUBMIT_MS:
            if sent is None:
                return None
            if waited % PENDING_LOOK_MS == 0 and not still_shown(page, recorder, round_id):
                return None
        page.wait_for_timeout(REPLY_POLL_MS)
    return None


def still_shown(page: Page, recorder: Recorder, round_id: str) -> bool:
    """The round's prompt is on screen (its input box may be hidden while a reply is pending)."""
    prompt = current_round(page, recorder.prompts)
    return prompt is not None and prompt["id"] == round_id


def spacing_wait_ms(recorder: Recorder, now: float) -> int:
    """How long to hold the next answer back so that submits are MIN_SUBMIT_SPACING_MS apart."""
    sent_at = recorder.submits[-1].get("at") if recorder.submits else None
    return 0 if sent_at is None else max(0, math.ceil(MIN_SUBMIT_SPACING_MS - 1000 * (now - sent_at)))


def round_won(recorder: Recorder, round_id: str) -> bool:
    """An answer of this round was accepted (even if the reply came late): nothing more may be typed in it."""
    return any(s["round"] == round_id and s["accepted"] for s in recorder.submits)


def on_screen(page: Page, recorder: Recorder, round_id: str) -> bool:
    return page.locator(INPUT_SELECTOR).count() > 0 and still_shown(page, recorder, round_id)


def enter_answer(page: Page, recorder: Recorder, round_id: str, answer: str) -> bool:
    """Type and submit an answer; False if its round is no longer the one on screen (nothing is submitted)."""
    if not on_screen(page, recorder, round_id):
        return False
    box = page.locator(INPUT_SELECTOR).first
    box.fill(answer, timeout=TYPE_TIMEOUT_MS)
    if not on_screen(page, recorder, round_id):  # the round turned over while the text went in
        box.fill("", timeout=TYPE_TIMEOUT_MS)
        return False
    recorder.round, recorder.answer, recorder.entering = round_id, answer, True
    box.press("Enter", timeout=TYPE_TIMEOUT_MS)
    return True


def signed_out_finished(recorder: Recorder, completed_at: float | None, now: float) -> bool:
    """A signed-out game is over once /complete has answered and the answer counts came (or the grace ran out)."""
    if completed_at is None:
        return False
    return recorder.has_reply("/api/answer-popularity") or now - completed_at > POPULARITY_GRACE_SECONDS


def play(page: Page, recorder: Recorder, guesses: dict[str, list[str]], tries: int,
         adaptive: Adaptive | None = None, expect_reveal: bool = True, safe_tail: bool = False) -> list[dict]:
    """safe_tail: the fixed lists end in their safe answers (a solver's list whose adaptive file could not be used),
    so without `adaptive` they are played with fixed_guess. Other lists, such as the popularity replay's (best
    expected points first), are played in order."""
    typed = recorder.typed
    picked: dict[str, list[str]] = {}
    used: dict[str, int] = {}
    clock = RoundClock()
    completed_at: float | None = None
    started = idle_since = time.monotonic()
    while recorder.reveal is None:
        now = time.monotonic()
        if now - started > PLAY_TIMEOUT_SECONDS:
            missing = "reveal" if expect_reveal else "end of game"
            raise RuntimeError(f"no {missing} after {PLAY_TIMEOUT_SECONDS}s")
        if not expect_reveal:
            if completed_at is None and recorder.has_reply("/complete"):
                completed_at = now
            if signed_out_finished(recorder, completed_at, now):
                break
        clicked = any(_click_if_visible(page, text) for text in PROGRESS_BUTTONS)
        box = page.locator(INPUT_SELECTOR)
        if box.count() > 0:
            idle_since = now
            prompt = current_round(page, recorder.prompts)
            if prompt is not None:
                recorder.round = prompt["id"]
                clock.seen(prompt["id"], now)
            if prompt is not None and not round_won(recorder, prompt["id"]):
                rid = prompt["id"]
                options = guesses_for(prompt, guesses)
                index, fit = used.get(rid, 0), clock.fit(rid, time.monotonic())
                if adaptive is not None:  # reaching here again in the same round: the last guess was rejected
                    answer = adaptive.next(adaptive.key(prompt), index, options, fit)
                elif safe_tail:
                    done = picked.setdefault(rid, [])
                    answer = fixed_guess(options, done, tries, fit) if index < tries else None
                    if answer is not None:
                        done.append(answer)
                else:
                    answer = options[index] if index < min(tries, len(options)) else None
                if answer is not None:
                    used[rid] = index + 1
                    hold = spacing_wait_ms(recorder, time.monotonic())
                    if hold > 0:
                        page.wait_for_timeout(hold)
                    sent_before, entered_at = len(recorder.submits), time.monotonic()
                    try:
                        entered = enter_answer(page, recorder, rid, answer)
                    except Exception as exc:  # the round closed while typing
                        recorder.entering = False
                        print(f"{rid}: could not type ({type(exc).__name__})", flush=True)
                        page.wait_for_timeout(REJECT_SETTLE_MS)
                        continue
                    if not entered:
                        print(f"{rid}: round closed before try {index + 1}", flush=True)
                        page.wait_for_timeout(REJECT_SETTLE_MS)
                        continue
                    clock.sent(rid, entered_at)
                    print(f"{rid} try {index + 1}: {answer}", flush=True)
                    verdict = wait_for_verdict(page, recorder, sent_before, rid)
                    recorder.entering = False  # Enter sent nothing: a later submit is the page's own
                    typed.append({"round": rid, "text": prompt["text"], "try": index + 1, "answer": answer,
                                  "accepted": verdict, "fit": fit, "at_ms": round(1000 * (entered_at - started)),
                                  "reply_ms": round(1000 * (time.monotonic() - entered_at))})
                    if verdict:
                        page.wait_for_timeout(AFTER_SUBMIT_MS)
                    elif verdict is False:
                        page.wait_for_timeout(REJECT_SETTLE_MS)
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
            play(page, recorder, guesses, args.tries, adaptive, expect_reveal=not args.signed_out,
                 safe_tail=args.adaptive is not None)
        finally:
            write_json_atomic(LIVE_DIR / f"{name}.typed.json", recorder.typed)
            write_json_atomic(LIVE_DIR / f"{name}.replies.json", recorder.all_replies())
        (LIVE_DIR / f"{name}.reveal.json").write_text(json.dumps(recorder.reveal), encoding="utf-8")
    print(f"saved {name}.typed.json, {name}.replies.json, {name}.reveal.json in {LIVE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
