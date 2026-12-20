"""Play one dive with prepared guesses, then save its reveal.

    python scripts/play.py daily --guesses data/live/day-158.guesses.json
    python scripts/play.py archive --game 157 --guesses data/live/day-157.guesses.json

The guesses file maps a round id ("p1") or the prompt text to an ordered list
of answers. In each round the first guess is typed and submitted; if the round
stays open (the answer was not accepted) the next guess is tried, up to
--tries. A round with no guesses is left to run out.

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


def play(page: Page, recorder: Recorder, guesses: dict[str, list[str]], tries: int) -> list[dict]:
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
                if index < min(tries, len(options)):
                    used[prompt["id"]] = index + 1
                    answer = options[index]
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
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--name", help="output name under data/live (default: from source and game)")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--signed-out", action="store_true", help="play in a fresh browser without the saved sign-in")
    args = parser.parse_args()
    if args.source != "daily" and args.game is None:
        parser.error(f"{args.source} needs --game")

    guesses = json.loads(args.guesses.read_text(encoding="utf-8"))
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
            typed = play(page, recorder, guesses, args.tries)
        finally:
            (LIVE_DIR / f"{name}.replies.json").write_text(json.dumps(recorder.replies, indent=1), encoding="utf-8")
        (LIVE_DIR / f"{name}.typed.json").write_text(json.dumps(typed, indent=1), encoding="utf-8")
        (LIVE_DIR / f"{name}.reveal.json").write_text(json.dumps(recorder.reveal), encoding="utf-8")
    print(f"saved {name}.typed.json, {name}.replies.json, {name}.reveal.json in {LIVE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
