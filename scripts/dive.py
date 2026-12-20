"""Drive one Krillion dive in the browser until the site loads its reveal.

After a dive is finished the page requests .../reveal, which lists every
accepted answer for each of the seven prompts with its tier. We do not need
answers to get there: nothing is typed and each round's clock runs out.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, Response, Route
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from common import SITE

INPUT_SELECTOR = "input.ds-input"
DAY_BUTTON_PATTERN = re.compile(r"#(\d+)")
NEXT_PAGE_ARROW = "→"
PREVIOUS_PAGE_ARROW = "←"
CALENDAR_PAGE_TURNS = 20
CLICK_TIMEOUT_MS = 2000
PAGE_SETTLE_MS = 3500
STEP_MS = 700
DIVE_TIMEOUT_SECONDS = 420
NUDGE_AFTER_SECONDS = 8
REVEAL_FETCH_TIMEOUT_MS = 120_000
PROGRESS_BUTTONS = ("SURFACE", "DESCEND", "BEGIN DESCENT")


class DiveError(RuntimeError):
    """The dive could not be driven to its reveal."""


@dataclass(frozen=True)
class Source:
    """Where a game lives: its page, its API prefix, and how to open game N."""

    name: str
    page_path: str
    api_prefix: str
    uses_calendar: bool

    def page_url(self, game: int) -> str:
        if self.uses_calendar:
            return SITE + self.page_path
        return f"{SITE}{self.page_path}?game={game}"

    def api_url(self, game: int) -> str:
        return f"{SITE}{self.api_prefix}/{game}"


SOURCES = {
    "archive": Source("archive", "/archive", "/api/archive", uses_calendar=True),
    "unlimited": Source("unlimited", "/unlimited/classic", "/api/unlimited", uses_calendar=False),
}


@dataclass
class Capture:
    """What the page loaded for one game."""

    meta: dict | None = None
    reveal: dict | None = None
    errors: list[str] = field(default_factory=list)


def _click_if_visible(page: Page, text: str | re.Pattern[str]) -> bool:
    """Click a visible button by its text. False if it is absent or just vanished."""
    button = page.locator("button:visible", has_text=text)
    if button.count() == 0:
        return False
    try:
        button.first.click(force=True, timeout=CLICK_TIMEOUT_MS)
        return True
    except PlaywrightTimeoutError:
        return False


def _record(url: str, status: int, read_text, capture: Capture) -> None:
    if status != 200:
        capture.errors.append(f"{url}: HTTP {status}")
        return
    try:
        payload = json.loads(read_text())
    except Exception as exc:  # non-JSON or aborted response; reported by step()
        detail = str(exc).splitlines()[0][:200] if str(exc) else ""
        capture.errors.append(f"{url}: {type(exc).__name__} {detail}".rstrip())
        return
    if not isinstance(payload, dict):
        capture.errors.append(f"{url}: unexpected JSON shape")
    elif url.endswith("/reveal"):
        capture.reveal = payload
    else:
        capture.meta = payload


def _quietly(action) -> None:
    """Run a browser call whose failure (tab already closed or crashed) changes nothing."""
    try:
        action()
    except PlaywrightError:
        pass


def _listen(page: Page, source: Source, game: int, capture: Capture):
    """Record the game's prompts and its reveal as the page loads them.

    The reveal is carried through a route rather than read from the response
    event: the largest ones (tens of MB) are evicted from Chrome's response
    buffer before their body can be read there. The route passes the page's
    own request through unchanged and hands the page the same response.
    """
    game_url = source.api_url(game)
    reveal_url = f"{game_url}/reveal"

    def on_response(response: Response) -> None:
        if response.url.split("?")[0] == game_url:
            _record(game_url, response.status, response.text, capture)

    def on_reveal(route: Route) -> None:
        try:
            response = route.fetch(timeout=REVEAL_FETCH_TIMEOUT_MS)
        except Exception as exc:
            capture.errors.append(f"{reveal_url}: {type(exc).__name__}")
            _quietly(route.abort)
            return
        try:
            _record(reveal_url, response.status, response.text, capture)
            _quietly(lambda: route.fulfill(response=response))
        finally:
            _quietly(response.dispose)  # else the driver keeps every body until exit

    def is_reveal(url: str) -> bool:
        return url.split("?")[0] == reveal_url

    page.on("response", on_response)
    page.route(is_reveal, on_reveal)
    return on_response, is_reveal, on_reveal


def choose_archive_day(page: Page, day: int) -> None:
    """Pick a day in the archive calendar, paging towards it as needed."""
    if not _click_if_visible(page, "CHOOSE A DIFFERENT DAY"):
        raise DiveError("Archive page has no 'choose a different day' button.")
    page.wait_for_timeout(1500)
    target = re.compile(rf"#{day}(?!\d)")
    for _ in range(CALENDAR_PAGE_TURNS):
        if _click_if_visible(page, target):
            page.wait_for_timeout(2000)
            return
        labels = page.locator("button:visible", has_text=DAY_BUTTON_PATTERN).all_inner_texts()
        shown = [int(m.group(1)) for m in map(DAY_BUTTON_PATTERN.search, labels) if m]
        if not shown:
            raise DiveError("Archive calendar shows no days.")
        arrow = NEXT_PAGE_ARROW if day > max(shown) else PREVIOUS_PAGE_ARROW
        if not _click_if_visible(page, arrow):
            raise DiveError(f"Archive calendar has no '{arrow}' button to reach day #{day}.")
        page.wait_for_timeout(STEP_MS)
    raise DiveError(f"Day #{day} was not found in the archive calendar.")


def _nudge_reveal(page: Page) -> None:
    """On a finished dive's summary, open the first round to make the page load the reveal."""
    _click_if_visible(page, re.compile(r"^\s*1\s+NAME", re.IGNORECASE))


def _reveal_failure(capture: Capture) -> str | None:
    failures = [error for error in capture.errors if "/reveal" in error]
    return "; ".join(failures) if failures else None


class DiveRun:
    """One game playing out in one tab. Call open() once, then step() until it returns True.

    Split into small steps so several tabs can be advanced in turn by one loop.
    """

    def __init__(self, page: Page, source: Source, game: int) -> None:
        self.page = page
        self.source = source
        self.game = game
        self.label = f"{source.name} #{game}"
        self.capture = Capture()
        self.started = time.monotonic()
        self._idle_since = self.started
        self._on_response, self._is_reveal, self._on_reveal = _listen(
            page, source, game, self.capture
        )

    def open(self) -> None:
        self.page.goto(self.source.page_url(self.game), wait_until="domcontentloaded")
        self.page.wait_for_timeout(PAGE_SETTLE_MS)
        if self.source.uses_calendar:
            choose_archive_day(self.page, self.game)
        self.started = self._idle_since = time.monotonic()

    def step(self) -> bool:
        """Advance the dive a little. True once the reveal has been captured."""
        if self.capture.reveal is not None:
            return True
        failure = _reveal_failure(self.capture)
        if failure:
            raise DiveError(f"{self.label}: reveal request failed ({failure}).")
        now = time.monotonic()
        if now - self.started > DIVE_TIMEOUT_SECONDS:
            seen = "; ".join(self.capture.errors) or "no request errors"
            raise DiveError(f"{self.label}: no reveal after {DIVE_TIMEOUT_SECONDS}s ({seen}).")
        clicked = any(_click_if_visible(self.page, text) for text in PROGRESS_BUTTONS)
        round_open = self.page.locator(INPUT_SELECTOR).count() > 0  # its clock is running
        if clicked or round_open:
            self._idle_since = now
        elif now - self._idle_since > NUDGE_AFTER_SECONDS:
            _nudge_reveal(self.page)
            self._idle_since = now
        return False

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def close(self) -> None:
        self.page.remove_listener("response", self._on_response)
        _quietly(lambda: self.page.unroute(self._is_reveal, self._on_reveal))
