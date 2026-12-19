"""Open a browser that is already signed in to Krillion.

Krillion signs in through Firebase, which keeps its token in the browser's
IndexedDB rather than in a cookie. The dedicated Chrome profile under
.auth/chrome-profile (created by login.py) therefore IS the stored sign-in, and
every script reuses that profile instead of a cookie file.

Only one browser can use the profile at a time.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from playwright.sync_api import BrowserContext, Page, sync_playwright

from common import ACCOUNT_URL, PROFILE_DIR, SIGN_OUT_PATTERN

SIGN_OUT_WAIT_MS = 20000
# Several games play in separate tabs; keep timers in non-front tabs running at full speed.
BACKGROUND_TAB_ARGS = (
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
)


class NotSignedInError(RuntimeError):
    """The saved profile is missing or no longer signed in."""


@contextmanager
def signed_in_context(headless: bool = True) -> Iterator[BrowserContext]:
    if not PROFILE_DIR.exists():
        raise NotSignedInError("No saved profile. Run: python scripts/login.py")
    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            str(PROFILE_DIR), channel="chrome", headless=headless, args=list(BACKGROUND_TAB_ARGS)
        )
        try:
            yield context
        finally:
            context.close()


def is_signed_in(page: Page) -> bool:
    """Open the account page and report whether a "Sign out" button appears."""
    page.goto(ACCOUNT_URL, wait_until="domcontentloaded")
    try:
        page.locator("button", has_text=SIGN_OUT_PATTERN).first.wait_for(
            state="attached", timeout=SIGN_OUT_WAIT_MS
        )
        return True
    except Exception as exc:  # timeout or navigation failure both mean "not confirmed"
        print(f"Sign-in not confirmed: {type(exc).__name__}")
        return False
