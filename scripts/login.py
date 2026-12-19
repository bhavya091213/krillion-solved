"""Sign in to Krillion once, in a dedicated Chrome profile.

Opens ordinary Google Chrome with its own profile under .auth/chrome-profile
and the Krillion account page. You sign in with Google yourself, by hand. Once
the account page shows a "Sign out" button, Chrome is closed cleanly so the
profile keeps the sign-in. Later scripts reuse that profile (see session.py).

Nothing here types credentials or touches your everyday Chrome profile.

Usage:  python scripts/login.py [--port 9222] [--timeout 1800]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from common import (
    ACCOUNT_URL,
    PROFILE_DIR,
    SIGN_IN_BUTTON_NAME,
    SIGN_OUT_PATTERN,
    find_chrome,
)

POLL_SECONDS = 2
STABLE_POLLS_REQUIRED = 3
CDP_STARTUP_SECONDS = 30
CHROME_EXIT_SECONDS = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=9222)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for sign-in")
    return parser.parse_args()


def cdp_is_up(endpoint: str) -> bool:
    try:
        with urllib.request.urlopen(f"{endpoint}/json/version", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        return False


def launch_chrome(port: int) -> subprocess.Popen:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            str(find_chrome()),
            f"--user-data-dir={PROFILE_DIR}",
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            "--no-first-run",
            "--no-default-browser-check",
            ACCOUNT_URL,
        ]
    )


def wait_for_cdp(endpoint: str) -> None:
    deadline = time.monotonic() + CDP_STARTUP_SECONDS
    while time.monotonic() < deadline:
        if cdp_is_up(endpoint):
            return
        time.sleep(0.5)
    raise TimeoutError(f"Chrome did not open its debugging port at {endpoint} in time.")


def account_page_signed_in(page: Page) -> bool:
    """True when a rendered account page shows a "Sign out" button.

    Uses a DOM-level locator on purpose: a consent dialog can hide the page
    from the accessibility tree, which makes role-based lookups miss buttons.
    """
    if not page.url.startswith(ACCOUNT_URL):
        return False
    try:
        return page.locator("button", has_text=SIGN_OUT_PATTERN).count() > 0
    except Exception as exc:  # page navigated or closed mid-check; try again next poll
        print(f"  (page busy: {type(exc).__name__})", flush=True)
        return False


def wait_for_sign_in(context: BrowserContext, timeout: int) -> bool:
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        signed_in = any(account_page_signed_in(page) for page in list(context.pages))
        stable = stable + 1 if signed_in else 0
        if stable >= STABLE_POLLS_REQUIRED:
            return True
        time.sleep(POLL_SECONDS)
    return False


def close_chrome_cleanly(browser: Browser) -> None:
    """Ask Chrome to quit itself so the profile is flushed to disk."""
    try:
        browser.new_browser_cdp_session().send("Browser.close")
    except Exception as exc:  # the connection drops as Chrome exits; that is expected
        print(f"  (Chrome closing: {type(exc).__name__})", flush=True)


def main() -> int:
    args = parse_args()
    endpoint = f"http://127.0.0.1:{args.port}"
    chrome = None
    try:
        if cdp_is_up(endpoint):
            # Never attach to a browser we did not start: it could be an everyday profile.
            print(
                f"Something is already listening on port {args.port}. "
                "Close that browser or pass a different --port.",
                file=sys.stderr,
            )
            return 2
        chrome = launch_chrome(args.port)
        wait_for_cdp(endpoint)
        print(
            f"Click '{SIGN_IN_BUTTON_NAME}' on {ACCOUNT_URL}, sign in, and stay on that page.\n"
            f"Waiting up to {args.timeout}s...",
            flush=True,
        )
        with sync_playwright() as playwright:
            browser = playwright.chromium.connect_over_cdp(endpoint)
            signed_in = wait_for_sign_in(browser.contexts[0], args.timeout)
            close_chrome_cleanly(browser)
        if not signed_in:
            print("Timed out before a signed-in account page appeared.")
            return 1
        print(f"Signed in. The sign-in is kept in {PROFILE_DIR}.")
        return 0
    except (FileNotFoundError, TimeoutError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        if chrome is not None:
            try:
                chrome.wait(timeout=CHROME_EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                chrome.terminate()


if __name__ == "__main__":
    sys.exit(main())
