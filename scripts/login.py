"""Capture a signed-in Krillion session.

Opens ordinary Google Chrome with a dedicated profile under .auth/ and the
Krillion account page. You sign in with Google yourself, by hand. Once the
account page shows you as signed in, the session (cookies + local storage) is
saved to .auth/storage_state.json for later scripts to reuse.

Nothing here types credentials or touches your everyday Chrome profile.

Usage:  python scripts/login.py [--port 9222] [--timeout 900]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import BrowserContext, Page, sync_playwright

from common import (
    ACCOUNT_HEADING,
    ACCOUNT_URL,
    AUTH_DIR,
    PROFILE_DIR,
    SIGN_IN_BUTTON_NAME,
    STORAGE_STATE,
    find_chrome,
)

POLL_SECONDS = 2
STABLE_POLLS_REQUIRED = 5
CDP_STARTUP_SECONDS = 30
GOOGLE_AUTH_HOST = "accounts.google.com"
SIGN_IN_PATTERN = re.compile(re.escape(SIGN_IN_BUTTON_NAME), re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=9222)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds to wait for sign-in")
    parser.add_argument(
        "--already-signed-in",
        action="store_true",
        help="save without waiting to see the Google sign-in page (profile is signed in already)",
    )
    return parser.parse_args()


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


def wait_for_cdp(port: int) -> str:
    endpoint = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + CDP_STARTUP_SECONDS
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{endpoint}/json/version", timeout=2):
                return endpoint
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    raise TimeoutError(f"Chrome did not open its debugging port {port} in time.")


def account_page_signed_in(page: Page) -> bool:
    """True when an account page is fully rendered and offers no sign-in button.

    Uses DOM-level locators on purpose: a consent dialog can hide the page from
    the accessibility tree, which makes role-based lookups miss the button.
    """
    if not page.url.startswith(ACCOUNT_URL):
        return False
    try:
        if page.evaluate("document.readyState") != "complete":
            return False
        if page.locator("h1, h2, h3, [role=heading]", has_text=ACCOUNT_HEADING).count() == 0:
            return False
        return page.locator("button", has_text=SIGN_IN_PATTERN).count() == 0
    except Exception as exc:  # page navigated or closed mid-check; try again next poll
        print(f"  (page busy: {type(exc).__name__})", flush=True)
        return False


def wait_for_sign_in(context: BrowserContext, timeout: int, require_google: bool) -> bool:
    """Wait until the Google flow was seen and the account page stays signed in."""
    deadline = time.monotonic() + timeout
    stable = 0
    seen_google = not require_google
    while time.monotonic() < deadline:
        pages = list(context.pages)
        if not seen_google and any(GOOGLE_AUTH_HOST in page.url for page in pages):
            seen_google = True
            print("Google sign-in page opened. Take your time.", flush=True)
        signed_in = seen_google and any(account_page_signed_in(page) for page in pages)
        stable = stable + 1 if signed_in else 0
        if stable >= STABLE_POLLS_REQUIRED:
            return True
        time.sleep(POLL_SECONDS)
    return False


def main() -> int:
    args = parse_args()
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    chrome = launch_chrome(args.port)
    try:
        endpoint = wait_for_cdp(args.port)
        print(
            "Chrome is open on the Krillion account page.\n"
            f"Click '{SIGN_IN_BUTTON_NAME}', sign in, and stay on {ACCOUNT_URL}.\n"
            f"Waiting up to {args.timeout}s...",
            flush=True,
        )
        with sync_playwright() as playwright:
            browser = playwright.chromium.connect_over_cdp(endpoint)
            context = browser.contexts[0]
            if not wait_for_sign_in(context, args.timeout, not args.already_signed_in):
                print("Timed out before a signed-in account page appeared. Nothing saved.")
                return 1
            context.storage_state(path=str(STORAGE_STATE))
            cookie_count = len(context.cookies("https://krillion.io"))
            print(f"Signed in. Saved session to {STORAGE_STATE} ({cookie_count} krillion.io cookies).")
            return 0
    except (FileNotFoundError, TimeoutError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    finally:
        chrome.terminate()


if __name__ == "__main__":
    sys.exit(main())
