"""Check that the saved Krillion session still works.

Loads .auth/storage_state.json into a headless Chrome, opens the account page,
and reports whether the site treats us as signed in. Exit code 0 = signed in.

Usage:  python scripts/check_auth.py
"""

from __future__ import annotations

import re
import sys

from playwright.sync_api import sync_playwright

from common import ACCOUNT_HEADING, ACCOUNT_URL, SIGN_IN_BUTTON_NAME, STORAGE_STATE

SETTLE_MS = 3000


def main() -> int:
    if not STORAGE_STATE.exists():
        print("No saved session. Run: python scripts/login.py", file=sys.stderr)
        return 2
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            context = browser.new_context(storage_state=str(STORAGE_STATE))
            page = context.new_page()
            page.goto(ACCOUNT_URL, wait_until="networkidle")
            page.get_by_role("heading", name=ACCOUNT_HEADING).first.wait_for()
            page.wait_for_timeout(SETTLE_MS)
            pattern = re.compile(re.escape(SIGN_IN_BUTTON_NAME), re.IGNORECASE)
            signed_out = page.locator("button", has_text=pattern).count() > 0
        finally:
            browser.close()
    if signed_out:
        print("NOT signed in: the saved session has expired. Run scripts/login.py again.")
        return 1
    print("Signed in: the saved session works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
