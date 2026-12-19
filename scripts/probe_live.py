"""Describe where the open Chrome (from login.py) keeps Krillion's sign-in.

Prints names only: cookie names, storage keys, database names. No values.

Usage:  python scripts/probe_live.py [--port 9222]
"""

from __future__ import annotations

import argparse
import sys

from playwright.sync_api import sync_playwright

from common import SITE

STORAGE_PROBE_JS = """async () => ({
    localStorage: Object.keys(localStorage),
    sessionStorage: Object.keys(sessionStorage),
    indexedDB: (await indexedDB.databases()).map(d => d.name),
    frames: [...document.querySelectorAll('iframe')].map(f => (f.src || '').split('?')[0]),
})"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=9222)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{args.port}")
        context = browser.contexts[0]
        for page in context.pages:
            print(f"PAGE {page.url.split('?')[0]}")
            if page.url.startswith(SITE):
                for name, values in page.evaluate(STORAGE_PROBE_JS).items():
                    print(f"  {name}: {values}")
        for cookie in context.cookies():
            print(
                f"COOKIE {cookie['domain']} {cookie['name']} httpOnly={cookie.get('httpOnly')} "
                f"sameSite={cookie.get('sameSite')} partitioned={bool(cookie.get('partitionKey'))}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
