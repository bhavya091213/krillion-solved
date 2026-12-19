"""Look at Krillion pages while signed in and record what they load.

For each URL: prints the visible text, the links and buttons, and every
/api/ call with the start of its response. Full API responses are written to
data/recon/ (git-ignored). Read-only: it clicks nothing.

Usage:  python scripts/recon.py URL [URL ...] [--chars 1500] [--headed]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from playwright.sync_api import Page, Response

from common import ROOT, SITE
from session import NotSignedInError, signed_in_context

RECON_DIR = ROOT / "data" / "recon"
SETTLE_MS = 4000
BODY_PREVIEW_CHARS = 700
# Account endpoints carry a purchase unlock token and personal history: never record them.
SENSITIVE_API_PARTS = ("/api/account/",)
ELEMENTS_JS = """() => [...document.querySelectorAll('a[href], button')].map(e =>
    (e.tagName === 'A' ? 'link ' + e.getAttribute('href') : 'button') + ' | ' +
    (e.innerText || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim().slice(0, 60))"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("urls", nargs="+")
    parser.add_argument("--chars", type=int, default=1500, help="visible text to print per page")
    parser.add_argument("--headed", action="store_true")
    return parser.parse_args()


def safe_name(url: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", url.replace(SITE, "")).strip("_")[:80] or "root"


def record_api(captured: list[dict], response: Response) -> None:
    if "/api/" not in response.url:
        return
    if any(part in response.url for part in SENSITIVE_API_PARTS):
        captured.append(
            {
                "method": response.request.method,
                "url": response.url,
                "status": response.status,
                "post": None,
                "body": "<withheld: account data>",
            }
        )
        return
    try:
        body = response.text()
    except Exception as exc:  # body unavailable (redirect, aborted request)
        body = f"<no body: {type(exc).__name__}>"
    captured.append(
        {
            "method": response.request.method,
            "url": response.url,
            "status": response.status,
            "post": response.request.post_data,
            "body": body,
        }
    )


def visit(page: Page, url: str, chars: int) -> None:
    captured: list[dict] = []

    def handler(response: Response) -> None:
        record_api(captured, response)

    page.on("response", handler)
    try:
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(SETTLE_MS)
        text = " ".join(page.locator("body").inner_text().split())
        elements = page.evaluate(ELEMENTS_JS)
    finally:
        page.remove_listener("response", handler)
    print(f"\n===== {url}\nTEXT: {text[:chars]}")
    print("ELEMENTS:")
    for element in list(dict.fromkeys(elements)):
        print(f"  {element}")
    print("API:")
    for call in captured:
        print(f"  {call['method']} {call['url']} -> {call['status']}")
        print(f"    {call['body'][:BODY_PREVIEW_CHARS]}")
    RECON_DIR.mkdir(parents=True, exist_ok=True)
    out = RECON_DIR / f"{safe_name(url)}_{int(time.time())}.json"
    out.write_text(json.dumps({"url": url, "text": text, "api": captured}, indent=1), encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        with signed_in_context(headless=not args.headed) as context:
            page = context.pages[0] if context.pages else context.new_page()
            for url in args.urls:
                visit(page, url if url.startswith("http") else SITE + url, args.chars)
    except NotSignedInError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
