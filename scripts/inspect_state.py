"""Print what the saved session contains, without printing any secret values.

Usage:  python scripts/inspect_state.py
"""

from __future__ import annotations

import json
import sys
import time

from common import STORAGE_STATE


def main() -> int:
    if not STORAGE_STATE.exists():
        print("No saved session. Run: python scripts/login.py", file=sys.stderr)
        return 2
    state = json.loads(STORAGE_STATE.read_text(encoding="utf-8"))
    now = time.time()
    print("Cookies:")
    for cookie in state.get("cookies", []):
        expires = cookie.get("expires", -1)
        life = "session-only" if expires < 0 else f"{(expires - now) / 86400:.1f} days left"
        print(
            f"  {cookie['domain']}  {cookie['name']}  httpOnly={cookie.get('httpOnly')}  "
            f"sameSite={cookie.get('sameSite')}  value_len={len(cookie.get('value', ''))}  {life}"
        )
    print("Local storage:")
    for origin in state.get("origins", []):
        keys = [item["name"] for item in origin.get("localStorage", [])]
        print(f"  {origin['origin']}: {keys}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
