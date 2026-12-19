"""Check that the saved Krillion sign-in still works.

Opens the saved Chrome profile headless, loads the account page, and reports
whether the site treats us as signed in. Exit code 0 = yes.

Usage:  python scripts/check_auth.py
"""

from __future__ import annotations

import sys

from session import NotSignedInError, is_signed_in, signed_in_context


def main() -> int:
    try:
        with signed_in_context(headless=True) as context:
            page = context.pages[0] if context.pages else context.new_page()
            signed_in = is_signed_in(page)
    except NotSignedInError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not signed_in:
        print("NOT signed in: run scripts/login.py again.")
        return 1
    print("Signed in: the saved profile works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
