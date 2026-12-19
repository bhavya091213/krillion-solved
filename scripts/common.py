"""Shared paths and constants for the Krillion scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUTH_DIR = ROOT / ".auth"
PROFILE_DIR = AUTH_DIR / "chrome-profile"
STORAGE_STATE = AUTH_DIR / "storage_state.json"

SITE = "https://krillion.io"
ACCOUNT_URL = f"{SITE}/account"
# The account page shows this button only while signed out.
SIGN_IN_BUTTON_NAME = "Continue with Google"
ACCOUNT_HEADING = "My Krillion"

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)


def find_chrome() -> Path:
    for candidate in CHROME_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Google Chrome was not found in the usual install locations."
    )
