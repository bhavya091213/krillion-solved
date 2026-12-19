# krillion-solved

Predicting the "one in a Krillion" answer for [krillion.io](https://krillion.io) prompts.

Status: research and data-access setup. See [docs/research.md](docs/research.md).

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Uses the installed Google Chrome, so no Playwright browser download is needed.

## Sign in once

```powershell
.venv\Scripts\python scripts\login.py
```

Chrome opens with a separate profile. Sign in with Google by hand and stay on
the account page until Chrome closes.

Krillion signs in through Firebase, which keeps its token in the browser's
IndexedDB, not in a cookie. So the profile folder `.auth/chrome-profile` is the
stored sign-in, and scripts reuse it through `scripts/session.py`. It is
git-ignored. It also holds a Google sign-in, so treat that folder like a
password.

```powershell
.venv\Scripts\python scripts\check_auth.py
```

confirms the saved sign-in still works. Only one browser can use the profile at
a time.

## Collect answer sets

```powershell
.venv\Scripts\python scripts\scrape.py archive --start 1 --end 10 --max 10
```

```powershell
.venv\Scripts\python scripts\scrape.py unlimited --max 5
```

For each game not saved yet, the scraper opens it in the signed-in browser,
types nothing, lets each round's clock run out (about 3 minutes per dive), and
saves the reveal the site then loads: every accepted answer for each of the
seven prompts, with its tier. Files land in `data/reveals/<source>/` and saved
games are skipped on the next run.

Side effects on the account: each scraped day is recorded as a 0-point replay
in the logbook, and that 0 score is sent to the site's stats.

## Ground rules

- `.auth/` and `data/` never go into git.
- Play pages at human pace. This is a one-person site.
