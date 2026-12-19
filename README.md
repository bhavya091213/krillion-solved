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

Chrome opens with a separate profile. Sign in with Google by hand. The session
is saved to `.auth/storage_state.json`, which is git-ignored.

```powershell
.venv\Scripts\python scripts\check_auth.py
```

confirms the saved session still works.

## Ground rules

- `.auth/` and `data/` never go into git.
- Play pages at human pace. This is a one-person site.
