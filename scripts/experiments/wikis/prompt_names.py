"""List capitalised names (franchise / show / game / band candidates) in dev prompt TEXTS only.

Answers are not read. Prints the most frequent capitalised runs with an example prompt.
Run: .venv/Scripts/python.exe scripts/experiments/wikis/prompt_names.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
from cov_common import dev_prompts  # noqa: E402

_RUN = re.compile(r"(?:[A-Z0-9][\w'’:!.&-]*)(?:\s+(?:of|the|and|&|[A-Z0-9][\w'’:!.&-]*))*")
_SKIP = {"Name", "A", "An", "The", "US", "U.S.", "UK", "I", "TV", "NFL", "NBA", "MLB", "NHL", "TikTok"}


def names(text: str) -> list[str]:
    body = re.sub(r"^Name\s+", "", text.strip())
    out = []
    for m in _RUN.finditer(body):
        s = m.group(0).strip(" .:!")
        s = re.sub(r"\s+(of|the|and|&)$", "", s)
        if s and s not in _SKIP and not s.isdigit():
            out.append(s)
    return out


def main() -> None:
    cnt, ex = Counter(), {}
    for p in dev_prompts():
        for n in set(names(p["text"])):
            cnt[n] += 1
            ex.setdefault(n, p["text"])
    for n, c in cnt.most_common(int(sys.argv[1]) if len(sys.argv) > 1 else 150):
        print(f"{c:3d}  {n:35s} | {ex[n][:70]}")


if __name__ == "__main__":
    main()
