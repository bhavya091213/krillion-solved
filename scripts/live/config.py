"""Paths and knobs shared by the live solver (scripts/live/*).

Threads are capped at 4 (shared machine). Everything is local: no network, no downloads.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data" / "dataset"
EXP = ROOT / "data" / "experiments"
LIVE = ROOT / "data" / "live"
CACHE = LIVE / "cache"
MODELS = ROOT / "data" / "models" / "final"
THREADS = 4

for _p in (SCRIPTS, SCRIPTS / "experiments" / "wikidepth", SCRIPTS / "experiments" / "surprise",
           SCRIPTS / "experiments" / "combine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# candidate generation defaults (tuned by recall.py on development prompts, see the wiki page)
K_PROMPTS = 40          # answers of the k most similar past prompts
N_POOL = 20000          # plus the N pool strings closest to the prompt embedding
MAX_CANDIDATES = 10000  # final cap after the cheap pre-rank (best neighbour-prompt similarity + 0.02 x votes)
