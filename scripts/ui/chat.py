"""Terminal chat over the points6 solver (Daily Dive and Puffer Party), no browser, no server.

    .venv/Scripts/python.exe scripts/ui/chat.py [--mode daily|puffer]

Standard library only. Reuses SolverService directly. `run()` takes an input iterator and an output function,
so the command handling is testable with a stub engine (test_chat.py).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as SV  # noqa: E402  (importing starts nothing; only main() serves)
import solver_service as S  # noqa: E402

TIER_POINTS = {"plankton": 10, "tooclever": 15, "schooler": 30, "rare": 60, "deepcut": 85, "krillion": 100}
GAME_TARGET = 500
ROUNDS = 7
HELP = ("commands: /daily /puffer | daily: type a prompt, today, r (rejected), a <tier> (p t s r d k), n, list"
        " | puffer: type a question, <number> (used), u <answer>, safe, rare | help, quit")


@dataclass
class Chat:
    """All mutable chat state lives here; handlers mutate only this object."""
    service: object
    mode: str = "daily"
    color: bool = False
    fetch_today: object = None
    # daily
    sid: str | None = None
    prompt: str = ""
    current: dict | None = None
    tried: list = field(default_factory=list)     # rejected rows, in order
    rest: list = field(default_factory=list)      # remaining rows after the current try
    total: int = 0
    rounds_done: int = 0
    queue: list = field(default_factory=list)     # today's prompts still to play
    # puffer
    question: str = ""
    order: str = "safe"
    used: list = field(default_factory=list)
    plist: list = field(default_factory=list)


def _pct(v) -> str:
    return "  -  " if v is None else f"{100 * v:4.0f}%"


def _pts(v) -> str:
    return "  - " if v is None else f"{v:5.1f}"


def _bold(c: Chat, text: str) -> str:
    return f"\x1b[1m{text}\x1b[0m" if c.color else text


def daily_table(c: Chat) -> list[str]:
    """Rejected tries (x), the highlighted next try (>), then the rest in solver order."""
    lines = [f"  {'#':>2}  {'answer':<28} {'exp':>5} {'P(acc)':>6}  source"]
    entries = [("x", r) for r in c.tried] + ([(">", c.current)] if c.current else []) + [(" ", r) for r in c.rest]
    for n, (mark, r) in enumerate(entries, 1):
        line = f"{mark} {n:>2}  {r['answer'][:28]:<28} {_pts(r['expected_points'])} {_pct(r['p_accept']):>6}  {r['source']}"
        lines.append(_bold(c, line) if mark == ">" else line)
    return lines


def _info_line(info: dict) -> str:
    rules = f"rules {len(info['rules'])} ({info['n_rule_pass']} pass)" if info["rules"] else "no rule"
    return f"confidence: {info['confidence']} | {rules} | fact query: {info['fact_query'] or 'none'}"


def _show_total(c: Chat, out) -> None:
    out(f"game total {c.total} / {GAME_TARGET}  (round {c.rounds_done} of {ROUNDS} finished)")


def start_round(c: Chat, text: str, out) -> None:
    text = SV._text(text, "prompt", SV.MAX_PROMPT)
    res = c.service.rank_daily(text)
    rows = res["rows"]
    c.sid, c.prompt, c.tried = res["session"], res["prompt"], []
    c.current, c.rest = (rows[0], rows[1:]) if rows else (None, [])
    out(f"{c.prompt}  ({res['ms']:.0f} ms{', cached' if res['cached'] else ''})")
    out(_info_line(res["info"]))
    for line in daily_table(c):
        out(line)
    out("next try: r = rejected, a <tier> = accepted, n = skip" if c.current else "no candidates for this prompt")


def reject(c: Chat, out) -> None:
    if c.sid is None or c.current is None:
        raise S.ServiceError("no round in progress: type a prompt or 'today'")
    res = c.service.replan(c.sid, c.current["answer"])
    c.tried = c.tried + [c.current]
    c.current, c.rest = res["next"], res["rest"]
    for line in daily_table(c):
        out(line)
    if res["done"] or c.current is None:
        out("no tries left in this round (n = next round)")


def parse_tier(word: str) -> str:
    w = word.lower()
    hits = [t for t in TIER_POINTS if t.startswith(w)] if w else []
    if len(hits) != 1:
        raise S.ServiceError(f"unknown tier '{word}': use p t s r d k ({', '.join(TIER_POINTS)})")
    return hits[0]


def end_round(c: Chat, out, points: int = 0, tier: str | None = None) -> None:
    if c.sid is None:
        raise S.ServiceError("no round in progress")
    c.total += points
    c.rounds_done += 1
    c.sid, c.current, c.tried, c.rest = None, None, [], []
    out(f"{'accepted: ' + tier + ' +' + str(points) if tier else 'round skipped'}")
    _show_total(c, out)
    advance(c, out)


def advance(c: Chat, out) -> None:
    if c.queue:
        nxt, c.queue = c.queue[0], c.queue[1:]
        out(f"-- next prompt ({len(c.queue)} more after this)")
        start_round(c, nxt, out)
    else:
        out("type a prompt for the next round")


def load_today(c: Chat, out) -> None:
    data = c.fetch_today()
    prompts = [p["text"] for p in data.get("prompts", []) if p.get("text")]
    if not prompts:
        raise S.ServiceError("today's endpoint returned no prompts")
    out(f"today: day {data.get('dayNumber')}, {len(prompts)} prompts")
    c.queue = prompts
    advance(c, out)


def daily_command(c: Chat, line: str, out) -> None:
    low = line.lower()
    m = re.fullmatch(r"a\s+(\S+)", low)
    if low in ("r", "x"):
        reject(c, out)
    elif m:
        tier = parse_tier(m.group(1))
        end_round(c, out, TIER_POINTS[tier], tier)
    elif low == "a":
        raise S.ServiceError("a needs a tier: a p|t|s|r|d|k")
    elif low == "n":
        end_round(c, out)
    elif low == "list":
        for l in daily_table(c):
            out(l)
    elif low == "today":
        load_today(c, out)
    else:
        start_round(c, line, out)


# -- puffer ----------------------------------------------------------------------------------------------------
UNSURE_P = 0.6  # below this for the best answer, with no fact lookup behind it, say the list is a guess


def _puffer_warning(res: dict) -> str | None:
    """One line when the list is weak: no fact lookup and no answer the solver is fairly sure of."""
    rows, info = res.get("rows") or [], res.get("info") or {}
    best = max((float(r["p_accept"] or 0.0) for r in rows), default=0.0)
    if info.get("fact_query") or best >= UNSURE_P:
        return None
    return f"! unsure: no fact lookup for this question, best answer only {best:.0%} likely - check before typing"


def puffer_show(c: Chat, out) -> None:
    res = c.service.rank_puffer(c.question, c.used, c.order)
    c.plist = res["rows"]
    out(f"{c.question}  [{c.order}, {res['ms']:.0f} ms{', cached' if res['cached'] else ''}, used {res['n_used']}]")
    if warn := _puffer_warning(res):
        out(warn)
    for n, r in enumerate(c.plist, 1):
        out(f"{n:>2}. {r['answer'][:30]:<30} P={_pct(r['p_accept']).strip():>4}  pts={_pts(r['points_if_accepted']).strip()}")


def puffer_command(c: Chat, line: str, out) -> None:
    low = line.lower()
    if low.isdigit():
        n = int(low)
        if not 1 <= n <= len(c.plist):
            raise S.ServiceError(f"no item {n} in the list")
        c.used = c.used + [c.plist[n - 1]["answer"]]
        puffer_show(c, out)
    elif low in ("safe", "rare"):
        if not c.question:
            raise S.ServiceError("ask a question first")
        c.order = low
        puffer_show(c, out)
    elif low == "u" or low.startswith("u "):
        ans = SV._text(line[1:], "used answer", SV.MAX_ANSWER) if low != "u" else ""
        if not ans or not c.question:
            raise S.ServiceError("usage: u <answer> (after asking a question)")
        c.used = c.used + [ans]
        puffer_show(c, out)
    else:
        c.question, c.used = SV._text(line, "question", SV.MAX_PROMPT), []
        puffer_show(c, out)


# -- loop ------------------------------------------------------------------------------------------------------
def handle(c: Chat, line: str, out) -> bool:
    """Run one input line. Returns False to leave the chat."""
    line = " ".join(line.split())
    if not line:
        return True
    low = line.lower()
    if low in ("quit", "exit"):
        return False
    if low == "help":
        out(HELP)
    elif low in ("/daily", "/puffer"):
        c.mode = low[1:]
        out(f"mode: {c.mode}")
    elif line.startswith("/"):
        raise S.ServiceError(f"unknown command '{line.split()[0]}' (help lists them)")
    elif c.mode == "daily":
        daily_command(c, line, out)
    else:
        puffer_command(c, line, out)
    return True


def run(c: Chat, lines, out) -> None:
    """Drive the chat from any iterator of lines; every error is one friendly line and the loop continues."""
    out(HELP)
    for line in lines:
        try:
            if not handle(c, line, out):
                break
        except (SV.BadRequest, S.ServiceError) as e:
            out(f"! {e}")
        except Exception as e:  # noqa: BLE001 (keep the chat alive; show what failed)
            out(f"! {type(e).__name__}: {e}")
    out("bye")


def _stdin_lines(c: Chat):
    while True:
        try:
            yield input(f"{c.mode}> ")
        except EOFError:
            return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=SV.MODES, default="daily")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("loading solver...", flush=True)
    t0 = time.time()
    try:
        service = S.SolverService(S.RealEngine())
    except Exception as e:  # noqa: BLE001
        print(f"the solver could not load: {type(e).__name__}: {e}")
        return 1
    print(f"loaded in {time.time() - t0:.1f}s")
    chat = Chat(service, mode=args.mode, color=sys.stdout.isatty(), fetch_today=lambda: SV.Backend(None).today())
    try:
        run(chat, _stdin_lines(chat), print)
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
