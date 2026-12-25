"""How many more tries fit in the round on screen (used by play.py; pure arithmetic, no browser).

    clock = RoundClock()
    clock.seen("p1", now)       # the round's input box is on screen (only the first call per round counts)
    clock.fit("p1", now)        # floor((time left - safety) / time per try), at least 0
    clock.sent("p1", now)       # a try went in; two in the same round give one measured time per try

The time per try is the median of the last RECENT gaps between consecutive tries of a round, and never below
MIN_TRY_S. The game starts with RECENT made-up gaps at the usual pace (USUAL_TRY_S). So one or two stalls among
RECENT tries cost only the time they took (it is gone from the time left) and say nothing about later tries or
rounds, while RECENT // 2 + 1 = 3 slow replies in a row are taken as the site's pace. The time since the last try
counts as a gap as soon as it is longer than the median, so the third slow reply already shortens the plan for the
next try. All times are seconds on one monotonic clock.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median

ROUND_S = 25.0  # length of a round
SAFETY_S = 2.0  # the box can be seen a little after the round began, and the last try needs its reply
MIN_TRY_S = 0.3  # play.py's floor between two submits
USUAL_TRY_S = 0.33  # measured live on day 163: 0.33 s per rejected try, steady
RECENT = 5  # odd, so that the median is one of the gaps


class RoundClock:
    def __init__(self, round_s: float = ROUND_S, safety_s: float = SAFETY_S, min_try_s: float = MIN_TRY_S) -> None:
        self.round_s, self.safety_s, self.min_try_s = round_s, safety_s, min_try_s
        self.began: dict[str, float] = {}
        self.last: tuple[str, float] | None = None
        self.gaps: deque[float] = deque([USUAL_TRY_S] * RECENT, maxlen=RECENT)

    def seen(self, rid: str, now: float) -> None:
        self.began.setdefault(rid, now)

    def sent(self, rid: str, now: float) -> None:
        if self.last is not None and self.last[0] == rid:
            self.gaps.append(now - self.last[1])
        self.last = (rid, now)

    def try_seconds(self, running_s: float = 0.0) -> float:
        """running_s: how long the last try of the round on screen has taken so far."""
        usual = median(self.gaps)
        if running_s > usual:
            usual = median([*self.gaps, running_s][-RECENT:])
        return max(self.min_try_s, usual)

    def fit(self, rid: str, now: float) -> int:
        left = self.round_s - self.safety_s - (now - self.began.get(rid, now))
        running = now - self.last[1] if self.last is not None and self.last[0] == rid else 0.0
        return max(0, math.floor(left / self.try_seconds(running) + 1e-9))
