"""Stream-parse a MediaWiki SQL dump (gzip, MySQL INSERT statements) as data only.

The dump is untrusted input: nothing in it is executed. Column order is read from its CREATE TABLE block,
then one compiled regex per table pulls the wanted columns out of every `(...)` tuple, so a row costs one C-level
regex match. Works for both dump layouts (one huge INSERT line, or one tuple per line).

    for lt_id, ns, title in rows(path, ["lt_id", "lt_namespace", "lt_title"]): ...
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Iterator

_COL = re.compile(rb"^\s*`(\w+)`\s+(\w+)")
_STR = rb"'(?:[^'\\]|\\.)*'"
_ANY = rb"(?:" + _STR + rb"|NULL|-?[0-9][0-9.eE+-]*)"
_UNESC = {b"\\'": b"'", b'\\"': b'"', b"\\\\": b"\\", b"\\n": b"\n", b"\\r": b"\r", b"\\t": b"\t", b"\\0": b"\0"}
_ESC = re.compile(rb"\\.")


def columns(path: Path) -> list[str]:
    """Column names in CREATE TABLE order."""
    cols: list[str] = []
    with gzip.open(path, "rb") as h:
        inside = False
        for line in h:
            if line.startswith(b"CREATE TABLE"):
                inside = True
                continue
            if inside:
                m = _COL.match(line)
                if m:
                    cols.append(m.group(1).decode())
                elif line.lstrip().startswith((b"PRIMARY", b"KEY", b"UNIQUE", b")")):
                    return cols
    raise ValueError(f"no CREATE TABLE in {path}")


def tuple_regex(cols: list[str], want: list[str]) -> re.Pattern:
    parts = [b"(" + _ANY + b")" if c in want else _ANY for c in cols]
    return re.compile(rb"\(" + rb",".join(parts) + rb"\)")


def decode(v: bytes) -> str | int | None:
    if v == b"NULL":
        return None
    if v[:1] == b"'":
        s = v[1:-1]
        if b"\\" in s:
            s = _ESC.sub(lambda m: _UNESC.get(m.group(0), m.group(0)[1:]), s)
        return s.decode("utf-8", "replace")
    try:
        return int(v)
    except ValueError:
        return v.decode()


def parse_lines(lines, cols: list[str], want: list[str], raw: bool = False) -> Iterator[tuple]:
    """Tuples of the wanted columns (in `want` order) from INSERT lines. raw=True leaves bytes undecoded."""
    rx = tuple_regex(cols, want)
    order = [w for w in cols if w in want]
    perm = [order.index(w) for w in want]
    for line in lines:
        if not (line.startswith(b"INSERT") or line.startswith(b"(")):
            continue
        for m in rx.finditer(line):
            g = m.groups()
            vals = [g[i] for i in perm]
            yield tuple(vals) if raw else tuple(decode(v) for v in vals)


def rows(path: Path, want: list[str], raw: bool = False) -> Iterator[tuple]:
    cols = columns(path)
    missing = [w for w in want if w not in cols]
    if missing:
        raise ValueError(f"{path.name}: no columns {missing} (has {cols})")
    with gzip.open(path, "rb") as h:
        yield from parse_lines(h, cols, want, raw)
