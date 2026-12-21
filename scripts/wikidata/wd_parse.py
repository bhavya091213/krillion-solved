"""Entity JSON -> compact record. Runs inside the parser worker processes.

The dump is untrusted data: each line is parsed as JSON text with orjson and only plain values
(strings, numbers) are copied out. Nothing in it is ever evaluated.
"""

from __future__ import annotations

import orjson

from wd_schema import (AUX_PROPS, DESC_LEN, ITEM_PROPS, MAX_VALUES, MAX_VALUES_BY_PROP, QUANTITY_PROPS, TEXT_PROPS,
                       TIME_PROPS, UNIT_TABLE, arrow_schema, aux_columns, main_columns)

_ENTITY_URI = "http://www.wikidata.org/entity/Q"


def _rank_sorted(stmts: list) -> list:
    """Non-deprecated statements, preferred first (stable)."""
    keep = [s for s in stmts if s.get("rank") != "deprecated"]
    return [s for s in keep if s.get("rank") == "preferred"] + [s for s in keep if s.get("rank") != "preferred"]


def _dv(stmt: dict):
    snak = stmt.get("mainsnak") or {}
    if snak.get("snaktype") != "value":
        return None
    return (snak.get("datavalue") or {}).get("value")


def _item_values(stmts: list, cap: int = MAX_VALUES) -> list[int] | None:
    out: list[int] = []
    seen = set()
    for s in _rank_sorted(stmts):
        v = _dv(s)
        if not isinstance(v, dict) or v.get("entity-type") != "item":
            continue
        n = v.get("numeric-id")
        if not isinstance(n, int):
            i = v.get("id")
            if not (isinstance(i, str) and i[:1] == "Q" and i[1:].isdigit()):
                continue
            n = int(i[1:])
        if n in seen or n < 0 or n >= 2**32:
            continue
        seen.add(n)
        out.append(n)
        if len(out) >= cap:
            break
    return out or None


def _year(t) -> int | None:
    if not isinstance(t, str) or len(t) < 2:
        return None
    sign = -1 if t[0] == "-" else 1
    body = t[1:] if t[0] in "+-" else t
    y = body.split("-", 1)[0]
    if not y.isdigit():
        return None
    y = sign * int(y)
    return y if -2**31 < y < 2**31 else None


def _pit(stmt: dict) -> int:
    """Point-in-time qualifier (P585) as a sortable number, or -inf-ish when absent."""
    for q in (stmt.get("qualifiers") or {}).get("P585", ()):
        v = (q.get("datavalue") or {}).get("value")
        if isinstance(v, dict):
            t = v.get("time")
            if isinstance(t, str):
                y = _year(t)
                if y is not None:
                    md = t[1:].split("-")
                    try:
                        return y * 10000 + int(md[1]) * 100 + int(md[2][:2])
                    except (IndexError, ValueError):
                        return y * 10000
    return -(2**62)


def _pick(stmts: list):
    """Preferred rank, else most recent with a P585 qualifier, else the first."""
    keep = [s for s in stmts if s.get("rank") != "deprecated" and _dv(s) is not None]
    if not keep:
        return None
    pref = [s for s in keep if s.get("rank") == "preferred"]
    pool = pref or keep
    dated = [s for s in pool if _pit(s) > -(2**62)]
    if dated:
        return max(dated, key=_pit)
    return pool[0]


def _quantity(prop: str, stmts: list) -> float | None:
    units = UNIT_TABLE.get(prop)
    cands = []
    for s in stmts:
        v = _dv(s)
        if not isinstance(v, dict) or "amount" not in v:
            continue
        u = v.get("unit", "1")
        uq = int(u[len(_ENTITY_URI):]) if isinstance(u, str) and u.startswith(_ENTITY_URI) and u[len(_ENTITY_URI):].isdigit() else None
        if units is not None and uq not in units:
            continue
        cands.append((s, units[uq] if units is not None else 1.0))
    if not cands:
        return None
    best = _pick([c[0] for c in cands])
    if best is None:
        return None
    factor = next(f for s, f in cands if s is best)
    try:
        return float(_dv(best)["amount"]) * factor
    except (TypeError, ValueError):
        return None


def _time(stmts: list) -> int | None:
    best = _pick([s for s in stmts if isinstance(_dv(s), dict)])
    return _year(_dv(best).get("time")) if best is not None else None


def _texts(stmts: list) -> list[str] | None:
    out = []
    for s in _rank_sorted(stmts):
        v = _dv(s)
        if isinstance(v, dict) and v.get("language") in ("en", "en-gb", "en-us") and isinstance(v.get("text"), str):
            if v["text"] not in out:
                out.append(v["text"])
    return out[:MAX_VALUES] or None


def _lang_value(d: dict, *langs: str) -> str | None:
    for lang in langs:
        v = d.get(lang)
        if isinstance(v, dict) and isinstance(v.get("value"), str):
            return v["value"]
    return None


def _aliases(d: dict) -> list[str] | None:
    out: list[str] = []
    for lang in ("en", "mul"):
        for a in d.get(lang, ()) or ():
            v = a.get("value") if isinstance(a, dict) else None
            if isinstance(v, str) and v not in out:
                out.append(v)
    return out[:MAX_VALUES] or None


def _any_label(labels: dict) -> str | None:
    for v in labels.values():
        if isinstance(v, dict) and isinstance(v.get("value"), str):
            return v["value"]
    return None


def parse_entity(ent: dict):
    """Return ("main", row) | ("aux", row) | None. Rows are tuples in column order."""
    if ent.get("type") != "item":
        return None
    qid = ent.get("id")
    if not (isinstance(qid, str) and qid[:1] == "Q" and qid[1:].isdigit()):
        return None
    q = int(qid[1:])
    labels = ent.get("labels") or {}
    claims = ent.get("claims") or {}
    sitelinks = ent.get("sitelinks") or {}
    label = _lang_value(labels, "en", "mul")
    enwiki = (sitelinks.get("enwiki") or {}).get("title")
    enwiki = enwiki if isinstance(enwiki, str) else None
    if label is None and enwiki is None:
        return ("aux", (q, _any_label(labels), *(_item_values(claims.get(p, ())) for p in AUX_PROPS)))
    desc = _lang_value(ent.get("descriptions") or {}, "en", "mul")
    row = [q, label if label is not None else enwiki, _aliases(ent.get("aliases") or {}),
           desc[:DESC_LEN] if desc else None, enwiki, min(len(sitelinks), 65535)]
    row += [_item_values(claims[p], MAX_VALUES_BY_PROP.get(p, MAX_VALUES)) if p in claims else None
            for p in ITEM_PROPS]
    row += [_quantity(p, claims[p]) if p in claims else None for p in QUANTITY_PROPS]
    row += [_time(claims[p]) if p in claims else None for p in TIME_PROPS]
    row += [_texts(claims[p]) if p in claims else None for p in TEXT_PROPS]
    return ("main", tuple(row))


def parse_batch(blob: bytes):
    """Parse a blob of complete dump lines. Returns (main_cols, aux_cols, n_lines, n_bad)."""
    mcols = main_columns()
    acols = aux_columns()
    main_rows, aux_rows = [], []
    n_lines = n_bad = 0
    for line in blob.split(b"\n"):
        if not line:
            continue
        n_lines += 1
        line = line.rstrip(b"\r ,")
        if line in (b"[", b"]", b""):
            continue
        try:
            ent = orjson.loads(line)
            res = parse_entity(ent) if isinstance(ent, dict) else None
        except (orjson.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
            n_bad += 1
            continue
        if res is None:
            continue
        (main_rows if res[0] == "main" else aux_rows).append(res[1])
    main = {c: list(v) for c, v in zip(mcols, zip(*main_rows))} if main_rows else {c: [] for c in mcols}
    aux = {c: list(v) for c, v in zip(acols, zip(*aux_rows))} if aux_rows else {c: [] for c in acols}
    return to_table(main, "main"), to_table(aux, "aux"), blob.count(b"\n"), n_bad


def to_table(cols: dict, kind: str):
    """Build the Arrow table in the worker so the main process only concatenates and writes."""
    import pyarrow as pa
    schema = arrow_schema(kind)
    return pa.Table.from_arrays([pa.array(cols[f.name], type=f.type) for f in schema], schema=schema)
