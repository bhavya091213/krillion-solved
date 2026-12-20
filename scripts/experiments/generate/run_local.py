"""Generate Krillion answer candidates with a local llama.cpp server.

Usage:
    python run_local.py <arm> --variant meta|meta_ex|plain [--port 8080] [--limit N]

Calls the OpenAI-compatible chat endpoint of a running llama-server for every
prompt in the benchmark shards and writes
data/experiments/generate/out_<arm>/shard_XX.json  ({prompt_id: [candidates]})
plus out_<arm>/timing.json (per-prompt wall time and server token speeds).
Shards that already exist are skipped, so a run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "data" / "experiments" / "generate"
METAPROMPT = GEN / "meta" / "metaprompt.md"
SHARDS = 5
MAX_ANSWERS = 60
MAX_TOKENS = 700
TEMPERATURE = 0.3
TIMEOUT_S = 600

PLAIN_INSTRUCTION = (
    "Give up to 60 distinct valid answers to the word-game prompt below, "
    "favouring correct answers that few people would think of. "
    "Output one answer per line, best first, with no numbering or commentary."
)
OUTPUT_RULE = (
    "Output a plain list: up to 60 answers, one per line, best first. "
    "No numbering, bullets, headings or commentary."
)

NUMBER_RE = re.compile(r"^\s*(?:[-*\u2022\u2013]+|\(?\d{1,3}[.)\]:]|#+)\s*")


def render_examples(similar: list[dict]) -> str:
    lines = ["Similar past prompts and some of their answers "
             "(Krillion = the curator's favourite; deep cuts and rare = valid answers few players gave):"]
    for item in similar:
        parts = [f'- "{item.get("prompt", "")}"']
        for key, label in (("krillion", "Krillion"), ("deep_cuts", "deep cuts"), ("rare", "rare")):
            vals = item.get(key) or []
            if vals:
                parts.append(f"{label}: {', '.join(vals)}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_user_message(prompt: dict, variant: str) -> str:
    text = prompt["text"]
    if variant == "plain":
        return f"{PLAIN_INSTRUCTION}\n\nPrompt: {text}"
    meta = METAPROMPT.read_text(encoding="utf-8").strip()
    body = [meta, "", "---", ""]
    if variant == "meta_ex":
        body += [render_examples(prompt.get("similar_past_prompts", [])), ""]
    body += [f"Prompt: {text}", "", OUTPUT_RULE]
    # Gemma's chat template has no system role, so everything goes in one user turn.
    return "\n".join(body)


def parse_candidates(raw: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in raw.splitlines():
        cand = NUMBER_RE.sub("", line.strip())
        cand = cand.replace("**", "").replace("__", "").strip().strip('"\u201c\u201d').strip()
        if not cand or cand.endswith(":") or len(cand) > 80 or cand.startswith("```"):
            continue
        key = cand.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
        if len(out) >= MAX_ANSWERS:
            break
    return out


def call_server(port: int, user_msg: str) -> dict:
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_prompt(port: int, prompt: dict, variant: str) -> tuple[list[str], dict]:
    msg = build_user_message(prompt, variant)
    start = time.perf_counter()
    try:
        data = call_server(port, msg)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"  ! {prompt['id']}: {exc}", file=sys.stderr)
        return [], {"id": prompt["id"], "error": str(exc)}
    wall = time.perf_counter() - start
    raw = data["choices"][0]["message"].get("content") or ""
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    record = {
        "id": prompt["id"],
        "wall_s": round(wall, 2),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": timings.get("cache_n"),
        "gen_tok_s": round(timings.get("predicted_per_second", 0.0), 1),
        "prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 1),
        "finish": data["choices"][0].get("finish_reason"),
    }
    return parse_candidates(raw), record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--variant", choices=["meta", "meta_ex", "plain"], required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--limit", type=int, default=0, help="max prompts per shard (0 = all)")
    args = ap.parse_args()

    shard_dir = GEN / ("shards_ex" if args.variant == "meta_ex" else "shards_plain")
    out_dir = GEN / f"out_{args.arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_path = out_dir / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else []

    for i in range(SHARDS):
        out_path = out_dir / f"shard_{i:02d}.json"
        if out_path.exists():
            print(f"skip {out_path.name} (exists)")
            continue
        prompts = json.loads((shard_dir / f"shard_{i:02d}.json").read_text(encoding="utf-8"))
        if args.limit:
            prompts = prompts[: args.limit]
        result: dict[str, list[str]] = {}
        for p in prompts:
            cands, rec = run_prompt(args.port, p, args.variant)
            result = {**result, p["id"]: cands}
            timing = [*timing, {**rec, "n_cands": len(cands)}]
            print(f"  {p['id']}: {len(cands)} cands, {rec.get('wall_s')} s, {rec.get('gen_tok_s')} tok/s", flush=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        timing_path.write_text(json.dumps(timing, indent=1), encoding="utf-8")
        print(f"wrote {out_path}", flush=True)

    ok = [t for t in timing if "wall_s" in t]
    if ok:
        mean_wall = sum(t["wall_s"] for t in ok) / len(ok)
        mean_tps = sum(t["gen_tok_s"] for t in ok) / len(ok)
        print(f"{args.arm}: {len(ok)} prompts, {mean_wall:.1f} s/prompt, {mean_tps:.1f} gen tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
