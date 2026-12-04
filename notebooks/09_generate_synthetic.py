"""Phase 3/4: generate synthetic Arabic messages with few-shot prompts (Gemini + Groq).

  pilot: python notebooks/09_generate_synthetic.py --mode pilot
  full : python notebooks/09_generate_synthetic.py --mode full --generators gemini,gptoss --per-class 1500

One thread per generator; every request is appended to data/synthetic/generated_<mode>.jsonl as
soon as it returns, and requests already done are skipped, so the script can be re-run to resume.
"""
import argparse
import json
import math
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.augment.prompts import GEN_SYSTEM, generation_prompt  # noqa: E402
from src.augment.providers import MODELS, Client  # noqa: E402
from src.augment.taxonomy import CATEGORIES, CATEGORY_BY_KEY, LENGTHS, target_per_cell  # noqa: E402

TEMPERATURE = 0.8  # as in the Few-Shot augmentation paper
SEEDS_PER_PROMPT = 3
MAX_CALLS = 3
# Groq counts max_tokens toward the 8000 tokens/minute free-tier limit, so prompt + max_tokens must
# stay below it or the request is refused as "too large" (seen with Qwen at 8192).
# Qwen: 92 successful replies used at most 1967 output tokens, so 2600 leaves headroom while letting
# two requests share a minute (at 5000 every request waited ~85 s for budget).
MAX_TOKENS = {"gemini": 16384, "gptoss": 6000, "allam": 3500, "qwen": 2600}

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["pilot", "full"], required=True)
ap.add_argument("--generators", default=None, help="comma list of: " + ",".join(MODELS))
ap.add_argument("--categories", default=None, help="comma list (default: pilot=account_alert,bank_notice; full=all)")
ap.add_argument("--per-class", type=int, default=1500, help="full mode: target messages per class, before filtering")
ap.add_argument("--limit", type=int, default=None, help="stop each generator after this many new requests")
args = ap.parse_args()

# Gemini was overloaded (503 on every model, 80 s per reply) on 2026-11-29, so both default
# generators are on Groq but from different model families (OpenAI gpt-oss and Alibaba Qwen).
gens = (args.generators or ("gptoss,qwen,allam" if args.mode == "pilot" else "gptoss,qwen")).split(",")
cats = [CATEGORY_BY_KEY[k] for k in args.categories.split(",")] if args.categories else (
    [CATEGORY_BY_KEY["account_alert"], CATEGORY_BY_KEY["bank_notice"]] if args.mode == "pilot" else CATEGORIES
)
out_path = ROOT / f"data/synthetic/generated_{args.mode}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)

real = pd.read_csv(ROOT / "data/seeds/real_clean.csv").set_index("row_id")
seeds = pd.read_csv(ROOT / "data/seeds/seeds.csv")
seed_pool = {c: g["row_id"].tolist() for c, g in seeds.groupby("category")}

# ---- build the job list -------------------------------------------------------------------
jobs = {g: [] for g in gens}
for cat in cats:
    for b in LENGTHS:
        if args.mode == "pilot":
            n_req = len(gens)  # one request per generator per cell
        else:
            n_req = math.ceil(target_per_cell(cat.label, args.per_class) / b.per_request)
        for i in range(n_req):
            g = gens[i % len(gens)]  # round-robin: every generator covers every cell equally
            jobs[g].append((i / n_req, cat, b, i))
# Interleave the cells: request k of every cell before request k+1 of any (by fraction of the cell's
# total). A run that stops early (daily quota) then still covers every class, type and length evenly.
# The first full run walked the cells in order and produced only phishing before gpt-oss hit its quota.
for g in jobs:
    jobs[g] = [(cat, b, i) for _, cat, b, i in sorted(jobs[g], key=lambda j: j[0])]

done = set()
if out_path.exists():
    for line in out_path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line cut off when an earlier run was stopped
            continue
        if r["ok"]:
            done.add(r["request_id"])

lock = threading.Lock()
stats = {g: {"ok": 0, "fail": 0, "msgs": 0} for g in gens}


def run_generator(g: str) -> None:
    client = Client(g)
    new = 0
    for cat, b, i in jobs[g]:
        rid = f"{args.mode}|{g}|{cat.key}|{b.key}|{i}"
        if rid in done:
            continue
        if args.limit is not None and new >= args.limit:
            break
        new += 1
        pool = seed_pool.get(cat.key, [])
        rng = random.Random(rid)
        seed_ids = rng.sample(pool, min(SEEDS_PER_PROMPT, len(pool))) if pool else []
        seed_texts = [real.loc[s, "text"] for s in seed_ids]
        msgs, in_tok, out_tok, secs, calls = [], 0, 0, 0.0, 0
        # Up to MAX_CALLS calls per request: a reply that is short, blocked or not valid JSON is topped up.
        while len(msgs) < b.per_request and calls < MAX_CALLS:
            calls += 1
            prompt = generation_prompt(cat, b, b.per_request - len(msgs), seed_texts)
            rep = client.json_call(GEN_SYSTEM, prompt, temperature=TEMPERATURE, max_tokens=MAX_TOKENS[g],
                                   task="generate", request_id=f"{rid}|call{calls}")
            in_tok, out_tok, secs = in_tok + rep.in_tokens, out_tok + rep.out_tokens, secs + rep.seconds
            if rep.ok and isinstance(rep.data.get("messages"), list):
                msgs += [m.strip() for m in rep.data["messages"] if isinstance(m, str) and m.strip()]
        msgs = msgs[: b.per_request]
        rep.in_tokens, rep.out_tokens, rep.seconds = in_tok, out_tok, round(secs, 1)
        ok = bool(msgs)
        rec = {
            "request_id": rid, "generator": g, "model": client.model, "category": cat.key, "label": cat.label,
            "bucket": b.key, "min_chars": b.min_chars, "max_chars": b.max_chars, "n_requested": b.per_request,
            "seed_ids": seed_ids, "calls": calls, "ok": ok, "finish": rep.finish, "error": rep.error if not ok else "",
            "in_tokens": rep.in_tokens, "out_tokens": rep.out_tokens, "seconds": rep.seconds, "messages": msgs,
        }
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            s = stats[g]
            s["ok" if ok else "fail"] += 1
            s["msgs"] += len(msgs)
            print(f"  {g:7s} {cat.key:16s} {b.key:6s} #{i:<3d} {'OK ' if ok else 'ERR'} msgs={len(msgs):2d} "
                  f"out_tok={rep.out_tokens:5d} {rep.seconds:5.1f}s {('' if ok else (rep.error or rep.finish)[:80])}", flush=True)


total = sum(len(v) for v in jobs.values())
print(f"mode={args.mode} generators={gens} categories={len(cats)} requests={total} already done={len(done)}", flush=True)
with ThreadPoolExecutor(max_workers=len(gens)) as ex:
    list(ex.map(run_generator, gens))
print("\nsummary:", json.dumps(stats))
