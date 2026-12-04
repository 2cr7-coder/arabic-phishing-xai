"""Phase 4: filter generated messages and balance lengths across classes.

Steps (counts for each are written to results/filter_report.json):
  1. explode requests into messages; normalise {x} placeholders to [x]
  2. length within the requested bucket (+/-15%)
  3. mostly Arabic (Latin letters < 20%)
  4. near-duplicates (rapidfuzz ratio >= 90) among synthetic messages and against every real message
  5. blind judge from a third model family (Gemini 3.5 Flash-Lite), which generated none of the messages
     -> drop if the judge's label disagrees, if Arabic is not fluent, or realism ranks in the bottom
        10% of its (generator, class) group
     (the pilot used gpt-oss and Qwen as cross judges, and Gemini 3.5 Flash graded a first sample before
      its free quota ran out; those grades stay in the cache and only measure how often judges agree)
  6. balance: per generator and per length bin (BALANCE_BINS) keep the same number of phishing and
     legitimate messages, so neither length nor the generator's style carries class information

  python notebooks/10_filter_quality.py            (judges anything not judged yet, then filters)
  python notebooks/10_filter_quality.py --no-judge (filters with the judgements already cached)
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.augment.prompts import JUDGE_SYSTEM, judge_prompt  # noqa: E402
from src.augment.providers import Client  # noqa: E402
from src.augment.text import norm  # noqa: E402

SYN = ROOT / "data/synthetic"
JUDGE_CACHE = SYN / "judge.jsonl"
GENERATORS = ("gptoss", "qwen")  # ALLaM was rejected in the pilot review
# gpt-oss ran out of its 200k tokens/day Groq quota during generation, so the cross-judging used in
# the pilot could not cover the full run. A third family is also the cleaner design: no judge grades
# messages from its own model family, and both generators are graded by the same judge.
JUDGE = "gemini_lite"
# other judges whose cached grades are only compared with JUDGE: the pilot's cross judges, and
# Gemini 3.5 Flash, which graded a first sample before its 20 requests/day free quota ran out
OTHER_JUDGES = ("gptoss", "qwen", "gemini_judge")
JUDGE_BATCH = {"short": 30, "medium": 15, "long": 8}  # fewer, larger requests: the daily request quota binds
JUDGE_MAX_TOKENS = 4000
JUDGE_THREADS = 3
LEN_TOL = 0.15
# Balance on these length bins (not just the 3 buckets): inside the "long" bucket phishing still ran
# longer than legitimate mail in the pilot (mean 395 vs 280 chars overall).
BALANCE_BINS = [0, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1300, 2000]
NEAR_DUP = 90
REALISM_DROP_QUANTILE = 0.10

ap = argparse.ArgumentParser()
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--sources", default="pilot,full", help="which generated_<mode>.jsonl files to read")
args = ap.parse_args()

# ---- 1. explode ---------------------------------------------------------------------------
rows = []
for name in (f"generated_{s}.jsonl" for s in args.sources.split(",")):
    p = SYN / name
    if not p.exists():
        continue
    for line in p.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line still being written by a running generation
            continue
        if r["generator"] not in GENERATORS:
            continue
        for k, m in enumerate(r["messages"]):
            text = re.sub(r"\{([^{}]{1,30})\}", r"[\1]", m).strip()
            rows.append({
                "msg_id": f"{r['request_id']}#{k}", "generator": r["generator"], "model": r["model"],
                "category": r["category"], "label": r["label"], "bucket": r["bucket"],
                "min_chars": r["min_chars"], "max_chars": r["max_chars"],
                "seed_ids": json.dumps(r["seed_ids"]), "text": text,
            })
d = pd.DataFrame(rows)
report = {"generated": len(d)}
print(f"generated messages: {len(d)}")

# ---- 2-3. length and script ---------------------------------------------------------------
d["len"] = d["text"].str.len()
d = d[(d["len"] >= d["min_chars"] * (1 - LEN_TOL)) & (d["len"] <= d["max_chars"] * (1 + LEN_TOL))]
report["after_length"] = len(d)
latin = d["text"].str.count(r"[A-Za-z]") / d["len"]
# Qwen sometimes slips a Chinese/Japanese/Korean/Cyrillic token into Arabic text ("لا需要你 القلق").
foreign = d["text"].str.contains(r"[一-鿿぀-ヿ가-힯Ѐ-ӿ]", regex=True)
d = d[(latin < 0.20) & ~foreign].reset_index(drop=True)
report["after_script"] = len(d)
# Generators were told to write [رابط] / [بريد] placeholders; a literal link or e-mail address
# could point at a real domain, so such messages are dropped instead of being trusted.
literal_link = d["text"].str.contains(r"https?://|www\.|[\w.+-]+@[\w-]+\.[A-Za-z]{2,}|\b[a-z0-9-]+\.(?:com|net|org)\b",
                                      case=False, regex=True)
d = d[~literal_link].reset_index(drop=True)
report["after_no_links"] = len(d)
print(f"after length filter: {report['after_length']}, after Arabic-script filter: {report['after_script']}, "
      f"after literal-link filter: {report['after_no_links']}")

# ---- 4. near-duplicates -------------------------------------------------------------------
d["norm"] = d["text"].map(norm)
real = pd.read_csv(ROOT / "data/seeds/real_clean.csv")
real_norm = real["text"].map(norm).tolist()
vs_real = process.cdist(d["norm"].tolist(), real_norm, scorer=fuzz.ratio, dtype=np.uint8, workers=-1).max(axis=1)
d = d[vs_real < NEAR_DUP].reset_index(drop=True)
report["after_dedup_vs_real"] = len(d)
sim = process.cdist(d["norm"].tolist(), d["norm"].tolist(), scorer=fuzz.ratio, dtype=np.uint8, workers=-1)
np.fill_diagonal(sim, 0)
keep = np.ones(len(d), dtype=bool)
for i in range(len(d)):
    if keep[i]:
        keep[np.where(sim[i, i + 1 :] >= NEAR_DUP)[0] + i + 1] = False
d = d[keep].reset_index(drop=True)
report["after_dedup_synthetic"] = len(d)
print(f"after removing near-copies of real messages: {report['after_dedup_vs_real']}, "
      f"after removing near-duplicate synthetic messages: {report['after_dedup_synthetic']}")

# ---- 5. blind cross-model judge -----------------------------------------------------------
judged, others = {}, {k: {} for k in OTHER_JUDGES}
if JUDGE_CACHE.exists():
    for line in JUDGE_CACHE.open(encoding="utf-8"):
        j = json.loads(line)
        if j["judge"] == JUDGE:
            judged[j["msg_id"]] = j
        elif j["judge"] in others:
            others[j["judge"]][j["msg_id"]] = j

if not args.no_judge:
    todo = d[~d["msg_id"].isin(judged)]
    print(f"to judge: {len(todo)} (cached: {len(judged)})", flush=True)
    lock = threading.Lock()
    client = Client(JUDGE)
    batches = []
    for b, g in todo.sample(frac=1, random_state=0).groupby("bucket"):  # mixed generators/classes per batch
        size = JUDGE_BATCH[b]
        batches += [g.iloc[i : i + size] for i in range(0, len(g), size)]

    def run_batch(nb) -> None:
        n, batch = nb
        short_ids = {f"m{i}": mid for i, mid in enumerate(batch["msg_id"])}
        items = [(f"m{i}", t) for i, t in enumerate(batch["text"])]
        rep = client.json_call(JUDGE_SYSTEM, judge_prompt(items), temperature=0.0, max_tokens=JUDGE_MAX_TOKENS,
                               task="judge", request_id=f"judge|{JUDGE}|{batch['msg_id'].iloc[0]}")
        got = 0
        if rep.ok and isinstance(rep.data.get("items"), list):
            for it in rep.data["items"]:
                sid = str(it.get("id", ""))
                if sid in short_ids and it.get("label") in ("phishing", "legitimate"):
                    try:
                        realism = float(it.get("realism"))
                    except (TypeError, ValueError):
                        continue
                    rec = {"msg_id": short_ids[sid], "judge": JUDGE, "judge_label": it["label"],
                           "realism": realism, "fluent": bool(it.get("fluent", False))}
                    with lock:
                        judged[rec["msg_id"]] = rec
                        with JUDGE_CACHE.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    got += 1
        print(f"  judge batch {n}/{len(batches)} got {got}/{len(batch)} {rep.seconds}s {rep.error[:80] if not rep.ok else ''}", flush=True)

    with ThreadPoolExecutor(max_workers=JUDGE_THREADS) as ex:
        list(ex.map(run_batch, enumerate(batches, 1)))

# how far JUDGE agrees with each other judge, on the messages both graded
label_of = dict(zip(d["msg_id"], d["label"]))
report["inter_judge"] = {}
for name, grades in (("pilot_cross_groq", others["gptoss"] | others["qwen"]), ("gemini_3.5_flash", others["gemini_judge"])):
    both = [(judged[m], g) for m, g in grades.items() if m in judged]
    if both:
        report["inter_judge"][name] = {
            "n": len(both),
            "label_agreement": round(float(np.mean([a["judge_label"] == b["judge_label"] for a, b in both])), 4),
            "other_judge_matches_intended_label": round(float(np.mean([
                (b["judge_label"] == "phishing") == bool(label_of[a["msg_id"]]) for a, b in both])), 4),
            "realism_spearman": round(float(pd.Series([a["realism"] for a, _ in both]).corr(
                pd.Series([b["realism"] for _, b in both]), method="spearman")), 3),
        }

j = pd.DataFrame(judged.values()) if judged else pd.DataFrame(columns=["msg_id", "judge", "judge_label", "realism", "fluent"])
d = d.merge(j, on="msg_id", how="inner")
report["judged"] = len(d)
d["judge_y"] = (d["judge_label"] == "phishing").astype(int)
report["judge_agreement"] = round(float((d["judge_y"] == d["label"]).mean()), 4) if len(d) else None
report["judge_agreement_by_generator_class"] = {
    f"{g}|{'phish' if y else 'legit'}": round(float((s["judge_y"] == s["label"]).mean()), 4)
    for (g, y), s in d.groupby(["generator", "label"])
}
d = d[d["judge_y"] == d["label"]]
report["after_label_check"] = len(d)
d = d[d["fluent"]]
report["after_fluency"] = len(d)
# Drop the lowest-scored 10% of each (generator, class) group by rank. Scores are integers, so a
# "> 10th percentile" cut would also drop every message tied at the cut (it removed 24% in the pilot).
rank = d.sample(frac=1, random_state=0).groupby(["generator", "label"])["realism"].rank(method="first", pct=True)
d = d[rank.reindex(d.index) > REALISM_DROP_QUANTILE]
report["after_realism"] = len(d)
print(f"judged: {report['judged']}  label agreement: {report['judge_agreement']}  "
      f"-> after label check {report['after_label_check']}, fluency {report['after_fluency']}, realism {report['after_realism']}")

# ---- 6. balance lengths across classes ----------------------------------------------------
parts = []
d["len_bin"] = pd.cut(d["len"], BALANCE_BINS, right=True)
for _, g in d.groupby(["generator", "len_bin"], observed=True):
    n = g["label"].value_counts().min() if g["label"].nunique() == 2 else 0
    for y in (0, 1):
        parts.append(g[g["label"] == y].sample(n=n, random_state=0) if n else g.iloc[0:0])
clean = pd.concat(parts).sort_values("msg_id").reset_index(drop=True) if parts else d.iloc[0:0]
report["final"] = len(clean)
report["final_by_class_bucket"] = {f"{'phish' if y else 'legit'}|{b}": int(n) for (y, b), n in clean.groupby(["label", "bucket"]).size().items()}
report["final_by_generator"] = {k: int(v) for k, v in clean["generator"].value_counts().items()}
report["final_mean_len"] = {("phish" if y else "legit"): round(float(v), 1) for y, v in clean.groupby("label")["len"].mean().items()}
report["final_mean_realism"] = round(float(clean["realism"].mean()), 2) if len(clean) else None
report["zero_shot_share"] = round(float((clean["seed_ids"] == "[]").mean()), 3) if len(clean) else None

cols = ["msg_id", "generator", "model", "category", "label", "bucket", "len", "seed_ids", "judge", "realism", "text"]
clean[cols].to_csv(SYN / "clean.csv", index=False, encoding="utf-8")
# Every message that passed the quality checks, before length balancing. Used only as TEST data in
# experiment G (balancing matters for training; a test set only needs correct labels).
d[cols].sort_values("msg_id").to_csv(SYN / "passed_quality.csv", index=False, encoding="utf-8")
report["passed_quality_by_generator_class"] = {
    f"{g}|{'phish' if y else 'legit'}": int(n) for (g, y), n in d.groupby(["generator", "label"]).size().items()}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/filter_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
