"""Phase 7: figures for the presentation, built from the real result files (re-run after any change).

Reads data/seeds/real_clean.csv, data/synthetic/clean.csv, results/eval_results.json,
results/filter_report.json; writes PNGs to results/figures/.
Labels are in English: matplotlib does not shape right-to-left Arabic text.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill, light mode): slots 1-2 + chrome.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})

real = pd.read_csv(ROOT / "data/seeds/real_clean.csv")
syn = pd.read_csv(ROOT / "data/synthetic/clean.csv").rename(columns={"label": "y"})
ev = json.loads((ROOT / "results/eval_results.json").read_text(encoding="utf-8"))
fr = json.loads((ROOT / "results/filter_report.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def bar_labels(ax, bars, fmt="{:.0%}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", color=INK2, fontsize=11)


# 1-2. length distributions (log x) ---------------------------------------------------------
bins = np.logspace(np.log10(5), np.log10(3500), 40)
for name, df, title in (("fig1_length_real.png", real, "Original dataset: length alone separates the classes"),
                        ("fig2_length_synthetic.png", syn, "Synthetic set: both classes span every length")):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for y, color, lab in ((0, BLUE, "Legitimate"), (1, ORANGE, "Phishing")):
        ax.hist(df.loc[df["y"] == y, "len"], bins=bins, color=color, alpha=0.75, label=f"{lab} (n={int((df['y'] == y).sum())})",
                edgecolor=SURFACE, linewidth=1)
    ax.axvline(200, color=INK2, linewidth=1.2, linestyle="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)  # headroom so the label sits above the bars
    ax.annotate("200 chars", (200, ax.get_ylim()[1] * 0.95), xytext=(6, 0), textcoords="offset points", color=INK2,
                fontsize=11, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Message length (characters, log scale)")
    ax.set_ylabel("Messages")
    ax.set_title(title)
    ax.legend(loc="upper right")
    save(fig, name)

# 3. length-only rule ------------------------------------------------------------------------
lr = ev["length_rule"]
names = [("real", "Original data"), ("synthetic", "Synthetic set"), ("real_plus_synthetic", "Original + synthetic")]
fig, ax = plt.subplots(figsize=(9, 4.6))
x = np.arange(len(names))
acc = [lr[k]["accuracy"] for k, _ in names]
base = [lr[k]["majority_baseline"] for k, _ in names]
bars = ax.bar(x, acc, width=0.5, color=BLUE, label="Best length-only rule")
ax.scatter(x, base, marker="_", s=900, color=INK2, linewidths=2.5, label="Always-majority baseline", zorder=3)
bar_labels(ax, bars, "{:.1%}")
ax.set_xticks(x, [n for _, n in names])
ax.set_ylim(0, 1.22)
ax.set_yticks(np.linspace(0, 1, 6))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylabel("Accuracy")
ax.set_title("How well does length alone predict the label?")
ax.legend(loc="upper center", ncol=2)
save(fig, "fig3_length_rule.png")

# 4. hard real cases: real-only vs augmented -------------------------------------------------
cv = ev["cv"]
groups = [("long_legit", "Long legitimate\n(>200 chars)"), ("short_phish", "Short phishing\n(<=200 chars)")]
fig, ax = plt.subplots(figsize=(9, 4.6))
x, w = np.arange(len(groups)), 0.34
for i, (key, color, lab) in enumerate((("A_real_only", BLUE, "Trained on original only"),
                                       ("B_real_plus_synthetic", ORANGE, "Original + synthetic"))):
    vals = [cv[key][f"{g}_correct_mean"] / cv[key][f"{g}_total"] for g, _ in groups]
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=color, label=lab)
    bar_labels(ax, bars)
ax.set_xticks(x, [f"{n}  n={cv['A_real_only'][g + '_total']}" for g, n in groups])
ax.set_ylim(0, 1.22)
ax.set_yticks(np.linspace(0, 1, 6))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylabel("Correct (5x5-fold CV, real test only)")
ax.set_title("The cases that break the length shortcut")
ax.legend(loc="upper center", ncol=2)
save(fig, "fig4_hard_cases.png")

# 5. truncation ------------------------------------------------------------------------------
tr = ev["truncation"]
keys = list(tr.keys())
fig, ax = plt.subplots(figsize=(9, 4.6))
for key, color, lab in (("A_real_only", BLUE, "Trained on original only"), ("B_real_plus_synthetic", ORANGE, "Original + synthetic")):
    ys = [tr[k][key] for k in keys]
    ax.plot(range(len(keys)), ys, color=color, linewidth=2, marker="o", markersize=8, label=lab)
ax.set_xticks(range(len(keys)), [f"first {k}" if k != "all" else "full text" for k in keys])
ax.set_ylabel("Macro-F1 on original data")
ax.set_title("Cutting every message to the same length")
ax.legend(loc="lower right")
save(fig, "fig5_truncation.png")

# 6. generalisation to modern messages -------------------------------------------------------
gen = ev["generalisation"]
GEN_NAME = {"test_gptoss": "gpt-oss-120b", "test_qwen": "Qwen 3.8"}
groups = [("phish", "short"), ("phish", "medium"), ("phish", "long"), ("legit", "short"), ("legit", "medium"), ("legit", "long")]
tests = [t for t in gen if all(f"{c}_{b}_n" in gen[t]["train_real_only"] for c, b in groups)] or list(gen)
fig, axes = plt.subplots(1, len(tests), figsize=(7.2 * len(tests), 5.0), sharey=True, squeeze=False)
for ax, t in zip(axes[0], tests):
    x, w = np.arange(len(groups)), 0.38
    for i, (key, color, lab) in enumerate((("train_real_only", BLUE, "Trained on original only"),
                                           ("train_real_plus_other_generator", ORANGE, "Original + the other generator"))):
        vals = [gen[t][key].get(f"{c}_{b}_recall", np.nan) for c, b in groups]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=color, label=lab)
        bar_labels(ax, bars)
    r = gen[t]["train_real_only"]
    ax.set_xticks(x, [f"{'Phish' if c == 'phish' else 'Legit'}\n{b}\nn={r.get(f'{c}_{b}_n', 0)}" for c, b in groups], fontsize=10.5)
    ax.axvline(2.5, color=AXIS, linewidth=1)
    ax.set_title(f"Test: {GEN_NAME.get(t, t)} messages", fontsize=13)
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[0][0].set_ylabel("Recall (share classified correctly)")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.suptitle("Modern messages the original data never showed", x=0.01, y=0.985, ha="left", fontsize=15, fontweight="bold")
fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
fig.subplots_adjust(top=0.83, bottom=0.2, left=0.05, right=0.995, wspace=0.05)
fig.savefig(OUT / "fig6_generalisation.png", dpi=200)
plt.close(fig)
print("wrote results/figures/fig6_generalisation.png")

# 7. filter funnel ---------------------------------------------------------------------------
stages = [("generated", "Generated"), ("after_length", "Length in range"), ("after_dedup_synthetic", "Not a near-duplicate"),
          ("after_label_check", "Judge agrees on label"), ("after_fluency", "Fluent Arabic"),
          ("after_realism", "Realism (top 90%)"), ("final", "Length-balanced final")]
vals = [fr[k] for k, _ in stages]
fig, ax = plt.subplots(figsize=(9, 4.8))
bars = ax.barh(range(len(stages))[::-1], vals, color=BLUE, height=0.55)
for b, v in zip(bars, vals):
    ax.annotate(f"{v:,}", (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK2, fontsize=11)
ax.set_yticks(range(len(stages))[::-1], [n for _, n in stages])
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(vals) * 1.15)
ax.set_xlabel("Messages")
ax.set_title("Quality filtering, step by step")
save(fig, "fig7_filter_funnel.png")
