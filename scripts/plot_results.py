"""Result charts for the README, drawn from the metric files in results/.
python scripts/plot_results.py   # writes docs/zeroshot.png and docs/adaptation.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
res, out = root / "results", root / "docs"
out.mkdir(exist_ok=True)
GREY, BLUE, ORANGE, GREEN = "#8c8c8c", "#4c72b0", "#dd8452", "#55a868"


def style(ax, title):
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


# ---------- zero-shot: three models, no training ----------
models = [("gdino", "Grounding DINO-T", BLUE), ("owlv2", "OWLv2", ORANGE), ("sam3", "SAM 3", GREEN)]
bdd = {m: json.load(open(res / "metrics" / f"bdd_{m}_p0.json")) for m, _, _ in models}
coda = {m: json.load(open(res / "metrics" / f"coda_{m}_p0.json")) for m, _, _ in models}
panels = [("BDD100K AP", lambda m: bdd[m]["all"]["AP"]),
          ("CODA AP-common", lambda m: coda[m]["AP-common"]),
          ("CODA novel recall@0.5", lambda m: coda[m]["novel-recall@0.5"])]
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, (title, get) in zip(axes, panels):
    vals = [get(m) for m, _, _ in models]
    bars = ax.bar(range(3), vals, color=[c for _, _, c in models], width=0.65)
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(range(3), [n.replace(" DINO-T", "\nDINO-T") for _, n, _ in models], fontsize=9)
    ax.set_ylim(0, max(vals) * 1.18)
    style(ax, title)
fig.suptitle("Zero-shot evaluation", fontsize=12)
fig.tight_layout()
fig.savefig(out / "zeroshot.png", dpi=200)
plt.close(fig)

# ---------- adaptation: mean and 95% bootstrap interval ----------
ci = json.load(open(res / "summary_ci.json"))["models"]
rows = [("zero-shot", "zero-shot", GREY), ("F0", "F0", BLUE), ("F1", "F1", GREEN), ("F2", "F2", BLUE), ("S", "S (self-\ntraining)", ORANGE)]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
for ax, key in zip(axes, ["BDD AP", "CODA AP-common"]):
    vals = [ci[k][key]["value"] for k, _, _ in rows]
    lo = [v - ci[k][key]["ci95"][0] for v, (k, _, _) in zip(vals, rows)]
    hi = [ci[k][key]["ci95"][1] - v for v, (k, _, _) in zip(vals, rows)]
    ax.axhline(vals[0], color=GREY, ls="--", lw=1, zorder=1)
    for i, (v, l, h, (_, _, c)) in enumerate(zip(vals, lo, hi, rows)):
        ax.errorbar(i, v, yerr=[[l], [h]], fmt="o", color=c, ms=7, capsize=4, elinewidth=1.5, zorder=3)
        ax.text(i + 0.14, v, f"{v:.3f}", va="center", fontsize=9, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xticks(range(len(rows)), [n for _, n, _ in rows], fontsize=9)
    ax.set_xlim(-0.5, len(rows) - 0.3)
    style(ax, key.replace("BDD", "BDD100K"))
fig.suptitle("Grounding DINO-T after LoRA on pseudo-labels (95% bootstrap intervals)", fontsize=12)
fig.tight_layout()
fig.savefig(out / "adaptation.png", dpi=200)
plt.close(fig)
print("wrote", out / "zeroshot.png", out / "adaptation.png")
