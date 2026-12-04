"""Figure candidates: SAM 3 pseudo-labels on the same image under the three filters (F0, F1, F2).
python scripts/local.py plot_pseudo_filter.py   # writes figures/cand_pseudo/*.jpg"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json  # noqa: E402

repo = common.REPO
img_dir = repo / "data" / "bdd100k" / "train_examples"
out_dir = repo / "figures" / "cand_pseudo"
out_dir.mkdir(parents=True, exist_ok=True)

P = {k: load_json(repo / "preds" / f"pseudo_{k}.json") for k in ("F0", "F1", "F2")}
names = {c["id"]: c["name"] for c in P["F1"]["categories"]}
ids = {im["file_name"]: im["id"] for im in P["F1"]["images"]}
by = {}
for k, d in P.items():
    by[k] = defaultdict(list)
    for a in d["annotations"]:
        by[k][a["image_id"]].append(a)

for f in sorted(img_dir.glob("*.jpg")):
    iid = ids[f.name]
    img = Image.open(f).convert("RGB")
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.6), dpi=110)
    for ax, k in zip(axes, ("F0", "F1", "F2")):
        anns = by[k][iid]
        ax.imshow(img)
        for a in anns:
            x, y, w, h = a["bbox"]
            added = k == "F2" and a["score"] < 0.5   # boxes F2 adds on top of F1
            col = "orange" if added else "lime"
            ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, lw=1.3, ec=col))
            if k != "F0":   # F0 has too many boxes for labels
                ax.text(x, max(y - 3, 0), names[a["category_id"]].replace("_", " "), color="black", fontsize=5,
                        bbox=dict(facecolor=col, alpha=0.75, pad=0.6, lw=0))
        n_add = sum(a["score"] < 0.5 for a in anns)
        title = {"F0": f"F0: score >= 0.1 ({len(anns)} boxes)", "F1": f"F1: score >= 0.5 ({len(anns)} boxes)",
                 "F2": f"F2: F1 + {n_add} low-score boxes agreeing with the student"}[k]
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.subplots_adjust(0.005, 0, 0.995, 0.93, wspace=0.02)
    fig.savefig(out_dir / f.name, pil_kwargs={"quality": 90})
    plt.close(fig)
    print(f.name, {k: len(by[k][iid]) for k in by}, flush=True)
