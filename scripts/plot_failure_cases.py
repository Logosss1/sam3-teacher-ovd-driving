"""Figure candidates: CODA corner-case objects found by zero-shot Grounding DINO vs. the F1 student.
For each image: class-agnostic NMS (IoU 0.5), top 100 boxes (same as AR-agnostic), then which corner-case
ground-truth boxes are hit at IoU 0.5. Images are ranked by how many objects the student lost or gained.
python scripts/local.py plot_failure_cases.py --f1 <coda_lora_F1_p0.json> [--n 8]
writes figures/cand_failure/{lost,gained}_*.jpg"""
import argparse
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.ops import box_iou, nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--f1", required=True)
ap.add_argument("--n", type=int, default=8)
a = ap.parse_args()
repo = common.REPO
coda = repo / "data" / "coda"
out_dir = repo / "figures" / "cand_failure"
out_dir.mkdir(parents=True, exist_ok=True)

corner = load_json(coda / "instance_val_agnostic_corner.json")
fine = load_json(coda / "coda_val_fine.json")
names = {c["id"]: c["name"] for c in fine["categories"]}
cls_of = {(x["image_id"], tuple(x["bbox"])): names[x["category_id"]] for x in fine["annotations"]}
files = {im["id"]: im["file_name"] for im in corner["images"]}
gts = defaultdict(list)
for x in corner["annotations"]:
    gts[x["image_id"]].append(x["bbox"])


def xyxy(b):
    b = torch.tensor(b, dtype=torch.float32).reshape(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def top100(path):
    per = defaultdict(list)
    for r in load_json(path):
        per[r["image_id"]].append(r)
    out = {}
    for iid, rs in per.items():
        b = xyxy([r["bbox"] for r in rs]); s = torch.tensor([r["score"] for r in rs])
        out[iid] = b[nms(b, s, 0.5)[:100]]
    return out


preds = {"zero-shot": top100(repo / "preds" / "coda_gdino_p0.json"), "F1 student": top100(a.f1)}
hit = {}
for m, p in preds.items():
    hit[m] = {}
    for iid, g in gts.items():
        b = p.get(iid, torch.zeros(0, 4))
        iou = box_iou(xyxy(g), b)
        hit[m][iid] = (iou.max(1).values >= 0.5) if len(b) else torch.zeros(len(g), dtype=torch.bool)

tot = {m: sum(int(h.sum()) for h in hit[m].values()) for m in hit}
n_gt = sum(len(g) for g in gts.values())
print("corner-case recall@0.5:", {m: round(tot[m] / n_gt, 3) for m in tot}, "of", n_gt, "boxes", flush=True)
diff = {iid: int(hit["F1 student"][iid].sum()) - int(hit["zero-shot"][iid].sum()) for iid in gts}
order = sorted(diff, key=lambda i: diff[i])
picks = [("lost", i) for i in order[:a.n]] + [("gained", i) for i in order[::-1][:a.n]]

z = zipfile.ZipFile(coda / "CODA2022-val.zip")
for kind, iid in picks:
    img = Image.open(io.BytesIO(z.read("images/" + files[iid]))).convert("RGB")
    g = gts[iid]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.9), dpi=110)
    for ax, m in zip(axes, preds):
        ax.imshow(img)
        for bb, ok in zip(g, hit[m][iid].tolist()):
            x, y, w, h = bb
            col = "lime" if ok else "red"   # green = found, red = missed
            ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, lw=1.6, ec=col))
            ax.text(x, max(y - 3, 0), cls_of.get((iid, tuple(bb)), "?").replace("_", " "), color="black", fontsize=6,
                    bbox=dict(facecolor=col, alpha=0.75, pad=0.6, lw=0))
        ax.set_title(f"{m}: {int(hit[m][iid].sum())}/{len(g)} corner-case objects found", fontsize=10)
        ax.axis("off")
    plt.subplots_adjust(0.005, 0, 0.995, 0.93, wspace=0.02)
    name = f"{kind}_{files[iid]}"
    fig.savefig(out_dir / name, pil_kwargs={"quality": 90})
    plt.close(fig)
    print(name, "diff", diff[iid], flush=True)
