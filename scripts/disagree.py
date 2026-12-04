"""Image selection: rank the 5,000 training images by disagreement among the three models; take the top 20%, bottom 20% and a random 20% (seeds 0, 1, 2).

Per image: class-agnostic NMS (IoU 0.5) for each model, keep the top 20 boxes (score scales differ across models, so no score threshold).
A box of one model is "agreed" if one of another model's 20 boxes has IoU >= 0.5 with it.
Disagreement = 1 - agreed / compared (all six ordered model pairs). Classes are ignored; only whether the same thing is boxed.
python scripts/disagree.py [--labels pseudo_F1]
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torchvision.ops import box_iou, nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json, save_json  # noqa: E402

TOPK, IOU, FRAC = 20, 0.5, 0.2
MODELS = ["sam3", "gdino", "owlv2"]


def top_boxes(ps):
    if not ps:
        return torch.zeros(0, 4)
    b = torch.tensor([p["bbox"] for p in ps], dtype=torch.float32)
    b[:, 2:] += b[:, :2]
    s = torch.tensor([p["score"] for p in ps])
    return b[nms(b, s, IOU)[:TOPK]]


def image_score(boxes):
    """boxes: one [n,4] per model. Returns disagreement in [0, 1]."""
    total = agree = 0
    for a in range(len(boxes)):
        for b in range(len(boxes)):
            if a == b or len(boxes[a]) == 0:
                continue
            total += len(boxes[a])
            if len(boxes[b]):
                agree += int((box_iou(boxes[a], boxes[b]) >= IOU).any(1).sum())
    return 1 - agree / total if total else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="pseudo_F1")
    a = ap.parse_args()
    repo = common.REPO
    by = []
    for m in MODELS:
        d = defaultdict(list)
        for p in load_json(repo / "preds" / f"pseudo_{m}_raw.json"):
            d[p["image_id"]].append(p)
        by.append(d)
    lab = load_json(repo / "preds" / f"{a.labels}.json")
    ids = [im["id"] for im in lab["images"]]
    sc = {i: image_score([top_boxes(d.get(i, [])) for d in by]) for i in ids}
    k = int(len(ids) * FRAC)
    top = sorted(ids, key=lambda i: (-sc[i], i))[:k]
    bot = sorted(ids, key=lambda i: (sc[i], i))[:k]
    random.seed(0)
    rnd = random.sample(ids, k)
    sets = [("top20", top), ("bot20", bot), ("rand20", rnd)]
    for seed in (1, 2):   # two more seeds for the random split, to see the random variation
        sets.append((f"rand20_s{seed}", random.Random(seed).sample(ids, k)))
    stats = {"topk": TOPK, "iou": IOU, "labels": a.labels, "n_images": len(ids), "n_selected": k,
             "mean_disagreement_all": sum(sc.values()) / len(ids)}
    for name, sel in sets:
        s = set(sel)
        out = {"images": [im for im in lab["images"] if im["id"] in s],
               "annotations": [x for x in lab["annotations"] if x["image_id"] in s],
               "categories": lab["categories"]}
        save_json(out, repo / "preds" / f"{a.labels}_{name}.json")
        stats[name] = {"mean_disagreement": sum(sc[i] for i in sel) / k, "min_disagreement": min(sc[i] for i in sel),
                       "max_disagreement": max(sc[i] for i in sel),
                       "n_pseudo_boxes": len(out["annotations"]),
                       "boxes_per_class": dict(sorted(Counter(x["category_id"] for x in out["annotations"]).items()))}
        print(name, {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in stats[name].items()
                     if k2 != "boxes_per_class"})
    stats["overlap_top_rand"] = len(set(top) & set(rnd))
    save_json({"stats": stats, "scores": {str(i): sc[i] for i in ids}}, repo / "results" / "disagreement.json")
    print("mean all", round(stats["mean_disagreement_all"], 3), "overlap", stats["overlap_top_rand"])
