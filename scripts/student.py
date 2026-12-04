"""Control S: student self-training. Grounding DINO's own boxes on the 5,000 training images are the pseudo-labels, filtered like F1 (score only).

Score scales differ across models, so instead of reusing 0.5 the threshold is chosen to match F1's box count (same cleanup as F1: per-class NMS 0.5, at most 100 per image).
python scripts/student.py     # writes preds/pseudo_S.json and results/pseudo_student.json
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torchvision.ops import batched_nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json, save_json  # noqa: E402

NMS_IOU, MAX_PER_IMG = 0.5, 100

if __name__ == "__main__":
    repo = common.REPO
    f1 = load_json(repo / "preds" / "pseudo_F1.json")
    target = len(f1["annotations"])
    by = defaultdict(list)
    for p in load_json(repo / "preds" / "pseudo_gdino_raw.json"):
        by[p["image_id"]].append(p)
    kept = {}  # per-class NMS per image first, then only the score threshold
    for i, ps in by.items():
        b = torch.tensor([p["bbox"] for p in ps], dtype=torch.float32)
        b[:, 2:] += b[:, :2]
        s = torch.tensor([p["score"] for p in ps])
        c = torch.tensor([p["category_id"] for p in ps])
        kept[i] = [ps[k] for k in batched_nms(b, s, c, NMS_IOU).tolist()]

    def count(t):
        return sum(min(MAX_PER_IMG, sum(1 for p in v if p["score"] >= t)) for v in kept.values())

    lo, hi = 0.0, 1.0
    for _ in range(40):  # higher threshold means fewer boxes: bisection
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if count(mid) > target else (lo, mid)
    thr = round(hi, 4)
    anns = []
    for im in f1["images"]:
        for p in [p for p in kept.get(im["id"], []) if p["score"] >= thr][:MAX_PER_IMG]:
            x, y, w, h = p["bbox"]
            anns.append({"id": len(anns) + 1, "image_id": im["id"], "category_id": p["category_id"],
                         "bbox": p["bbox"], "area": w * h, "iscrowd": 0, "score": p["score"]})
    save_json({"images": f1["images"], "annotations": anns, "categories": f1["categories"]},
              repo / "preds" / "pseudo_S.json")
    names = {c["id"]: c["name"] for c in f1["categories"]}
    cls = Counter(x["category_id"] for x in anns)
    f1cls = Counter(x["category_id"] for x in f1["annotations"])
    st = {"score_thr": thr, "n_boxes": len(anns), "n_boxes_F1": target,
          "images_without_boxes": len(f1["images"]) - len({x["image_id"] for x in anns}),
          "boxes_per_class": {names[c]: cls.get(c, 0) for c in names},
          "boxes_per_class_F1": {names[c]: f1cls.get(c, 0) for c in names}}
    save_json(st, repo / "results" / "pseudo_student.json", indent=2)
    print({k: v for k, v in st.items() if "per_class" not in k})
