"""附加 4：按三个模型的分歧给 5,000 张训练图排序，取分歧最大的 20%、最小的 20% 和随机 20%（种子 0、1、2）。

每张图：每个模型先做不分类别的 NMS(IoU 0.5)，取分数最高的 20 个框（三个模型分数尺度不同，所以不用分数线）。
一个模型的一个框，在另一个模型的 20 个框里有 IoU >= 0.5 的，算“被认同”。
分歧 = 1 - 被认同的次数 / 比较的总次数（六个方向的两两比较都算）。不看类别，只看有没有框到同一个东西。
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
    """boxes: 三个模型各自的 [n,4]。返回分歧，取值 0 到 1。"""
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
    for seed in (1, 2):   # 随机组多两个种子，看随机波动有多大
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
