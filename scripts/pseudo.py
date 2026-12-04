"""Three filters for SAM 3 pseudo-labels (F0, F1, F2), and a quality check on BDD val.

python scripts/pseudo.py                # filtering, writes preds/pseudo_F{0,1,2}.json and results/pseudo_stats.json
python scripts/pseudo.py --quality      # quality check, writes results/pseudo_quality.json
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torchvision.ops import batched_nms, box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json, save_json  # noqa: E402

F0_THR = 0.1      # score floor for F0, also the lower end of the "uncertain" range in F2
AGREE_IOU = 0.5   # IoU for agreeing with a Grounding DINO box in F2
NMS_IOU = 0.5
MAX_PER_IMG = 100


def xyxy(boxes):
    b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def group(preds):
    by = defaultdict(list)
    for p in preds:
        by[p["image_id"]].append(p)
    return by


def filter_image(sam, gd, rule, f1_thr, agree_thr):
    """Returns this image's SAM 3 boxes after filtering and final cleanup."""
    sam = [p for p in sam if p["score"] >= F0_THR]
    if not sam:
        return []
    s = torch.tensor([p["score"] for p in sam])
    if rule == "F0":
        keep = torch.ones(len(sam), dtype=torch.bool)
    elif rule == "F1":
        keep = s >= f1_thr
    else:  # F2
        keep = s >= f1_thr
        g = [p for p in gd if p["score"] >= agree_thr]
        if g:
            agree = (box_iou(xyxy([p["bbox"] for p in sam]), xyxy([p["bbox"] for p in g])) >= AGREE_IOU).any(1)
            keep = keep | ((s < f1_thr) & agree)
    idx = keep.nonzero().flatten().tolist()
    if not idx:
        return []
    sam = [sam[i] for i in idx]
    b = xyxy([p["bbox"] for p in sam])
    s = torch.tensor([p["score"] for p in sam])
    c = torch.tensor([p["category_id"] for p in sam])
    k = batched_nms(b, s, c, NMS_IOU)[:MAX_PER_IMG].tolist()  # already sorted by score, high to low
    return [sam[i] for i in k]


def run_filters(sam_by, gd_by, img_ids, f1_thr, agree_thr):
    return {r: {i: filter_image(sam_by.get(i, []), gd_by.get(i, []), r, f1_thr, agree_thr) for i in img_ids}
            for r in ["F0", "F1", "F2"]}


def stats(per_img, names):
    n = sum(len(v) for v in per_img.values())
    cls = Counter(p["category_id"] for v in per_img.values() for p in v)
    return {"n_images": len(per_img), "n_boxes": n, "boxes_per_image": n / len(per_img),
            "images_without_boxes": sum(1 for v in per_img.values() if not v),
            "boxes_per_class": {names[c]: cls.get(c, 0) for c in names}}


def filter_pseudo_labels(a):
    data, repo = common.DATA, common.REPO
    classes = load_json(repo / "configs" / "classes_coda.json")
    names = {c["id"]: c["name"] for c in classes}
    files = [l.strip() for l in open(data / "bdd100k" / "bdd_train5k.txt") if l.strip()]
    images = [{"id": i + 1, "file_name": f, "width": 1280, "height": 720} for i, f in enumerate(files)]
    sam_by = group(load_json(repo / "preds" / "pseudo_sam3_raw.json"))
    gd_by = group(load_json(repo / "preds" / "pseudo_gdino_raw.json"))
    out = run_filters(sam_by, gd_by, [im["id"] for im in images], a.f1_thr, a.agree_thr)
    st = {"f1_thr": a.f1_thr, "agree_thr": a.agree_thr}
    for r, per_img in out.items():
        anns = []
        for iid, ps in per_img.items():
            for p in ps:
                x, y, w, h = p["bbox"]
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": p["category_id"],
                             "bbox": p["bbox"], "area": w * h, "iscrowd": 0, "score": p["score"]})
        save_json({"images": images, "annotations": anns,
                   "categories": [{"id": c["id"], "name": c["name"]} for c in classes]},
                  repo / "preds" / f"pseudo_{r}{a.tag}.json")
        st[r] = stats(per_img, names)
        print(r, st[r]["n_boxes"], round(st[r]["boxes_per_image"], 2), st[r]["images_without_boxes"])
    save_json(st, repo / "results" / f"pseudo_stats{a.tag}.json", indent=2)


def check_pseudo_quality(a):
    """On the 2,000 BDD val images, with SAM 3 as teacher and Grounding DINO as the second model, compare against ground truth."""
    data, repo = common.DATA, common.REPO
    gt_d = load_json(data / "bdd100k" / "bdd_val2k.json")
    names = {c["id"]: c["name"] for c in gt_d["categories"]}
    gt_by = group(gt_d["annotations"])
    img_ids = [im["id"] for im in gt_d["images"]]
    sam_by = group(load_json(repo / "preds" / "bdd_sam3_p0.json"))
    gd_by = group(load_json(repo / "preds" / "bdd_gdino_p0.json"))
    out = run_filters(sam_by, gd_by, img_ids, a.f1_thr, a.agree_thr)
    n_gt = Counter(g["category_id"] for g in gt_d["annotations"])
    res = {"f1_thr": a.f1_thr, "agree_thr": a.agree_thr, "n_images": len(img_ids)}
    for r, per_img in out.items():
        tp, n_pl = Counter(), Counter()
        for iid in img_ids:
            for c in names:
                pl = [p for p in per_img[iid] if p["category_id"] == c]  # already sorted by score, high to low
                gt = [g for g in gt_by.get(iid, []) if g["category_id"] == c]
                n_pl[c] += len(pl)
                if not pl or not gt:
                    continue
                iou = box_iou(xyxy([p["bbox"] for p in pl]), xyxy([g["bbox"] for g in gt]))
                used = torch.zeros(len(gt), dtype=torch.bool)
                for i in range(len(pl)):
                    v = iou[i].clone()
                    v[used] = -1
                    j = int(v.argmax())
                    if v[j] >= 0.5:
                        used[j] = True
                        tp[c] += 1
        T, P, G = sum(tp.values()), sum(n_pl.values()), sum(n_gt.values())
        res[r] = {"n_pseudo": P, "n_gt": G, "n_matched": T, "precision": T / max(P, 1), "recall": T / max(G, 1),
                  "per_class": {names[c]: {"n_pseudo": n_pl[c], "n_gt": n_gt[c], "n_matched": tp[c],
                                           "precision": tp[c] / n_pl[c] if n_pl[c] else None,
                                           "recall": tp[c] / n_gt[c] if n_gt[c] else None} for c in names}}
        print(r, P, T, round(res[r]["precision"], 4), round(res[r]["recall"], 4))
    save_json(res, repo / "results" / f"pseudo_quality{a.tag}.json", indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--f1-thr", type=float, default=0.5)
    ap.add_argument("--agree-thr", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--quality", action="store_true")
    a = ap.parse_args()
    check_pseudo_quality(a) if a.quality else filter_pseudo_labels(a)
