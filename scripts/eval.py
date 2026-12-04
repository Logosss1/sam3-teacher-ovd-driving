"""Evaluation: BDD100K metrics per slice and the official CODA metrics.

python scripts/eval.py --dataset bdd  --preds preds/bdd_gdino_p0.json  --out results/bdd_gdino_p0.json
python scripts/eval.py --dataset coda --preds preds/coda_gdino_p0.json --out results/coda_gdino_p0.json
"""
import argparse
import contextlib
import copy
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, REPO, load_json, save_json  # noqa: E402

BDD9 = [1, 2, 3, 4, 5, 7, 8, 9, 10]  # drop train(6); summary metrics average over 9 classes
ADVERSE = {"rainy", "snowy", "foggy"}


def coco_from_dict(d):
    c = COCO()
    c.dataset = copy.deepcopy(d)
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def run_eval(gt, dts, img_ids=None, cat_ids=None):
    dt = gt.loadRes(dts) if dts else None
    if dt is None:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, dt, "bbox")
        if img_ids is not None:
            E.params.imgIds = sorted(img_ids)
        if cat_ids is not None:
            E.params.catIds = sorted(cat_ids)
        E.evaluate(); E.accumulate(); E.summarize()
    return E


def per_class_ap(E, iou=None):
    """precision[T,R,K,A,M]; iou=None averages 0.5:0.95, iou=0.5 takes threshold 0. A=all, M=100."""
    p = E.eval["precision"]
    p = p[0:1] if iou == 0.5 else p
    out = {}
    for k, cid in enumerate(E.params.catIds):
        v = p[:, :, k, 0, -1]
        v = v[v > -1]
        out[cid] = float(v.mean()) if v.size else None
    return out


def counts(gt_d, img_ids, cat_ids, ann_filter=None):
    ids = set(img_ids)
    anns = [a for a in gt_d["annotations"] if a["image_id"] in ids and a["category_id"] in cat_ids
            and (ann_filter is None or ann_filter(a))]
    return {"n_images": len(ids), "n_boxes": len(anns),
            "boxes_per_class": {str(k): v for k, v in sorted(Counter(a["category_id"] for a in anns).items())}}


# ---------------- BDD100K ----------------
def eval_bdd(preds):
    gt_d = load_json(DATA / "bdd100k" / "bdd_val2k.json")
    gt = coco_from_dict(gt_d)
    names = {c["id"]: c["name"] for c in gt_d["categories"]}
    all_ids = [im["id"] for im in gt_d["images"]]
    by = lambda key, vals: [im["id"] for im in gt_d["images"] if im[key] in vals]
    res, zero_slices = {"summary_classes": [names[c] for c in BDD9]}, []

    def note_zero(slice_name, cnt):
        for c in BDD9:
            if cnt["boxes_per_class"].get(str(c), 0) == 0:
                zero_slices.append(f"{slice_name}:{names[c]}")

    # all
    E = run_eval(gt, preds, all_ids, BDD9)
    cnt = counts(gt_d, all_ids, BDD9); note_zero("all", cnt)
    res["all"] = {"AP": E.stats[0], "AP50": E.stats[1], "AR100": E.stats[8],
                  "APs": E.stats[3], "APm": E.stats[4], "APl": E.stats[5], **cnt}
    E10 = run_eval(gt, preds, all_ids, list(names))
    ap, ap50 = per_class_ap(E10), per_class_ap(E10, 0.5)
    c10 = counts(gt_d, all_ids, list(names))["boxes_per_class"]
    res["per_class_all_10cls"] = {names[c]: {"AP": ap[c], "AP50": ap50[c], "n_boxes": c10.get(str(c), 0)}
                                  for c in names}
    # time of day / weather
    for nm, ids in [("daytime", by("timeofday", {"daytime"})), ("night", by("timeofday", {"night"})),
                    ("clear", by("weather", {"clear"})), ("adverse_weather", by("weather", ADVERSE))]:
        E = run_eval(gt, preds, ids, BDD9)
        cnt = counts(gt_d, ids, BDD9); note_zero(nm, cnt)
        res[nm] = {"AP": E.stats[0], "AP50": E.stats[1], **cnt}
    # small / medium / large (built into pycocotools)
    A = lambda lo, hi: (lambda a: lo <= a["area"] < hi)
    for nm, f in [("small", A(0, 32 ** 2)), ("medium", A(32 ** 2, 96 ** 2)), ("large", A(96 ** 2, 1e10))]:
        cnt = counts(gt_d, all_ids, BDD9, f); note_zero(nm, cnt)
        res[nm] = {"AP": res["all"]["AP" + nm[0]], **cnt}
    # occlusion: boxes outside the slice get iscrowd=1 (not removed)
    for nm, occ in [("occluded", True), ("not_occluded", False)]:
        d = copy.deepcopy(gt_d)
        for a in d["annotations"]:
            a["iscrowd"] = 0 if a["occluded"] == occ else 1
        E = run_eval(coco_from_dict(d), preds, all_ids, BDD9)
        cnt = counts(gt_d, all_ids, BDD9, lambda a: a["occluded"] == occ); note_zero(nm, cnt)
        res[nm] = {"AP50": E.stats[1], "AR100": E.stats[8], **cnt}
    res["zero_box_class_slices"] = zero_slices
    res["car_AP50_all"] = res["per_class_all_10cls"]["car"]["AP50"]
    return res


# ---------------- CODA ----------------
def agnostic(preds, topk=100):
    """Set every category to 1, class-agnostic NMS (IoU 0.5) per image, keep the top 100."""
    from torchvision.ops import nms
    by_img = defaultdict(list)
    for p in preds:
        by_img[p["image_id"]].append(p)
    out = []
    for iid, ps in by_img.items():
        b = torch.tensor([p["bbox"] for p in ps], dtype=torch.float32)
        b[:, 2:] += b[:, :2]
        s = torch.tensor([p["score"] for p in ps], dtype=torch.float32)
        keep = nms(b, s, 0.5)[:topk].tolist()
        out += [{"image_id": iid, "category_id": 1, "bbox": ps[i]["bbox"], "score": ps[i]["score"]} for i in keep]
    return out


def eval_coda(preds):
    cdir = DATA / "coda"
    res = {}
    agn = agnostic(preds)
    for key, fn in [("agnostic_corner", "instance_val_agnostic_corner.json"),
                    ("agnostic", "instance_val_agnostic.json")]:
        gt = coco_from_dict(load_json(cdir / fn))
        E = run_eval(gt, agn, gt.getImgIds())
        res[f"AR-{key.replace('_', '-')}"] = E.stats[8]
        if key == "agnostic":
            res["AP-agnostic"] = E.stats[0]
        res[f"n_boxes_{key}"] = len(gt.dataset["annotations"])
    gt = coco_from_dict(load_json(cdir / "instance_val_common.json"))
    E = run_eval(gt, [p for p in preds if 1 <= p["category_id"] <= 7], gt.getImgIds())
    res["AP-common"] = E.stats[0] if E else 0.0
    res["n_boxes_common"] = len(gt.dataset["annotations"])

    info = load_json(REPO / "results" / "data_info.json")
    if info.get("coda_has_fine_classes"):
        classes = load_json(REPO / "configs" / "classes_coda.json")
        novel = [c["id"] for c in classes if not c["common"]]
        fine_d = load_json(cdir / "coda_val_fine.json")
        gt = coco_from_dict(fine_d)
        E = run_eval(gt, preds, gt.getImgIds(), novel)
        rec = E.eval["recall"]  # [T,K,A,M]
        cnt = Counter(a["category_id"] for a in fine_d["annotations"])
        names = {c["id"]: c["name"] for c in classes}
        per = {}
        for k, cid in enumerate(E.params.catIds):
            r = float(rec[0, k, 0, 2])
            per[names[cid]] = {"recall@0.5": r if r > -1 else None, "n_boxes": cnt.get(cid, 0)}
        vals = [v["recall@0.5"] for v in per.values() if v["recall@0.5"] is not None]
        res["novel-recall@0.5"] = float(np.mean(vals)) if vals else None
        res["novel_per_class"] = per
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bdd", "coda"], required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    preds = load_json(a.preds)
    res = eval_bdd(preds) if a.dataset == "bdd" else eval_coda(preds)
    res["preds_file"] = a.preds
    res["n_pred_images"] = len({p["image_id"] for p in preds})
    save_json(res, a.out, indent=2)
    show = {k: v for k, v in res.items() if not isinstance(v, (dict, list))}
    print(a.out, show)
