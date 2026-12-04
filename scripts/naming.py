"""Extra analysis: are failures on CODA "not seen" or "not named"?

For each ground-truth box (IoU 0.5):
  named      a prediction of the same class matches it (within that class's top 100)
  misnamed   no same-class match, but one of the class-agnostic top 100 boxes (same processing as AR-agnostic) covers it
  not_found  neither
python scripts/naming.py --models gdino_p0 owlv2_p0 sam3_p0 gdino_p1
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torchvision.ops import box_iou, nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json, save_json  # noqa: E402

KINDS = ["named", "misnamed", "not_found"]


def xyxy(boxes):
    b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    b[:, 2:] += b[:, :2]
    return b


def analyze(preds, gt_by, meta, novel):
    by = defaultdict(list)
    for p in preds:
        by[p["image_id"]].append(p)
    rows = []  # one row per ground-truth box
    for iid, gts in gt_by.items():
        ps = by.get(iid, [])
        g = xyxy([a["bbox"] for a in gts])
        if ps:
            b = xyxy([p["bbox"] for p in ps])
            s = torch.tensor([p["score"] for p in ps])
            c = torch.tensor([p["category_id"] for p in ps])
            agn = b[nms(b, s, 0.5)[:100]]
            hit_agn = (box_iou(g, agn) >= 0.5).any(1)
        for k, a in enumerate(gts):
            kind, wrong = "not_found", None
            if ps:
                idx = (c == a["category_id"]).nonzero().flatten()
                idx = idx[s[idx].argsort(descending=True)[:100]]
                if len(idx) and (box_iou(g[k:k + 1], b[idx]) >= 0.5).any():
                    kind = "named"
                elif hit_agn[k]:
                    kind = "misnamed"
                    ov = (box_iou(g[k:k + 1], b)[0] >= 0.5).nonzero().flatten()
                    wrong = int(c[ov[s[ov].argmax()]]) if len(ov) else None  # what the top-scoring covering box called it
            m = meta[iid]
            w, h = a["bbox"][2], a["bbox"][3]
            size = "small" if w * h < 32 ** 2 else "medium" if w * h < 96 ** 2 else "large"
            rows.append({"cat": a["category_id"], "kind": kind, "wrong": wrong, "novel": a["category_id"] in novel,
                         "period": m["period"], "weather": m["weather"], "size": size})
    return rows


def summarize(rows, names):
    def frac(sel):
        n = len(sel)
        cnt = Counter(r["kind"] for r in sel)
        return {"n_boxes": n, **{k: cnt[k] / n if n else None for k in KINDS}}
    nov = [r for r in rows if r["novel"]]
    out = {"all": frac(rows), "common": frac([r for r in rows if not r["novel"]]), "novel": frac(nov)}
    for key in ["period", "weather", "size"]:
        out[f"novel_by_{key}"] = {v: frac([r for r in nov if r[key] == v]) for v in sorted({r[key] for r in nov})}
    out["per_class"] = {names[c]: frac([r for r in rows if r["cat"] == c]) for c in names}
    conf = Counter((names[r["cat"]], names.get(r["wrong"], "?")) for r in nov if r["kind"] == "misnamed")
    out["novel_top_confusions"] = [{"gt": a, "called": b, "n": n} for (a, b), n in conf.most_common(15)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gdino_p0", "owlv2_p0", "sam3_p0"])
    a = ap.parse_args()
    data, repo = common.DATA, common.REPO
    classes = load_json(repo / "configs" / "classes_coda.json")
    names = {c["id"]: c["name"] for c in classes}
    novel = {c["id"] for c in classes if not c["common"]}
    fine = load_json(data / "coda" / "coda_val_fine.json")
    raw = {im["file_name"].split("/")[-1]: im for im in load_json(data / "coda" / "annotations.json")["images"]}
    meta = {im["id"]: raw[im["file_name"].split("/")[-1]] for im in fine["images"]}
    gt_by = defaultdict(list)
    for an in fine["annotations"]:
        if an["category_id"] in names and not an.get("iscrowd"):
            gt_by[an["image_id"]].append(an)
    res = {"rule": "IoU>=0.5; named: same-class box in that class's top 100; misnamed: only in class-agnostic NMS top 100"}
    for m in a.models:
        res[m] = summarize(analyze(load_json(repo / "preds" / f"coda_{m}.json"), gt_by, meta, novel), names)
        print(m, {k: {x: round(y, 3) if isinstance(y, float) else y for x, y in res[m][k].items()} for k in ["all", "common", "novel"]})
    save_json(res, repo / "results" / "naming_vs_localization.json", indent=2)
