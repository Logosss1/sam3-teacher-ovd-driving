"""Data prep: convert BDD100K and CODA annotations to COCO format, sample, count slices, draw sanity images.

python scripts/prep_data.py --part bdd  --bdd-labels <zip or json> --bdd-val-dir <val image dir> --bdd-train-dir <train image dir>
python scripts/prep_data.py --part coda --coda-img-dir <jpg dir> --coda-ann <annotations.json>
"""
import argparse
import json
import os
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, REPO, draw_boxes, load_json, save_json  # noqa: E402

BDD_CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
               "traffic light", "traffic sign"]
RENAME_2018 = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
CODA_FIXED = ["pedestrian", "cyclist", "car", "truck", "tram", "tricycle", "bus", "bicycle", "moped",
              "motorcycle", "stroller", "wheelchair", "cart", "trailer", "construction vehicle",
              "recreational vehicle", "dog", "barrier", "bollard", "warning sign", "sentry box",
              "traffic box", "traffic cone", "traffic island", "traffic light", "traffic sign", "debris",
              "suitcase", "dustbin", "concrete block", "machinery", "chair", "phone booth", "basket"]
CODA_COMMON = ["pedestrian", "cyclist", "car", "truck", "tram", "tricycle", "bus"]


def sample(names, k):
    return sorted(random.Random(0).sample(sorted(names), k))


# ---------------- BDD100K ----------------
def read_bdd_val_frames(path):
    """Returns (layout, [{name, attributes, labels:[{category, attributes, box2d}]}]); reads the val part only."""
    def norm_2018_file(d):
        assert "attributes" in d, "layout 2: file has no attributes"
        objs = d["frames"][0]["objects"] if d.get("frames") else []
        name = d["name"] if d["name"].endswith(".jpg") else d["name"] + ".jpg"
        return {"name": name, "attributes": d["attributes"],
                "labels": [{"category": o["category"], "attributes": o.get("attributes", {}),
                            "box2d": o["box2d"]} for o in objs if "box2d" in o]}

    if str(path).endswith(".zip"):
        z = zipfile.ZipFile(path)
        names = z.namelist()
        det = [n for n in names if n.endswith("det_val.json")]
        merged = [n for n in names if n.endswith("bdd100k_labels_images_val.json")]
        per = [n for n in names if ("/100k/val/" in n or n.startswith("100k/val/")) and n.endswith(".json")]
        if det:
            return "layout1_det_val", json.loads(z.read(det[0]))
        if merged:
            return "layout3_merged_2018", json.loads(z.read(merged[0]))
        if per:
            return "layout2_per_image_2018", [norm_2018_file(json.loads(z.read(n))) for n in sorted(per)]
        raise SystemExit(f"unknown label layout, first 20 zip entries: {names[:20]}")
    d = load_json(path)
    layout = "layout3_merged_2018" if "labels_images_val" in str(path) else "layout1_det_val"
    return layout, d


def prep_bdd(a):
    layout, frames = read_bdd_val_frames(a.bdd_labels)
    print(f"[bdd] label layout {layout}, {len(frames)} val frames")
    cat2id = {n: i + 1 for i, n in enumerate(BDD_CLASSES)}
    save_json([{"id": cat2id[n], "name": n, "prompt": n} for n in BDD_CLASSES],
              REPO / "configs" / "classes_bdd.json", indent=1)

    by_name = {fr["name"]: fr for fr in frames}
    val_jpgs = sorted(f for f in os.listdir(a.bdd_val_dir) if f.endswith(".jpg"))
    # three checks
    missing = [n for n in val_jpgs if n not in by_name]
    no_attr = [n for n, fr in by_name.items()
               if "weather" not in fr.get("attributes", {}) or "timeofday" not in fr.get("attributes", {})]
    boxes = [l for fr in frames for l in (fr.get("labels") or []) if l.get("box2d")]
    no_occ = sum(1 for l in boxes if "occluded" not in (l.get("attributes") or {}))
    checks = {"val_jpgs": len(val_jpgs), "val_jpgs_without_label": len(missing),
              "frames_without_weather_or_timeofday": len(no_attr), "boxes_without_occluded": no_occ}
    print("[bdd] checks", checks)
    assert len(val_jpgs) == 10000 and not missing and not no_attr and no_occ == 0, checks

    val_names = sample(val_jpgs, 2000)
    images, anns, aid = [], [], 1
    for iid, n in enumerate(val_names, 1):
        fr = by_name[n]
        images.append({"id": iid, "file_name": n, "width": 1280, "height": 720,
                       "weather": fr["attributes"]["weather"], "timeofday": fr["attributes"]["timeofday"]})
        for l in fr.get("labels") or []:
            cat = RENAME_2018.get(l["category"], l["category"])
            if cat not in cat2id or not l.get("box2d"):
                continue
            b = l["box2d"]
            w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
            if w <= 0 or h <= 0:
                continue
            anns.append({"id": aid, "image_id": iid, "category_id": cat2id[cat],
                         "bbox": [b["x1"], b["y1"], w, h], "area": w * h, "iscrowd": 0,
                         "occluded": bool(l["attributes"].get("occluded", False))})
            aid += 1
    cats = [{"id": cat2id[n], "name": n} for n in BDD_CLASSES]
    out = DATA / "bdd100k" / "bdd_val2k.json"
    save_json({"images": images, "annotations": anns, "categories": cats}, out)
    (REPO / "results" / "bdd_val2k_files.txt").write_text("\n".join(val_names) + "\n")

    train_jpgs = sorted(f for f in os.listdir(a.bdd_train_dir) if f.endswith(".jpg"))
    assert len(train_jpgs) == 70000, len(train_jpgs)
    train5k = sample(train_jpgs, 5000)
    (DATA / "bdd100k" / "bdd_train5k.txt").write_text("\n".join(train5k) + "\n")
    (REPO / "results" / "bdd_train5k.txt").write_text("\n".join(train5k) + "\n")

    id2name = {c["id"]: c["name"] for c in cats}
    stats = {"n_images": len(images), "n_boxes": len(anns),
             "timeofday": dict(Counter(im["timeofday"] for im in images)),
             "weather": dict(Counter(im["weather"] for im in images)),
             "boxes_per_class": {id2name[k]: v for k, v in Counter(x["category_id"] for x in anns).items()},
             "small_boxes": sum(1 for x in anns if x["area"] < 32 * 32),
             "occluded_boxes": sum(1 for x in anns if x["occluded"])}
    save_json(stats, REPO / "results" / "bdd_val2k_stats.json", indent=2)

    info_p = REPO / "results" / "data_info.json"
    info = load_json(info_p) if info_p.exists() else {}
    info.update({"bdd_labels_file": str(a.bdd_labels), "bdd_labels_layout": layout,
                 "bdd_label_checks": checks, "bdd_val_img_dir": str(a.bdd_val_dir),
                 "bdd_train_img_dir": str(a.bdd_train_dir)})
    if a.bdd_labels_url:
        info["bdd_labels_url"] = a.bdd_labels_url
    save_json(info, info_p, indent=2)

    from pycocotools.coco import COCO
    COCO(str(out))
    for im in images[:5]:
        aa = [x for x in anns if x["image_id"] == im["id"]]
        draw_boxes(f"{a.bdd_val_dir}/{im['file_name']}", [x["bbox"] for x in aa],
                   [id2name[x["category_id"]] for x in aa],
                   REPO / "figures" / "sanity_gt" / f"bdd_{Path(im['file_name']).stem}.jpg")
    print("[bdd] done", stats)


# ---------------- CODA ----------------
def prep_coda(a):
    ann = load_json(a.coda_ann)
    cdir = DATA / "coda"
    agn = load_json(cdir / "instance_val_agnostic.json")
    common = load_json(cdir / "instance_val_common.json")
    present = sorted({x["category_id"] for x in ann["annotations"]})
    schema = {"top_keys": list(ann.keys()), "image_keys": list(ann["images"][0].keys()),
              "annotation_keys": list(ann["annotations"][0].keys()), "categories": ann["categories"],
              "n_distinct_category_id_in_annotations": len(present)}
    save_json(schema, REPO / "results" / "coda_schema.json", indent=2)

    fn2id = {im["file_name"]: im["id"] for im in agn["images"]}
    src_id2fn = {im["id"]: im["file_name"] for im in ann["images"]}
    anns = []
    for i, x in enumerate(ann["annotations"], 1):
        fn = src_id2fn[x["image_id"]]
        w, h = x["bbox"][2], x["bbox"][3]
        anns.append({"id": i, "image_id": fn2id[fn], "category_id": x["category_id"], "bbox": x["bbox"],
                     "area": w * h, "iscrowd": int(bool(x.get("iscrowd", 0)))})
    fine = len(present) > 7
    if fine:
        names = {c["id"]: c["name"] for c in ann["categories"]}
        got = [names.get(i, "<missing>").lower() for i in range(1, 8)]
        n_common = sum(1 for x in ann["annotations"] if 1 <= x["category_id"] <= 7)
        ok = (got == CODA_COMMON and n_common == len(common["annotations"])
              and len(ann["annotations"]) == len(agn["annotations"]))
        if not ok and a.accept_coda_check:
            print("[coda] check not fully passed (tram missing), accepted via --accept-coda-check")
        elif not ok:
            print("[coda] check failed, stopping.", {"id1-7 names": got, "id1-7 boxes": n_common, "common annotations": len(common["annotations"]), "total boxes": len(ann["annotations"]), "agnostic annotations": len(agn["annotations"])})
            raise SystemExit(2)
        classes = []
        for cid in present:
            n = names[cid]
            if n.lower() == "misc":
                continue
            p = n.replace("_", " ").replace("suitcace", "suitcase")
            classes.append({"id": cid, "name": n, "prompt": p, "common": cid <= 7})
    else:
        classes = [{"id": i + 1, "name": n, "prompt": n, "common": n in CODA_COMMON}
                   for i, n in enumerate(CODA_FIXED)]
    save_json(classes, REPO / "configs" / "classes_coda.json", indent=1)
    cats = ann["categories"]
    out = cdir / "coda_val_fine.json"
    save_json({"images": agn["images"], "annotations": anns, "categories": cats}, out)

    jpgs = {f for f in os.listdir(a.coda_img_dir) if f.endswith(".jpg")}
    official = {Path(im["file_name"]).name for im in agn["images"]}
    info_p = REPO / "results" / "data_info.json"
    info = load_json(info_p) if info_p.exists() else {}
    info.update({"coda_img_dir": str(a.coda_img_dir), "coda_has_fine_classes": fine,
                 "coda_n_jpg": len(jpgs), "coda_official_filenames_match": jpgs == official,
                 "coda_n_classes_used": len(classes)})
    save_json(info, info_p, indent=2)

    from pycocotools.coco import COCO
    COCO(str(out))
    id2name = {c["id"]: c["name"] for c in cats}
    for im in agn["images"][:5]:
        aa = [x for x in anns if x["image_id"] == im["id"]]
        draw_boxes(f"{a.coda_img_dir}/{Path(im['file_name']).name}", [x["bbox"] for x in aa],
                   [id2name.get(x["category_id"], str(x["category_id"])) for x in aa],
                   REPO / "figures" / "sanity_gt" / f"coda_{Path(im['file_name']).stem}.jpg")
    print(f"[coda] done: fine={fine}, {len(classes)} classes, {len(anns)} boxes, {len(jpgs)} jpgs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["bdd", "coda"], required=True)
    ap.add_argument("--bdd-labels"); ap.add_argument("--bdd-labels-url")
    ap.add_argument("--bdd-val-dir"); ap.add_argument("--bdd-train-dir")
    ap.add_argument("--coda-img-dir"); ap.add_argument("--coda-ann")
    ap.add_argument("--accept-coda-check", action="store_true", help="accept the check when CODA categories lack id 5 (tram) but box counts match")
    a = ap.parse_args()
    prep_bdd(a) if a.part == "bdd" else prep_coda(a)
