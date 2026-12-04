"""--gpu-only prints versions and GPU. Otherwise: smoke test of the three models on the first 20 images of bdd_val2k.json."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def gpu_info():
    import transformers
    print("torch", torch.__version__, "| transformers", transformers.__version__)
    print("cuda.is_available() =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), "| torch.version.cuda", torch.version.cuda)


CKPTS = {"gdino": "IDEA-Research/grounding-dino-tiny",
         "owlv2": "google/owlv2-base-patch16-ensemble",
         "sam3": "facebook/sam3"}


def smoke(n_img=20):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from common import DATA, REPO, check_gdino_box_head, draw_boxes, load_json, save_json
    from infer import MODELS, batch_size, load_prompts, run

    gt_path = DATA / "bdd100k" / "bdd_val2k.json"
    img_dir = load_json(REPO / "results" / "data_info.json")["bdd_val_img_dir"]
    classes_path = REPO / "configs" / "classes_bdd.json"
    gt = COCO(str(gt_path))
    imgs = sorted(gt.dataset["images"], key=lambda x: x["id"])[:n_img]
    img_list = [(im["id"], im["file_name"]) for im in imgs]
    ids = [i for i, _ in img_list]
    cat_ids, prompts = load_prompts(classes_path, "p0")
    names = {c["id"]: c["name"] for c in load_json(classes_path)}
    car = next(c["id"] for c in load_json(classes_path) if c["name"] == "car")

    speed, ap50, ok = {}, {}, True
    for m in ["gdino", "owlv2", "sam3"]:
        print(f"===== {m} =====", flush=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        runner = MODELS[m](CKPTS[m], prompts)
        if m == "gdino":
            check_gdino_box_head(runner.model, CKPTS[m])
            print("[smoke] Grounding DINO box-head check passed")
        bs = batch_size(m, img_list, img_dir)
        res, times = run(runner, img_list, img_dir, cat_ids, 0.0, 300, bs)
        save_json(res, REPO / "preds" / f"smoke_bdd20_{m}_p0.json")
        speed[m] = {"sec_per_img": sum(times) / len(times), "batch_size": bs, "n_img": len(times),
                    "max_mem_GB": torch.cuda.max_memory_allocated() / 1024 ** 3,
                    "gpu": torch.cuda.get_device_name(0)}
        if m == "sam3":
            speed[m]["t_img"] = runner.t_img / runner.n_img
            speed[m]["t_cls"] = runner.t_cls / runner.n_cls
            speed[m]["n_classes"] = len(prompts)
        # draw 3 images, top 10 boxes each
        for iid, fn in img_list[:3]:
            r = sorted([x for x in res if x["image_id"] == iid], key=lambda x: -x["score"])[:10]
            draw_boxes(f"{img_dir}/{fn}", [x["bbox"] for x in r], [names[x["category_id"]] for x in r],
                       REPO / "figures" / "sanity_pred" / f"{m}_{Path(fn).stem}.jpg",
                       scores=[x["score"] for x in r])
        # car AP50 on these 20 images only
        dt = gt.loadRes([x for x in res if x["category_id"] == car]) if any(
            x["category_id"] == car for x in res) else None
        if dt is None:
            ap50[m] = 0.0
        else:
            E = COCOeval(gt, dt, "bbox")
            E.params.imgIds = ids
            E.params.catIds = [car]
            E.evaluate(); E.accumulate(); E.summarize()
            ap50[m] = float(E.stats[1])
        print(f"[smoke] {m} car AP50 = {ap50[m]:.4f}", flush=True)
        ok &= ap50[m] > 0.05
        del runner

    save_json(speed, REPO / "results" / "speed.json", indent=2)
    save_json({"car_AP50_first20": ap50, "n_img": n_img, "pass": bool(ok)},
              REPO / "results" / "smoke_ap50.json", indent=2)
    print("[smoke] speed:", speed)
    print("[smoke] car AP50:", ap50, "| criterion", "passed" if ok else "failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    gpu_info()
    if not a.gpu_only:
        smoke()
