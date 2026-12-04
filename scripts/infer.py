"""Unified inference for the three models.

python scripts/infer.py --model {gdino,owlv2,sam3} --ckpt <Hub name or local dir> \
    --images <COCO json or txt> --img-dir <image dir> --classes <classes file> \
    --prompts {p0,p1,p2} --score-thr 0 --max-dets 300 --out preds/xxx.json
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, clip_xyxy_to_xywh, cxcywh_to_xyxy, load_gdino, load_json, save_json  # noqa: E402

SAVE_EVERY = 200
GDINO_SEP_IDS = {101, 102, 1012, 1029}


# ---------- input ----------
def load_image_list(path):
    """Returns [(image_id, file_name)]. For a txt list the id is the line number (from 1)."""
    if str(path).endswith(".json"):
        d = load_json(path)
        return [(im["id"], im["file_name"]) for im in d["images"]]
    with open(path) as f:
        names = [l.strip() for l in f if l.strip()]
    return [(i + 1, n) for i, n in enumerate(names)]


def load_prompts(classes_path, version):
    classes = load_json(classes_path)
    if version == "p0":
        prompts = [c["prompt"] for c in classes]
    else:
        fn = {"p1": "prompts.json", "p2": "prompts_p2.json"}[version]
        table = load_json(REPO / "configs" / fn)
        prompts = [table[c["name"]] for c in classes]
    return [c["id"] for c in classes], prompts


def finalize(cat_ids, boxes_xyxy, scores, cls_idx, W, H, score_thr, max_dets):
    """Shared post-processing: top max_dets, threshold, clip, drop empty boxes, convert to COCO results."""
    if score_thr > 0:
        m = scores >= score_thr
        boxes_xyxy, scores, cls_idx = boxes_xyxy[m], scores[m], cls_idx[m]
    order = scores.argsort(descending=True)
    if max_dets > 0:
        order = order[:max_dets]
    boxes_xyxy, scores, cls_idx = boxes_xyxy[order], scores[order], cls_idx[order]
    xywh, keep = clip_xyxy_to_xywh(boxes_xyxy.float().cpu(), W, H)
    out = []
    for b, s, c in zip(xywh[keep].tolist(), scores.cpu()[keep].tolist(), cls_idx.cpu()[keep].tolist()):
        out.append({"category_id": int(cat_ids[c]), "bbox": [round(v, 2) for v in b], "score": float(s)})
    return out


# ---------- the three models ----------
class GDino:
    name = "gdino"

    def __init__(self, ckpt, prompts):
        self.proc, self.model = load_gdino(ckpt)
        names = [p.lower() for p in prompts]
        for n in names:
            assert "." not in n and "?" not in n, n
        self.text = ". ".join(names) + "."
        self.C = len(names)
        ids = self.proc(text=self.text, return_tensors="pt")["input_ids"][0].tolist()
        segs, cur = [], []
        for pos, t in enumerate(ids):
            if t in GDINO_SEP_IDS:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(pos)
        if cur:
            segs.append(cur)
        assert len(segs) == self.C, f"got {len(segs)} segments for {self.C} classes"
        self.segs = segs

    @torch.no_grad()
    def __call__(self, imgs, max_dets):
        inp = self.proc(images=imgs, text=[self.text] * len(imgs), return_tensors="pt").to("cuda")
        out = self.model(**inp)
        prob = out.logits.sigmoid()  # [B, 900, 256]
        score = torch.stack([prob[..., s].mean(-1) for s in self.segs], -1)  # [B, 900, C]
        res = []
        for b, im in enumerate(imgs):
            W, H = im.size
            k = score[b].numel() if max_dets <= 0 else min(max_dets, score[b].numel())
            top = score[b].flatten().topk(k)
            q, c = top.indices // self.C, top.indices % self.C
            boxes = cxcywh_to_xyxy(out.pred_boxes[b][q]) * torch.tensor([W, H, W, H], device="cuda")
            res.append((boxes, top.values, c))
        return res


class Owl:
    name = "owlv2"

    def __init__(self, ckpt, prompts):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc = Owlv2Processor.from_pretrained(ckpt)
        self.model = Owlv2ForObjectDetection.from_pretrained(ckpt).cuda().eval()
        self.queries = [f"a photo of a {n}" for n in prompts]
        self.C = len(prompts)

    @torch.no_grad()
    def __call__(self, imgs, max_dets):
        from transformers.image_transforms import center_to_corners_format
        inp = self.proc(text=[self.queries] * len(imgs), images=imgs, return_tensors="pt").to("cuda")
        out = self.model(**inp)
        p = out.logits.sigmoid()  # [B, 3600, C]
        res = []
        for b, im in enumerate(imgs):
            W, H = im.size
            k = p[b].numel() if max_dets <= 0 else min(max_dets, p[b].numel())
            top = p[b].flatten().topk(k)
            loc, c = top.indices // self.C, top.indices % self.C
            boxes = center_to_corners_format(out.pred_boxes[b][loc]) * max(H, W)
            res.append((boxes, top.values, c))
        return res


class Sam3:
    name = "sam3"

    def __init__(self, ckpt, prompts):
        from transformers import Sam3Model, Sam3Processor
        self.proc = Sam3Processor.from_pretrained(ckpt)
        self.model = Sam3Model.from_pretrained(ckpt).cuda().eval()
        self.prompts = prompts
        self.t_img, self.t_cls, self.n_img, self.n_cls = 0.0, 0.0, 0, 0

    @torch.no_grad()
    def __call__(self, imgs, max_dets):
        res = []
        for im in imgs:  # one at a time
            torch.cuda.synchronize(); t0 = time.time()
            img_in = self.proc(images=im, return_tensors="pt").to("cuda")
            sizes = img_in["original_sizes"].tolist()
            vis = self.model.get_vision_features(pixel_values=img_in.pixel_values)
            torch.cuda.synchronize(); t1 = time.time()
            self.t_img += t1 - t0; self.n_img += 1
            B, S, Cs = [], [], []
            for ci, name in enumerate(self.prompts):
                t2 = time.time()
                txt = self.proc(text=name, return_tensors="pt").to("cuda")
                out = self.model(vision_embeds=vis, **txt)
                det = self.proc.post_process_object_detection(out, threshold=0.0, target_sizes=sizes)[0]
                torch.cuda.synchronize()
                self.t_cls += time.time() - t2; self.n_cls += 1
                n = len(det["scores"])
                B.append(det["boxes"]); S.append(det["scores"])
                Cs.append(torch.full((n,), ci, dtype=torch.long, device=det["scores"].device))
            res.append((torch.cat(B), torch.cat(S), torch.cat(Cs)))
        return res


MODELS = {"gdino": GDino, "owlv2": Owl, "sam3": Sam3}


def batch_size(model_name, img_list, img_dir):
    if model_name == "sam3":
        return 1
    # a batch holds same-size images only: BDD100K is all 1280x720 so 8, others (CODA) use 1
    return 8 if "bdd100k" in str(img_dir) else 1


def run(runner, img_list, img_dir, cat_ids, score_thr, max_dets, bs, out_path=None, done=None):
    """img_list: [(id, file_name)]; returns (results, per-image times). With out_path, saves every SAVE_EVERY images."""
    results = list(done["results"]) if done else []
    done_ids = set(done["done_ids"]) if done else set()
    todo = [x for x in img_list if x[0] not in done_ids]
    times, since_save = [], 0
    for i in range(0, len(todo), bs):
        chunk = todo[i:i + bs]
        imgs = [Image.open(os.path.join(img_dir, fn)).convert("RGB") for _, fn in chunk]
        torch.cuda.synchronize(); t0 = time.time()
        dets = runner(imgs, max_dets)
        torch.cuda.synchronize(); dt = (time.time() - t0) / len(chunk)
        for (iid, _), im, (boxes, scores, cls) in zip(chunk, imgs, dets):
            for r in finalize(cat_ids, boxes, scores, cls, im.size[0], im.size[1], score_thr, max_dets):
                r["image_id"] = int(iid)
                results.append(r)
            done_ids.add(iid)
            times.append(dt)
        since_save += len(chunk)
        if out_path and since_save >= SAVE_EVERY:
            save_json({"done_ids": sorted(done_ids), "results": results}, str(out_path) + ".partial")
            print(f"[infer] {len(done_ids)}/{len(img_list)} images saved", flush=True)
            since_save = 0
    return results, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--prompts", default="p0", choices=["p0", "p1", "p2"])
    ap.add_argument("--score-thr", type=float, default=0.0)
    ap.add_argument("--max-dets", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(0)
    out = Path(a.out)
    if out.exists():
        print(f"[infer] {out} exists, skipping"); return
    img_list = load_image_list(a.images)
    cat_ids, prompts = load_prompts(a.classes, a.prompts)
    partial = Path(str(out) + ".partial")
    done = load_json(partial) if partial.exists() else None
    if done:
        print(f"[infer] resume: {len(done['done_ids'])} images done")
    runner = MODELS[a.model](a.ckpt, prompts)
    bs = batch_size(a.model, img_list, a.img_dir)
    results, times = run(runner, img_list, a.img_dir, cat_ids, a.score_thr, a.max_dets, bs, out, done)
    save_json(results, out)
    if partial.exists():
        partial.unlink()
    n_img = len({r["image_id"] for r in results})
    print(f"[infer] done {out}: {len(results)} boxes, {n_img}/{len(img_list)} images with boxes; "
          f"mean this run {sum(times) / max(len(times), 1):.3f} s/img")


if __name__ == "__main__":
    main()
