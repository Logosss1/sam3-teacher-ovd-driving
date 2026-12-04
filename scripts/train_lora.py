"""LoRA fine-tuning of Grounding DINO-T on SAM 3 pseudo-labels.

python scripts/train_lora.py --labels preds/pseudo_F1.json --name lora_F1 [--r 16] [--max-steps N] [--resume]
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import GDINO_MID, load_gdino, load_json, save_json  # noqa: E402

T0 = time.time()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TARGET = (r"model\.(encoder|decoder)\.layers\.\d+\..*(query|key|value|out_proj|vision_proj|text_proj|"
          r"values_vision_proj|values_text_proj|out_vision_proj|out_text_proj|value_proj|output_proj|fc1|fc2)")
LR, WD, CLIP, EPOCHS = 1e-4, 1e-4, 0.1, 3
SAVE_EVERY, LOG_EVERY = 500, 50


def build(r, resume_dir=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import GroundingDinoModel
    proc, model = load_gdino(GDINO_MID, device=DEV)
    model.config.auxiliary_loss = True  # loss on every decoder layer
    GroundingDinoModel.get_input_embeddings = lambda self: self.text_backbone.get_input_embeddings()
    if resume_dir:
        pm = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
    else:
        pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
                                              target_modules=TARGET))
    head = pm.base_model.model.bbox_embed[0]
    for p in head.parameters():
        p.requires_grad_(True)  # the box head is trained too
    if resume_dir:
        head.load_state_dict(torch.load(os.path.join(resume_dir, "bbox_head.pt"), map_location=DEV))
    pm.print_trainable_parameters()
    return proc, pm


def decoder_loss(loss_dict, cfg):
    """Sum the losses of the 6 decoder layers, weighted as in transformers. The encoder-proposal terms (loss_*_enc) are left out:
    the encoder classification output of the released weights is not calibrated, so that term starts in the tens of thousands and swamps everything else."""
    w = {"loss_ce": 2.0, "loss_bbox": cfg.bbox_loss_coefficient, "loss_giou": cfg.giou_loss_coefficient}
    total = 0.0
    for k, v in loss_dict.items():
        for base, wt in w.items():
            if k == base or (k.startswith(base + "_") and k[len(base) + 1:].isdigit()):
                total = total + wt * v
    return total


def save_adapter(pm, d):
    pm.save_pretrained(d)  # box head not included
    torch.save(pm.base_model.model.bbox_embed[0].state_dict(), os.path.join(d, "bbox_head.pt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=0)  # if memory is short, forward in micro-batches and accumulate gradients; a step is still batch-size images
    ap.add_argument("--time-budget-h", type=float, default=0)  # past this many hours, save a checkpoint and exit (code 3); continue with --resume
    ap.add_argument("--enc-loss", action="store_true")  # add the encoder loss terms (off by default)
    ap.add_argument("--img-dir", default=str(common.DATA / "bdd100k" / "100k" / "train"))
    ap.add_argument("--ckpt-root", default=str(common.SCRATCH / "ckpt"))
    a = ap.parse_args()
    torch.manual_seed(0)

    classes = load_json(common.REPO / "configs" / "classes_coda.json")
    prompt = ". ".join(c["prompt"].lower() for c in classes) + "."  # same prompt for every image
    pos = {c["id"]: i for i, c in enumerate(classes)}                # index of each class in the prompt
    d = load_json(a.labels)
    images = d["images"]
    anns = defaultdict(list)
    for x in d["annotations"]:
        _, _, w, h = x["bbox"]
        anns[x["image_id"]].append({"bbox": x["bbox"], "category_id": pos[x["category_id"]],
                                    "area": w * h, "iscrowd": 0})

    bs = a.batch_size
    g = torch.Generator().manual_seed(0)
    order = [i for _ in range(EPOCHS) for i in torch.randperm(len(images), generator=g).tolist()]
    per_epoch = math.ceil(len(images) / bs)
    batches = [order[e * len(images):(e + 1) * len(images)][k * bs:(k + 1) * bs]
               for e in range(EPOCHS) for k in range(per_epoch)]
    total = len(batches)
    n_steps = min(total, a.max_steps) if a.max_steps else total

    ckpt_dir = os.path.join(a.ckpt_root, a.name)
    adapter_dir = ckpt_dir + "_adapter"
    state_dir = ckpt_dir + "_state"  # checkpoint
    log_path = common.REPO / "logs" / f"train_{a.name}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    start = 0
    resume = a.resume and os.path.exists(os.path.join(state_dir, "step.json"))
    proc, pm = build(a.r, state_dir if resume else None)
    params = [p for p in pm.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    print(f"[train] trainable params {n_train}; {len(images)} images, batch size {bs}, {total} steps in total, this run goes to step {n_steps}", flush=True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    if resume:
        opt.load_state_dict(torch.load(os.path.join(state_dir, "optimizer.pt"), map_location=DEV))
        start = load_json(os.path.join(state_dir, "step.json"))["step"]
        print(f"[train] resuming from step {start}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "lr", "sec_per_step", "max_mem_gb"])

    pm.train()
    losses, t_log = [], time.time()
    for step in range(start, n_steps):
        lr = LR * (1 - step / total)  # linear decay to 0, no warmup
        for gp in opt.param_groups:
            gp["lr"] = lr
        all_ims = [images[i] for i in batches[step]]
        mb = a.micro_batch or len(all_ims)
        parts = [all_ims[k:k + mb] for k in range(0, len(all_ims), mb)]
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for ims in parts:
            pil = [Image.open(os.path.join(a.img_dir, im["file_name"])).convert("RGB") for im in ims]
            vis = proc.image_processor(images=pil, return_tensors="pt", annotations=[
                {"image_id": im["id"], "annotations": anns.get(im["id"], [])} for im in ims])
            txt = proc.tokenizer([prompt] * len(pil), return_tensors="pt", padding=True, return_token_type_ids=True)
            out = pm(pixel_values=vis.pixel_values.to(DEV), pixel_mask=vis.pixel_mask.to(DEV),
                     **{k: v.to(DEV) for k, v in txt.items()},
                     labels=[{k: v.to(DEV) for k, v in l.items()} for l in vis["labels"]])
            loss = out.loss if a.enc_loss else decoder_loss(out.loss_dict, pm.base_model.model.config)
            assert torch.isfinite(loss), f"non-finite loss at step {step}"
            loss = loss * len(ims) / len(all_ims)  # weight by image count so the micro-batches sum to the full-batch mean
            loss.backward()
            loss_val += loss.item()
            del out, loss, vis
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        losses.append(loss_val)
        done = step + 1
        if done % LOG_EVERY == 0 or done == n_steps:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == "cuda" else 0.0
            sec = (time.time() - t_log) / len(losses)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([done, f"{sum(losses) / len(losses):.4f}", f"{lr:.3e}", f"{sec:.3f}", f"{mem:.2f}"])
            print(f"[train] {done}/{n_steps} loss {sum(losses) / len(losses):.4f} {sec:.2f} s/step mem {mem:.2f} GB", flush=True)
            losses, t_log = [], time.time()
        out_of_time = a.time_budget_h and (time.time() - T0) / 3600 > a.time_budget_h and done < n_steps
        if (done % SAVE_EVERY == 0 and done < n_steps) or out_of_time:
            save_adapter(pm, state_dir)
            torch.save(opt.state_dict(), os.path.join(state_dir, "optimizer.pt"))
            save_json({"step": done}, os.path.join(state_dir, "step.json"))   # atomic: a kill mid-write cannot corrupt it
        if out_of_time:
            print(f"TIME_BUDGET stopped at step {done}", flush=True)
            sys.exit(3)

    save_adapter(pm, adapter_dir)
    merged = pm.merge_and_unload()
    merged.save_pretrained(ckpt_dir)  # used for evaluation
    proc.save_pretrained(ckpt_dir)
    del merged, pm, opt
    load_gdino(ckpt_dir, device=DEV)
    print("RELOAD_OK", ckpt_dir, flush=True)


if __name__ == "__main__":
    main()
