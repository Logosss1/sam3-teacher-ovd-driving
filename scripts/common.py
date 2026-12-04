"""共用工具：路径、JSON 读写、框格式转换、画框、加载 Grounding DINO（带框头检查）。"""
import json
import os
from pathlib import Path

import torch

REPO = Path(os.path.expanduser("~/ovd-driving"))
SCRATCH = Path(f"/scratch/{os.environ.get('USER', 'user')}/ovd")
DATA = SCRATCH / "data"
GDINO_MID = "IDEA-Research/grounding-dino-tiny"


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(obj, p, indent=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, p)


# ---------- 框格式 ----------
def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def clip_xyxy_to_xywh(boxes, W, H):
    """xyxy 像素框 -> 裁到图内 -> [x, y, w, h]；返回 (xywh, keep_mask)，丢掉宽或高 <= 0 的框。"""
    b = boxes.clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, W)
    b[:, 1::2] = b[:, 1::2].clamp(0, H)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    keep = (w > 0) & (h > 0)
    xywh = torch.stack([b[:, 0], b[:, 1], w, h], -1)
    return xywh, keep


# ---------- 画框 ----------
def draw_boxes(img_path, boxes_xywh, labels, out_path, scores=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(img)
    for i, (b, lab) in enumerate(zip(boxes_xywh, labels)):
        x, y, w, h = b
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, lw=2, ec="lime"))
        txt = lab if scores is None else f"{lab} {scores[i]:.2f}"
        ax.text(x, max(y - 3, 0), txt, color="black", fontsize=8,
                bbox=dict(facecolor="lime", alpha=0.7, pad=1, lw=0))
    ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ---------- Grounding DINO ----------
def _gdino_ckpt_file(path):
    if os.path.isdir(path):
        return os.path.join(path, "model.safetensors")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(path, "model.safetensors")


def check_gdino_box_head(model, path):
    """PLAN A7 第 1 条的断言。通过返回 True，否则抛 AssertionError。"""
    from safetensors import safe_open
    f = safe_open(_gdino_ckpt_file(path), "pt")
    keys = list(f.keys())
    k = next(k for k in ("bbox_embed.0.layers.0.weight",
                         "model.decoder.bbox_embed.0.layers.0.weight") if k in keys)
    assert torch.equal(model.bbox_embed[0].layers[0].weight.detach().cpu(), f.get_tensor(k)), \
        "bbox_embed[0] 权重和 checkpoint 不一致"
    assert model.model.decoder.bbox_embed[0].layers[0].weight is model.bbox_embed[5].layers[0].weight, \
        "decoder.bbox_embed 和 model.bbox_embed 没有共享"
    return True


def _repair_gdino_box_head(model, path):
    """PLAN A7 退路：把 safetensors 里框头张量拷进 model.bbox_embed[0]，再让 decoder 共享。"""
    from safetensors import safe_open
    f = safe_open(_gdino_ckpt_file(path), "pt")
    keys = list(f.keys())
    prefix = next(p for p in ("bbox_embed.0.", "model.decoder.bbox_embed.0.")
                  if any(k.startswith(p) for k in keys))
    sd = {k[len(prefix):]: f.get_tensor(k) for k in keys if k.startswith(prefix)}
    dev = next(model.parameters()).device
    with torch.no_grad():
        for name, p in model.bbox_embed[0].named_parameters():
            p.copy_(sd[name].to(dev))
    model.model.decoder.bbox_embed = model.bbox_embed


def load_gdino(path=GDINO_MID, device="cuda"):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
    try:
        check_gdino_box_head(model, path)
        print("[load_gdino] 框头检查通过")
    except AssertionError as e:
        print(f"[load_gdino] 框头检查失败（{e}），执行退路修复")
        _repair_gdino_box_head(model, path)
        check_gdino_box_head(model, path)
        print("[load_gdino] 修复后框头检查通过")
    return proc, model
