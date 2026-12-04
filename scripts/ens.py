"""Prompt ensemble: merge p0 and p1 predictions, per-image per-class NMS (IoU 0.5), keep the top 300."""
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torchvision.ops import batched_nms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import load_json, save_json  # noqa: E402

repo = common.REPO
by = defaultdict(list)
for f in ["coda_gdino_p0.json", "coda_gdino_p1.json"]:
    for p in load_json(repo / "preds" / f):
        by[p["image_id"]].append(p)
out = []
for iid, ps in by.items():
    b = torch.tensor([p["bbox"] for p in ps], dtype=torch.float32)
    b[:, 2:] += b[:, :2]
    s = torch.tensor([p["score"] for p in ps])
    c = torch.tensor([p["category_id"] for p in ps])
    out += [ps[i] for i in batched_nms(b, s, c, 0.5)[:300].tolist()]
save_json(out, repo / "preds" / "coda_gdino_ens.json")
print(len(out), len(by))
