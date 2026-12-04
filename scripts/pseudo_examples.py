"""Pick 10 random images (seed 0) from pseudo_F1.json and draw the pseudo-label boxes. Only these 10 images are read from the original zip."""
import random
import sys
from pathlib import Path

from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import draw_boxes, load_json  # noqa: E402

URL = "https://huggingface.co/datasets/Xing1210/bdd100k/resolve/main/bdd100k_images_100k.zip"
repo = common.REPO
d = load_json(repo / "preds" / "pseudo_F1.json")
names = {c["id"]: c["name"] for c in d["categories"]}
random.seed(0)
picks = random.sample(d["images"], 10)
img_dir = repo / "data" / "bdd100k" / "train_examples"
out_dir = repo / "figures" / "pseudo_examples"
img_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
with RemoteZip(URL) as z:
    members = {n.split("/")[-1]: n for n in z.namelist() if "/train/" in n}
    for im in picks:
        (img_dir / im["file_name"]).write_bytes(z.read(members[im["file_name"]]))
for im in picks:
    anns = [a for a in d["annotations"] if a["image_id"] == im["id"]]
    draw_boxes(img_dir / im["file_name"], [a["bbox"] for a in anns], [names[a["category_id"]] for a in anns],
               out_dir / im["file_name"], scores=[a["score"] for a in anns])
    print(im["file_name"], len(anns))
