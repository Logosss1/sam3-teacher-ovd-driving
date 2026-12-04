"""Stage-one inference on Kaggle 2xT4 (zero-shot BDD100K and CODA, pseudo-label inference, prompt variant p1), using the same infer.py as the cluster.

Each job is split into chunks; one worker thread per GPU takes chunks by priority and calls infer.py once per chunk.
Chunk outputs go to /kaggle/working/ovd-driving/preds/chunks/; add the last output as input to resume in the next run.
When all chunks of a job are done they are merged by image id into preds/<name>.json (same name as on the cluster).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

T0 = time.time()
BUDGET_H = float(os.environ.get("BUDGET_H", "10.5"))  # do not start new chunks after this many hours
BUNDLE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
REPO = WORK / "ovd-driving"
PREDS = REPO / "preds"
CHUNKS = PREDS / "chunks"
LISTS = WORK / "chunk_lists"
LOGS = WORK / "logs"
DATA = Path("/tmp/ovd/data")
BDD = DATA / "bdd100k" / "100k"  # path must contain bdd100k: infer.py uses it to set batch size 8 for BDD
CODA = DATA / "coda" / "images"
os.environ["HF_HOME"] = "/tmp/ovd/hf"
os.environ["MPLBACKEND"] = "Agg"

CKPT = {"gdino": "IDEA-Research/grounding-dino-tiny",
        "owlv2": "google/owlv2-base-patch16-ensemble",
        "sam3": "facebook/sam3"}
CLUSTER_SMOKE = {"gdino": 0.730, "owlv2": 0.699, "sam3": 0.810}  # car AP50 from the cluster smoke test
SMOKE_TOL = 0.03


def log(*a):
    print(f"[{(time.time() - T0) / 3600:5.2f}h]", *a, flush=True)


def sh(cmd, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


# ---------- 1. code ----------
def setup_repo():
    if not REPO.exists():
        shutil.copytree(BUNDLE / "ovd-driving", REPO)
    home = Path(os.path.expanduser("~/ovd-driving"))  # kept from the first runs, when common.py expected the repo at ~/ovd-driving
    if not home.exists():
        home.symlink_to(REPO)
    for d in (CHUNKS, LISTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    # copy finished chunks from the previous run's output (added as input) to resume
    n = 0
    for f in glob.glob("/kaggle/input/**/ovd-driving/preds/chunks/*/*.json*", recursive=True):
        dst = CHUNKS / Path(f).parent.name / Path(f).name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst); n += 1
    log(f"copied {n} chunk files from the previous run")


def env_info():
    import torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("env", info)
    (WORK / "env_kaggle.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0", "wrong transformers version"
    assert torch.cuda.device_count() == 2, "need GPU T4 x2"


# ---------- 2. data ----------
def need_names():
    val = [im["file_name"] for im in json.load(open(BUNDLE / "lists" / "bdd_val2k.json"))["images"]]
    train = [l.strip() for l in open(BUNDLE / "lists" / "bdd_train5k.txt") if l.strip()]
    return val, train


def get_data():
    val, train = need_names()
    if not (BDD / "val").exists() or len(os.listdir(BDD / "val")) < len(val) or \
            not (BDD / "train").exists() or len(os.listdir(BDD / "train")) < len(train):
        from huggingface_hub import hf_hub_download
        z = hf_hub_download("Xing1210/bdd100k", "bdd100k_images_100k.zip", repo_type="dataset",
                            local_dir="/tmp/ovd/dl")
        want = {f"100k/val/{n}" for n in val} | {f"100k/train/{n}" for n in train}
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if m in want]
            zf.extractall(DATA / "bdd100k", members)
        os.remove(z)
    nv, nt = len(os.listdir(BDD / "val")), len(os.listdir(BDD / "train"))
    log(f"BDD val {nv} images, train {nt} images")
    assert nv == len(val) and nt == len(train)

    if not CODA.exists() or len(os.listdir(CODA)) < 4884:
        z = "/tmp/ovd/dl/CODA2022-val.zip"
        os.makedirs("/tmp/ovd/dl", exist_ok=True)
        sh(["gdown", "12JxBdidDFppFMg8mJXsOCpxfotSGRDyO", "-O", z])
        with zipfile.ZipFile(z) as zf:
            zf.extractall(DATA / "coda")
        os.remove(z)
    nc = len([f for f in os.listdir(CODA) if f.endswith(".jpg")])
    log(f"CODA {nc} images")
    assert nc == 4884


def get_models():
    from huggingface_hub import snapshot_download
    for m in CKPT.values():
        snapshot_download(m)
    os.environ["HF_HUB_OFFLINE"] = "1"  # from here both GPUs read the local cache only


# ---------- 3. smoke test: first 20 BDD val images, car AP50 must match the cluster ----------
def smoke():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt_path = BUNDLE / "lists" / "bdd_val2k.json"
    gt = COCO(str(gt_path))
    imgs = sorted(gt.dataset["images"], key=lambda x: x["id"])[:20]
    lst = LISTS / "smoke20.json"
    lst.write_text(json.dumps({"images": [{"id": i["id"], "file_name": i["file_name"]} for i in imgs]}))
    car = next(c["id"] for c in json.load(open(REPO / "configs" / "classes_bdd.json")) if c["name"] == "car")
    res, procs = {}, []
    for gpu, ms in ((0, ["gdino", "owlv2"]), (1, ["sam3"])):
        cmd = " && ".join(infer_cmd(m, lst, BDD / "val", "configs/classes_bdd.json", "p0", 0, 300,
                                    WORK / "smoke" / f"{m}.json") for m in ms)
        procs.append(subprocess.Popen(cmd, shell=True, cwd=REPO, env=gpu_env(gpu),
                                      stdout=open(LOGS / f"smoke_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT))
    for p in procs:
        assert p.wait() == 0, "smoke test failed, see logs/smoke_gpu*.log"
    ok = True
    for m in CKPT:
        dets = [d for d in json.load(open(WORK / "smoke" / f"{m}.json")) if d["category_id"] == car]
        E = COCOeval(gt, gt.loadRes(dets), "bbox")
        E.params.imgIds = [i["id"] for i in imgs]; E.params.catIds = [car]
        E.evaluate(); E.accumulate(); E.summarize()
        res[m] = float(E.stats[1])
        ok &= abs(res[m] - CLUSTER_SMOKE[m]) <= SMOKE_TOL
    speed = {}
    for g in (0, 1):
        speed[g] = [l.strip() for l in open(LOGS / f"smoke_gpu{g}.log") if "s/img" in l]
    out = {"car_AP50_kaggle": res, "car_AP50_cluster": CLUSTER_SMOKE, "tol": SMOKE_TOL, "pass": ok, "speed": speed}
    (WORK / "smoke_kaggle.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log("smoke test", out)
    assert ok, "car AP50 too far from the cluster value, stopping"


# ---------- 4. jobs and chunks ----------
def gpu_env(gpu):
    e = dict(os.environ); e["CUDA_VISIBLE_DEVICES"] = str(gpu); return e


def infer_cmd(model, images, img_dir, classes, prompts, thr, maxd, out):
    return (f"{sys.executable} -u scripts/infer.py --model {model} --ckpt {CKPT[model]} --images {images} "
            f"--img-dir {img_dir} --classes {classes} --prompts {prompts} --score-thr {thr} "
            f"--max-dets {maxd} --out {out}")


def image_list(kind):
    if kind == "bdd_val":
        return [(i["id"], i["file_name"]) for i in json.load(open(BUNDLE / "lists" / "bdd_val2k.json"))["images"]]
    if kind == "bdd_train":  # as in infer.py, image id for a txt list is the line number (from 1)
        names = [l.strip() for l in open(BUNDLE / "lists" / "bdd_train5k.txt") if l.strip()]
        return [(i + 1, n) for i, n in enumerate(names)]
    return [(i["id"], i["file_name"]) for i in json.load(open(BUNDLE / "lists" / "coda_val_images.json"))["images"]]


# priority: BDD100K zero-shot and the two pseudo-label jobs first (needed by stage two), then CODA zero-shot and p1. Arguments identical to slurm/batch_stage*.txt
TASKS = [
    # name,              model,  images,     classes,                    prompts, thr, maxd, chunk
    ("bdd_gdino_p0",     "gdino", "bdd_val",   "configs/classes_bdd.json",  "p0", 0,    300, 1000),
    ("bdd_owlv2_p0",     "owlv2", "bdd_val",   "configs/classes_bdd.json",  "p0", 0,    300, 2000),
    ("bdd_sam3_p0",      "sam3",  "bdd_val",   "configs/classes_bdd.json",  "p0", 0,    300, 500),
    ("pseudo_gdino_raw", "gdino", "bdd_train", "configs/classes_coda.json", "p0", 0,    300, 1000),
    ("pseudo_sam3_raw",  "sam3",  "bdd_train", "configs/classes_coda.json", "p0", 0.05, 0,   250),
    ("coda_gdino_p0",    "gdino", "coda",      "configs/classes_coda.json", "p0", 0,    300, 500),
    ("coda_owlv2_p0",    "owlv2", "coda",      "configs/classes_coda.json", "p0", 0,    300, 1250),
    ("coda_gdino_p1",    "gdino", "coda",      "configs/classes_coda.json", "p1", 0,    300, 500),
    ("coda_sam3_p0",     "sam3",  "coda",      "configs/classes_coda.json", "p0", 0,    300, 250),
]
IMG_DIR = {"bdd_val": BDD / "val", "bdd_train": BDD / "train", "coda": CODA}


def build_chunks():
    q = []
    for name, model, kind, classes, pr, thr, maxd, size in TASKS:
        if (PREDS / f"{name}.json").exists():
            continue
        lst = image_list(kind)
        for k in range(0, len(lst), size):
            f = LISTS / name / f"{k // size:03d}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"images": [{"id": i, "file_name": n} for i, n in lst[k:k + size]]}))
            out = CHUNKS / name / f"{k // size:03d}.json"
            if not out.exists():
                q.append((name, f, out, infer_cmd(model, f, IMG_DIR[kind], classes, pr, thr, maxd, out)))
    return q


def merge_done():
    status = {}
    for name, model, kind, *_ , size in TASKS:
        n_chunks = -(-len(image_list(kind)) // size)
        done = sorted((CHUNKS / name).glob("[0-9][0-9][0-9].json")) if (CHUNKS / name).exists() else []
        status[name] = f"{len(done)}/{n_chunks} chunks"
        final = PREDS / f"{name}.json"
        if final.exists():
            status[name] = "done"
            continue
        if len(done) == n_chunks:
            res = []
            for f in done:
                res += json.load(open(f))
            ids = {i for i, _ in image_list(kind)}
            assert {r["image_id"] for r in res} <= ids
            json.dump(res, open(final, "w"))
            status[name] = f"done ({len(res)} boxes, {len({r['image_id'] for r in res})}/{len(ids)} images with boxes)"
    (WORK / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
    log("status", status)


def worker(gpu, q, lock):
    while True:
        if (time.time() - T0) / 3600 > BUDGET_H:
            log(f"GPU{gpu} time budget reached, no new chunks"); return
        with lock:
            if not q:
                return
            name, lst, out, cmd = q.pop(0)
        t = time.time()
        logf = LOGS / f"{name}_{out.stem}.log"
        log(f"GPU{gpu} start {name}/{out.stem}")
        rc = subprocess.run(cmd, shell=True, cwd=REPO, env=gpu_env(gpu),
                            stdout=open(logf, "a"), stderr=subprocess.STDOUT).returncode
        log(f"GPU{gpu} end {name}/{out.stem} rc={rc} took {(time.time() - t) / 60:.1f} min")
        with lock:
            merge_done()


def main():
    setup_repo()
    env_info()
    get_data()
    get_models()
    if not (WORK / "smoke_kaggle.json").exists() and os.environ.get("SKIP_SMOKE") != "1":
        smoke()
    q = build_chunks()
    log(f"{len(q)} chunks to do")
    lock = threading.Lock()
    ts = [threading.Thread(target=worker, args=(g, q, lock)) for g in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    merge_done()
    log("done")


if __name__ == "__main__":
    main()
