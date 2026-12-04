"""Kaggle 2xT4 上跑阶段一推理（B1, D2, D1, B2, C4 p1），和集群用同一份 infer.py。

每个任务切成小块，两张卡各一个工作线程按优先级取块，每块调用一次原版 infer.py。
块的输出存在 /kaggle/working/ovd-driving/preds/chunks/，下一次运行把上次的输出加为输入就能续跑。
一个任务的所有块都完成后，按原图片编号合并成和集群同名的 preds/<name>.json。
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
BUDGET_H = float(os.environ.get("BUDGET_H", "10.5"))  # 超过这个小时数就不再开始新的块
BUNDLE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
REPO = WORK / "ovd-driving"
PREDS = REPO / "preds"
CHUNKS = PREDS / "chunks"
LISTS = WORK / "chunk_lists"
LOGS = WORK / "logs"
DATA = Path("/tmp/ovd/data")
BDD = DATA / "bdd100k" / "100k"  # 路径里要有 bdd100k，infer.py 靠它把 BDD 的批大小设成 8
CODA = DATA / "coda" / "images"
os.environ["HF_HOME"] = "/tmp/ovd/hf"
os.environ["MPLBACKEND"] = "Agg"

CKPT = {"gdino": "IDEA-Research/grounding-dino-tiny",
        "owlv2": "google/owlv2-base-patch16-ensemble",
        "sam3": "facebook/sam3"}
CLUSTER_SMOKE = {"gdino": 0.730, "owlv2": 0.699, "sam3": 0.810}  # 集群 A7 的 car AP50
SMOKE_TOL = 0.03


def log(*a):
    print(f"[{(time.time() - T0) / 3600:5.2f}h]", *a, flush=True)


def sh(cmd, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


# ---------- 1. 代码 ----------
def setup_repo():
    if not REPO.exists():
        shutil.copytree(BUNDLE / "ovd-driving", REPO)
    home = Path(os.path.expanduser("~/ovd-driving"))  # common.py 里 REPO = ~/ovd-driving
    if not home.exists():
        home.symlink_to(REPO)
    for d in (CHUNKS, LISTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    # 上一次运行的输出（作为输入加进来）里已完成的块，拷过来续跑
    n = 0
    for f in glob.glob("/kaggle/input/**/ovd-driving/preds/chunks/*/*.json*", recursive=True):
        dst = CHUNKS / Path(f).parent.name / Path(f).name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst); n += 1
    log(f"从上次运行拷来 {n} 个块文件")


def env_info():
    import torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("环境", info)
    (WORK / "env_kaggle.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0", "transformers 版本不对"
    assert torch.cuda.device_count() == 2, "需要 GPU T4 x2"


# ---------- 2. 数据 ----------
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
    log(f"BDD val {nv} 张, train {nt} 张")
    assert nv == len(val) and nt == len(train)

    if not CODA.exists() or len(os.listdir(CODA)) < 4884:
        z = "/tmp/ovd/dl/CODA2022-val.zip"
        os.makedirs("/tmp/ovd/dl", exist_ok=True)
        sh(["gdown", "12JxBdidDFppFMg8mJXsOCpxfotSGRDyO", "-O", z])
        with zipfile.ZipFile(z) as zf:
            zf.extractall(DATA / "coda")
        os.remove(z)
    nc = len([f for f in os.listdir(CODA) if f.endswith(".jpg")])
    log(f"CODA {nc} 张")
    assert nc == 4884


def get_models():
    from huggingface_hub import snapshot_download
    for m in CKPT.values():
        snapshot_download(m)
    os.environ["HF_HUB_OFFLINE"] = "1"  # 之后两张卡只读本地缓存


# ---------- 3. 冒烟测试：前 20 张 BDD val，car AP50 要和集群对得上 ----------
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
        assert p.wait() == 0, "冒烟测试出错，看 logs/smoke_gpu*.log"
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
        speed[g] = [l.strip() for l in open(LOGS / f"smoke_gpu{g}.log") if "s/张" in l]
    out = {"car_AP50_kaggle": res, "car_AP50_cluster": CLUSTER_SMOKE, "tol": SMOKE_TOL, "pass": ok, "speed": speed}
    (WORK / "smoke_kaggle.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log("冒烟测试", out)
    assert ok, "car AP50 和集群差太多，停止"


# ---------- 4. 任务和块 ----------
def gpu_env(gpu):
    e = dict(os.environ); e["CUDA_VISIBLE_DEVICES"] = str(gpu); return e


def infer_cmd(model, images, img_dir, classes, prompts, thr, maxd, out):
    return (f"{sys.executable} -u scripts/infer.py --model {model} --ckpt {CKPT[model]} --images {images} "
            f"--img-dir {img_dir} --classes {classes} --prompts {prompts} --score-thr {thr} "
            f"--max-dets {maxd} --out {out}")


def image_list(kind):
    if kind == "bdd_val":
        return [(i["id"], i["file_name"]) for i in json.load(open(BUNDLE / "lists" / "bdd_val2k.json"))["images"]]
    if kind == "bdd_train":  # 和 infer.py 一样，txt 的图片编号是行号（从 1 开始）
        names = [l.strip() for l in open(BUNDLE / "lists" / "bdd_train5k.txt") if l.strip()]
        return [(i + 1, n) for i, n in enumerate(names)]
    return [(i["id"], i["file_name"]) for i in json.load(open(BUNDLE / "lists" / "coda_val_images.json"))["images"]]


# 优先级顺序：B1、D2、D1 先跑（阶段二要用），再 B2 和 C4 p1。参数和集群 slurm/batch_stage*.txt 完全一样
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
        status[name] = f"{len(done)}/{n_chunks} 块"
        final = PREDS / f"{name}.json"
        if final.exists():
            status[name] = "完成"
            continue
        if len(done) == n_chunks:
            res = []
            for f in done:
                res += json.load(open(f))
            ids = {i for i, _ in image_list(kind)}
            assert {r["image_id"] for r in res} <= ids
            json.dump(res, open(final, "w"))
            status[name] = f"完成（{len(res)} 个框，{len({r['image_id'] for r in res})}/{len(ids)} 张图有框）"
    (WORK / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
    log("状态", status)


def worker(gpu, q, lock):
    while True:
        if (time.time() - T0) / 3600 > BUDGET_H:
            log(f"GPU{gpu} 到时间预算，不再开始新块"); return
        with lock:
            if not q:
                return
            name, lst, out, cmd = q.pop(0)
        t = time.time()
        logf = LOGS / f"{name}_{out.stem}.log"
        log(f"GPU{gpu} 开始 {name}/{out.stem}")
        rc = subprocess.run(cmd, shell=True, cwd=REPO, env=gpu_env(gpu),
                            stdout=open(logf, "a"), stderr=subprocess.STDOUT).returncode
        log(f"GPU{gpu} 结束 {name}/{out.stem} rc={rc} 用时 {(time.time() - t) / 60:.1f} 分钟")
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
    log(f"待做 {len(q)} 块")
    lock = threading.Lock()
    ts = [threading.Thread(target=worker, args=(g, q, lock)) for g in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    merge_done()
    log("结束")


if __name__ == "__main__":
    main()
