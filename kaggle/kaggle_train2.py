"""Stage two, batch 2 on Kaggle 2xT4: resume F0, the student self-training control S, and five short trainings for the image-selection experiment; inference follows each training.

Differences from kaggle_train.py: pseudo-label files and the F0 checkpoint are copied from the input dataset (no D3 or trial run again);
both GPUs share one priority queue and take the next job when free; one progress line per GPU is printed every 5 minutes;
each model is evaluated with eval.py right after inference and the main metrics are printed, without waiting for the whole version.
A run lasts at most 12 hours: at the time budget it saves a checkpoint and exits; the next version resumes once the previous output is added as input.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = glob.glob("/kaggle/input/**/kaggle_run.py", recursive=True)
assert len(RUN) == 1, RUN
sys.path.insert(0, os.path.dirname(RUN[0]))
import kaggle_run as kr  # noqa: E402  stage-one script, reused for directory setup and data download

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # reduce GPU memory fragmentation
T0 = time.time()
BUDGET_H = float(os.environ.get("BUDGET_H", "10.3"))   # training stops at this many hours
INFER_END_H = 11.3                                      # no new inference after this many hours
HEARTBEAT_S = 300
MICRO = 1                                               # from the batch-1 trial: a T4 fits only 1 image per forward
WORK, REPO, DATA, BUNDLE, LOGS = kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS
CKPT = WORK / "ckpt"
GDINO = kr.CKPT["gdino"]
# jobs by priority: (model name, pseudo-label file). Two long main jobs first, then five short ones (1,000 images) for image selection.
# what one version cannot finish is picked up by the next (finished jobs are skipped, partial ones resume from checkpoint)
JOBS = [("lora_F0", "pseudo_F0.json"), ("lora_S", "pseudo_S.json"),
        ("lora_top20", "pseudo_F1_top20.json"), ("lora_bot20", "pseudo_F1_bot20.json"),
        ("lora_rand20", "pseudo_F1_rand20.json"), ("lora_rand20_s1", "pseudo_F1_rand20_s1.json"),
        ("lora_rand20_s2", "pseudo_F1_rand20_s2.json")]
# env var JOBS_ORDER (comma-separated model names) runs only some jobs in a given order, to split the queue across two runs
if os.environ.get("JOBS_ORDER"):
    _all = dict(JOBS)
    JOBS = [(n, _all[n]) for n in os.environ["JOBS_ORDER"].split(",")]
EVALS = [("coda", BUNDLE / "lists" / "coda_val_images.json", kr.CODA, "configs/classes_coda.json"),
         ("bdd", BUNDLE / "lists" / "bdd_val2k.json", kr.BDD / "val", "configs/classes_bdd.json")]
CODA_GT_URL = "https://raw.githubusercontent.com/coda-dataset/coda-dataset.github.io/main/evaluator/data/"
EVAL_OK = False   # evaluate only if the annotation files are ready; otherwise skip evaluation here, training is unaffected
ACTIVE = {}   # gpu -> (what it is doing, log file, start time), for the progress line
log = kr.log


def hours():
    return (time.time() - T0) / 3600


def setup():
    kr.setup_repo()
    import peft, torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("env", info)
    (WORK / "env_stage2b.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0" and peft.__version__ == "0.21.3"
    assert torch.cuda.device_count() == 2, "need GPU T4 x2"
    from huggingface_hub import snapshot_download
    for k in range(8):   # downloads are sometimes rate-limited (HTTP 429): wait and retry
        try:
            kr.get_data()
            snapshot_download(GDINO)
            break
        except Exception as e:
            log(f"download failed (try {k + 1}): {str(e)[:200]}")
            if k == 7:
                raise
            time.sleep(120)
    os.environ["HF_HUB_OFFLINE"] = "1"
    scratch = Path(f"/scratch/{os.environ.get('USER', 'user')}")   # common.py uses /scratch/<user>/ovd when it exists; point it to /tmp/ovd
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / "ovd").exists():
        (scratch / "ovd").symlink_to("/tmp/ovd")
    shutil.copy(BUNDLE / "lists" / "bdd_train5k.txt", DATA / "bdd100k" / "bdd_train5k.txt")
    shutil.copy(HERE / "train_lora.py", REPO / "scripts" / "train_lora.py")
    for d in (CKPT, LOGS, REPO / "logs", REPO / "preds"):
        d.mkdir(parents=True, exist_ok=True)
    # copy from inputs: pseudo-label files; predictions, training logs, models and checkpoints from the previous version
    n = 0
    for pat, dst in [("/kaggle/input/**/stage2_labels/pseudo_*.json", REPO / "preds"),
                     ("/kaggle/input/**/ovd-driving/preds/*_lora_*.json", REPO / "preds"),
                     ("/kaggle/input/**/ovd-driving/logs/train_*.csv", REPO / "logs")]:
        for f in glob.glob(pat, recursive=True):
            if not (dst / Path(f).name).exists():
                shutil.copy(f, dst / Path(f).name); n += 1
    for f in glob.glob("/kaggle/input/**/ckpt/*", recursive=True):
        if os.path.isdir(f) and Path(f).parent.name == "ckpt" and not (CKPT / Path(f).name).exists():
            shutil.copytree(f, CKPT / Path(f).name); n += 1
    log(f"copied {n} files or dirs from inputs")
    for name, labels in JOBS:
        assert (REPO / "preds" / labels).exists(), f"{labels} not found in inputs"
    step = CKPT / "lora_F0_state" / "step.json"
    setup_eval()
    log("F0 checkpoint", json.load(open(step)) if step.exists() else "none, F0 trains from scratch")


def build_coda_fine(ann, agn):
    """Same as how prep_data.py builds coda_val_fine.json: image ids follow the official file, boxes come from annotations.json."""
    fn2id = {im["file_name"]: im["id"] for im in agn["images"]}
    src = {im["id"]: im["file_name"] for im in ann["images"]}
    anns = []
    for i, x in enumerate(ann["annotations"], 1):
        w, h = x["bbox"][2], x["bbox"][3]
        anns.append({"id": i, "image_id": fn2id[src[x["image_id"]]], "category_id": x["category_id"],
                     "bbox": x["bbox"], "area": w * h, "iscrowd": int(bool(x.get("iscrowd", 0)))})
    return {"images": agn["images"], "annotations": anns, "categories": ann["categories"]}


def setup_eval():
    """Prepare the files eval.py reads. CODA annotations are downloaded and built at runtime, never stored in a dataset."""
    global EVAL_OK
    try:
        import urllib.request
        shutil.copy(HERE / "eval.py", REPO / "scripts" / "eval.py")
        shutil.copy(BUNDLE / "lists" / "bdd_val2k.json", DATA / "bdd100k" / "bdd_val2k.json")
        cdir = DATA / "coda"
        for f in ("instance_val_common", "instance_val_agnostic", "instance_val_agnostic_corner"):
            if not (cdir / f"{f}.json").exists():
                for k in range(5):
                    try:
                        urllib.request.urlretrieve(CODA_GT_URL + f + ".json", cdir / f"{f}.json"); break
                    except Exception as e:
                        log(f"download {f} failed (try {k + 1}): {str(e)[:150]}")
                        if k == 4:
                            raise
                        time.sleep(30)
        src = glob.glob(str(cdir / "**" / "annotations.json"), recursive=True)
        assert len(src) == 1, src
        agn = json.load(open(cdir / "instance_val_agnostic.json"))
        fine = build_coda_fine(json.load(open(src[0])), agn)
        assert len(fine["annotations"]) == len(agn["annotations"]), "CODA box count does not match the official file"
        json.dump(fine, open(cdir / "coda_val_fine.json", "w"))
        (REPO / "results").mkdir(exist_ok=True)
        json.dump({"coda_has_fine_classes": True}, open(REPO / "results" / "data_info.json", "w"))
        EVAL_OK = True
        log(f"eval files ready, CODA {len(fine['annotations'])} boxes")
    except Exception as e:
        log(f"eval files not ready, no evaluation on Kaggle in this version (evaluate locally after download): {str(e)[:300]}")


def evaluate(gpu, tag, name):
    """Evaluate one prediction file and print the main metrics."""
    if not EVAL_OK:
        return
    out = REPO / "results" / f"{tag}_{name}_p0.json"
    if not out.exists():
        r = subprocess.run(f"{sys.executable} -u scripts/eval.py --dataset {tag} --preds preds/{tag}_{name}_p0.json "
                           f"--out {out}", shell=True, cwd=REPO, env=kr.gpu_env(gpu), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            log(f"eval {tag} {name} failed rc={r.returncode}: " + " | ".join(r.stdout.splitlines()[-3:])[-400:])
            return
    res = json.load(open(out))
    if tag == "bdd":
        show = {"AP": res["all"]["AP"], "AP50": res["all"]["AP50"], "night_AP": res["night"]["AP"],
                "small_AP": res["small"]["AP"]}
    else:
        show = {k: res[k] for k in ("AR-agnostic-corner", "AR-agnostic", "AP-common", "novel-recall@0.5")}
    log(f"result {tag} {name}", {k: round(v, 3) for k, v in show.items()})


def train_cmd(name, labels, extra=""):
    return (f"{sys.executable} -u scripts/train_lora.py --labels preds/{labels} --name {name} --batch-size 4 "
            f"--micro-batch {MICRO} --img-dir {kr.BDD / 'train'} --ckpt-root {CKPT} {extra}")


def infer_cmd(ckpt, images, img_dir, classes, out):
    return (f"{sys.executable} -u scripts/infer.py --model gdino --ckpt {ckpt} --images {images} --img-dir {img_dir} "
            f"--classes {classes} --prompts p0 --score-thr 0 --max-dets 300 --out {out}")


def preds_done(name):
    return all((REPO / "preds" / f"{tag}_{name}_p0.json").exists() for tag, *_ in EVALS)


def status():
    st = {}
    for name, _ in JOBS:
        step = CKPT / f"{name}_state" / "step.json"
        st[name] = {"trained": (CKPT / f"{name}_adapter").exists(),
                    "resume_step": json.load(open(step))["step"] if step.exists() else 0,
                    **{f"{tag}_preds": (REPO / "preds" / f"{tag}_{name}_p0.json").exists() for tag, *_ in EVALS}}
    (WORK / "status_stage2b.json").write_text(json.dumps(st, indent=2))
    log("status", st)
    return st


def tail(path):
    """Last lines of a log file (progress bars refresh with carriage return, so it counts as a newline)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 3000))
            lines = [l.strip() for l in re.split(r"[\r\n]+", f.read().decode("utf-8", "ignore")) if l.strip()]
        return lines
    except OSError:
        return []


def heartbeat(stop):
    while not stop.wait(HEARTBEAT_S):
        for gpu, (what, logf, t) in sorted(dict(ACTIVE).items()):
            lines = tail(logf)
            msg = lines[-1][-150:] if lines else "no output yet"
            m = [re.search(r"\[train\] (\d+)/(\d+) loss ([\d.]+) ([\d.]+) s/step", l) for l in lines]
            m = [x for x in m if x]
            if m:
                done, n, loss, sec = int(m[-1][1]), int(m[-1][2]), m[-1][3], float(m[-1][4])
                msg = f"step {done}/{n} loss {loss} {sec:.2f} s/step about {(n - done) * sec / 60:.0f} min left"
            log(f"progress GPU{gpu} {what} {(time.time() - t) / 60:.0f} min elapsed: {msg}")


def run(gpu, what, cmd, logf):
    ACTIVE[gpu] = (what, logf, time.time())
    log(f"GPU{gpu} start {what}")
    rc = subprocess.run(cmd, shell=True, cwd=REPO, env=kr.gpu_env(gpu), stdout=open(logf, "a"),
                        stderr=subprocess.STDOUT).returncode
    mins = (time.time() - ACTIVE.pop(gpu)[2]) / 60
    log(f"GPU{gpu} end {what} rc={rc} took {mins:.0f} min")
    if rc not in (0, 3):
        print("\n".join(l[-300:] for l in tail(logf)[-12:]), flush=True)   # last lines of the error
    return rc


def worker(gpu, q, lock):
    while True:
        with lock:
            if not q:
                return
            name, labels = q.pop(0)
        if preds_done(name):
            log(f"GPU{gpu} {name} finished in the previous version, skipping")
            for tag, *_ in EVALS:
                evaluate(gpu, tag, name)
            continue
        if not (CKPT / name / "config.json").exists():
            left = BUDGET_H - hours()
            if left < 0.3:
                log(f"GPU{gpu} not enough time, {name} left for the next version"); continue
            rc = run(gpu, f"training {name} (at most {left:.1f} h this run)",
                     train_cmd(name, labels, f"--resume --time-budget-h {left:.2f}"), LOGS / f"train_{name}.log")
            if rc == 3:
                log(f"GPU{gpu} {name} time budget reached, checkpoint saved, resumes in the next version")
            if rc != 0:
                with lock:
                    status()
                continue
        for tag, images, img_dir, classes in EVALS:
            out = REPO / "preds" / f"{tag}_{name}_p0.json"
            if out.exists():
                evaluate(gpu, tag, name)   # predictions from the previous version, evaluated here
                continue
            if hours() > INFER_END_H:
                log(f"GPU{gpu} not enough time, {out.name} left for the next version"); break
            run(gpu, f"inference {out.name}", infer_cmd(CKPT / name, images, img_dir, classes, out),
                LOGS / f"infer_{tag}_{name}.log")
            if out.exists():
                evaluate(gpu, tag, name)
        if preds_done(name):   # inference done, drop the merged full model (LoRA weights are in *_adapter)
            shutil.rmtree(CKPT / name, ignore_errors=True)
            shutil.rmtree(CKPT / f"{name}_state", ignore_errors=True)
        with lock:
            status()


def main():
    setup()
    lock, stop = threading.Lock(), threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    q = list(JOBS)
    ts = [threading.Thread(target=worker, args=(g, q, lock)) for g in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    status()
    for f in ("train_lora.py", "eval.py", "kaggle_train2.py"):   # keep a copy of the code in the output for reference
        shutil.copy(HERE / f, WORK / f)
    log("done")


if __name__ == "__main__":
    main()
