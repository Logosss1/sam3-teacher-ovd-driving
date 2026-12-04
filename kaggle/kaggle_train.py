"""Stage two on Kaggle 2xT4: pseudo-label filtering -> 20-step trial -> three LoRA trainings (F0, F1, F2) -> inference.

train_lora.py and pseudo.py are the same files used locally; inference uses the unmodified infer.py.
Evaluation is not done here; predictions are downloaded and evaluated locally.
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
WORK, REPO, DATA, BUNDLE, LOGS = kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS
CKPT = WORK / "ckpt"
GDINO = kr.CKPT["gdino"]
JOBS = [x for x in os.environ.get("JOBS", "F1,F2,F0").split(",") if x]   # training order
EXPECT = {"F0": 458605, "F1": 100473, "F2": 167605}    # box counts from running D3 locally, used as a check
log = kr.log


def hours():
    return (time.time() - T0) / 3600


def setup():
    kr.setup_repo()
    import peft, torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("env", info)
    (WORK / "env_stage2.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0" and peft.__version__ == "0.21.3"
    assert torch.cuda.device_count() == 2, "need GPU T4 x2"
    from huggingface_hub import snapshot_download
    for k in range(8):   # downloads are sometimes rate-limited (HTTP 429): wait and retry, partial downloads resume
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
    # common.py uses /scratch/<user>/ovd when it exists; point it to /tmp/ovd
    scratch = Path(f"/scratch/{os.environ.get('USER', 'user')}")
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / "ovd").exists():
        (scratch / "ovd").symlink_to("/tmp/ovd")
    shutil.copy(BUNDLE / "lists" / "bdd_train5k.txt", DATA / "bdd100k" / "bdd_train5k.txt")
    for f in ("train_lora.py", "pseudo.py"):
        shutil.copy(HERE / f, REPO / "scripts" / f)
    for d in (CKPT, LOGS, REPO / "logs", REPO / "preds"):
        d.mkdir(parents=True, exist_ok=True)
    # copy from inputs: the two raw pseudo-label files; results, models and checkpoints finished in the previous version
    n = 0
    for pat, dst in [("/kaggle/input/**/ovd-driving/preds/pseudo_*_raw.json", REPO / "preds"),
                     ("/kaggle/input/**/ovd-driving/preds/*_lora_*.json", REPO / "preds"),
                     ("/kaggle/input/**/ovd-driving/logs/train_*.csv", REPO / "logs"),
                     ("/kaggle/input/**/stage2_smoke.json", WORK)]:
        for f in glob.glob(pat, recursive=True):
            if not (dst / Path(f).name).exists():
                shutil.copy(f, dst / Path(f).name); n += 1
    for f in glob.glob("/kaggle/input/**/ckpt/*", recursive=True):
        if os.path.isdir(f) and Path(f).parent.name == "ckpt" and not (CKPT / Path(f).name).exists():
            shutil.copytree(f, CKPT / Path(f).name); n += 1
    log(f"copied {n} files or dirs from inputs")
    # the stage-one round-3 output only has chunk files, no merged file: concatenate by chunk index (same merge as kaggle_run.py)
    for name, n_chunks in (("pseudo_sam3_raw", 20), ("pseudo_gdino_raw", 5)):
        dst = REPO / "preds" / f"{name}.json"
        if not dst.exists():
            chunks = sorted(glob.glob(f"/kaggle/input/**/ovd-driving/preds/chunks/{name}/[0-9][0-9][0-9].json",
                                      recursive=True))
            assert len(chunks) == n_chunks, f"{name} not found in inputs; add the stage-one notebook output as input"
            res = []
            for f in chunks:
                res += json.load(open(f))
            json.dump(res, open(dst, "w"))
            log(f"{name} merged from {n_chunks} chunks, {len(res)} boxes")


def make_pseudo_labels():
    if not all((REPO / "preds" / f"pseudo_{r}.json").exists() for r in EXPECT):
        kr.sh(f"{sys.executable} -u scripts/pseudo.py", cwd=REPO)
    st = json.load(open(REPO / "results" / "pseudo_stats.json"))
    got = {r: st[r]["n_boxes"] for r in EXPECT}
    log("pseudo-label box counts", got)
    assert got == EXPECT, f"pseudo-label box counts differ from the local run: {got} != {EXPECT}"


def train_cmd(name, labels, bs, extra=""):
    return (f"{sys.executable} -u scripts/train_lora.py --labels preds/{labels} --name {name} --batch-size 4 "
            f"--micro-batch {bs} "
            f"--img-dir {kr.BDD / 'train'} --ckpt-root {CKPT} {extra}")


def smoke():
    """E2: 20 steps on F1 labels. Each step has 4 images; if they do not fit, forward in micro-batches of 2 or 1 and accumulate gradients."""
    out = WORK / "stage2_smoke.json"
    if out.exists():
        return json.load(open(out))
    res = None
    for bs in (4, 2, 1):
        logf = LOGS / f"train_smoke_bs{bs}.log"
        rc = subprocess.run(train_cmd("smoke", "pseudo_F1.json", bs, "--max-steps 20"), shell=True, cwd=REPO,
                            env=kr.gpu_env(0), stdout=open(logf, "w"), stderr=subprocess.STDOUT).returncode
        txt = logf.read_text()
        if rc == 0 and "RELOAD_OK" in txt:
            m = re.findall(r"\[train\] 20/20 loss ([\d.]+) ([\d.]+) s/step mem ([\d.]+) GB", txt)[-1]
            n_par = int(re.search(r"trainable params (\d+)", txt).group(1))
            steps = -(-5000 // 4) * 3
            res = {"batch_size": 4, "micro_batch": bs, "loss_20": float(m[0]), "sec_per_step": float(m[1]), "max_mem_gb": float(m[2]),
                   "trainable_params": n_par, "steps_per_training": steps,
                   "est_hours_per_training": float(m[1]) * steps / 3600}
            assert 2_700_000 <= n_par <= 2_900_000
            break
        log(f"trial with {bs} images per forward failed rc={rc}", "out of memory" if "out of memory" in txt.lower() else "see log")
        print("\n".join(l[:300] for l in txt.splitlines()[-12:]), flush=True)   # last lines of the error
        assert "out of memory" in txt.lower(), f"trial failed and not from memory, see {logf}"
    assert res, "even 1 image per forward does not fit, stopping"
    shutil.rmtree(CKPT / "smoke", ignore_errors=True)
    shutil.rmtree(CKPT / "smoke_adapter", ignore_errors=True)
    out.write_text(json.dumps(res, indent=2))
    log("20-step trial", res)
    return res


def infer_cmd(ckpt, images, img_dir, classes, out):
    return (f"{sys.executable} -u scripts/infer.py --model gdino --ckpt {ckpt} --images {images} --img-dir {img_dir} "
            f"--classes {classes} --prompts p0 --score-thr 0 --max-dets 300 --out {out}")


def status():
    st = {}
    for r in JOBS:
        name = f"lora_{r}"
        step = CKPT / f"{name}_state" / "step.json"
        st[name] = {"trained": (CKPT / name / "config.json").exists(),
                    "resume_step": json.load(open(step))["step"] if step.exists() else 0,
                    "coda_preds": (REPO / "preds" / f"coda_{name}_p0.json").exists(),
                    "bdd_preds": (REPO / "preds" / f"bdd_{name}_p0.json").exists()}
    (WORK / "status_stage2.json").write_text(json.dumps(st, indent=2))
    log("status", st)
    return st


def worker(gpu, q, lock, bs):
    while True:
        with lock:
            if not q:
                return
            r = q.pop(0)
        name = f"lora_{r}"
        env = kr.gpu_env(gpu)
        if not (CKPT / name / "config.json").exists():
            left = BUDGET_H - hours()
            if left < 0.3:
                log(f"GPU{gpu} not enough time, {name} left for the next version"); continue
            log(f"GPU{gpu} start training {name} (at most {left:.1f} h this run)")
            rc = subprocess.run(train_cmd(name, f"pseudo_{r}.json", bs, f"--resume --time-budget-h {left:.2f}"),
                                shell=True, cwd=REPO, env=env, stdout=open(LOGS / f"train_{name}.log", "a"),
                                stderr=subprocess.STDOUT).returncode
            log(f"GPU{gpu} training {name} rc={rc} (3 = time budget reached, checkpoint saved)")
            if rc != 0:
                with lock:
                    status()
                continue
        for tag, images, img_dir, classes in [
                ("coda", BUNDLE / "lists" / "coda_val_images.json", kr.CODA, "configs/classes_coda.json"),
                ("bdd", BUNDLE / "lists" / "bdd_val2k.json", kr.BDD / "val", "configs/classes_bdd.json")]:
            out = REPO / "preds" / f"{tag}_{name}_p0.json"
            if out.exists():
                continue
            if hours() > 11.3:
                log(f"GPU{gpu} not enough time, {out.name} left for the next version"); break
            rc = subprocess.run(infer_cmd(CKPT / name, images, img_dir, classes, out), shell=True, cwd=REPO, env=env,
                                stdout=open(LOGS / f"infer_{tag}_{name}.log", "a"), stderr=subprocess.STDOUT).returncode
            log(f"GPU{gpu} inference {out.name} rc={rc}")
        with lock:
            status()


def main():
    setup()
    make_pseudo_labels()
    sm = smoke()
    if os.environ.get("SMOKE_ONLY") == "1":
        return
    q, lock = list(JOBS), threading.Lock()
    ts = [threading.Thread(target=worker, args=(g, q, lock, sm["micro_batch"])) for g in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    status()
    for f in ("train_lora.py", "pseudo.py", "kaggle_train.py"):   # keep a copy of the code in the output for reference
        shutil.copy(HERE / f, WORK / f)
    log("done")


if __name__ == "__main__":
    main()
