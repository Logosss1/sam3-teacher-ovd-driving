"""CPU only: pack the previous stage-two version's output into a small archive, and evaluate the models that already have predictions.

Input: output of the previous stage-two notebook version (ovd-driving/preds/*_lora_*.json and ckpt/), plus the code dataset ovd-kaggle.
Output /kaggle/working/stage2_small.zip: predictions, eval results, training logs, LoRA weights and checkpoints (no merged full models).
CODA annotations are downloaded at runtime and not kept in the output.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("KROOT", "/kaggle"))
INP, WORK = ROOT / "input", ROOT / "working"
T0 = time.time()
CODA_GT_URL = "https://raw.githubusercontent.com/coda-dataset/coda-dataset.github.io/main/evaluator/data/"
CODA_ZIP_ID = "12JxBdidDFppFMg8mJXsOCpxfotSGRDyO"


def log(*a):
    print(f"[{(time.time() - T0) / 3600:5.2f}h]", *a, flush=True)


def one(pat):
    r = glob.glob(str(INP / "**" / pat), recursive=True)
    assert len(r) == 1, (pat, r)
    return Path(r[0])


def build_coda_fine(ann, agn):
    """Same as how prep_data.py builds coda_val_fine.json."""
    fn2id = {im["file_name"]: im["id"] for im in agn["images"]}
    src = {im["id"]: im["file_name"] for im in ann["images"]}
    anns = []
    for i, x in enumerate(ann["annotations"], 1):
        w, h = x["bbox"][2], x["bbox"][3]
        anns.append({"id": i, "image_id": fn2id[src[x["image_id"]]], "category_id": x["category_id"],
                     "bbox": x["bbox"], "area": w * h, "iscrowd": int(bool(x.get("iscrowd", 0)))})
    return {"images": agn["images"], "annotations": anns, "categories": ann["categories"]}


def setup():
    bundle = one("kaggle_run.py").parent
    prev = one("status_stage2.json").parent            # root of the previous version's output
    repo = WORK / "repo"
    if not repo.exists():
        shutil.copytree(bundle / "ovd-driving", repo)
    shutil.copy(Path(__file__).resolve().parent / "eval.py", repo / "scripts" / "eval.py")
    data = WORK / "data"                               # eval.py finds DATA and REPO through common.py
    (data / "bdd100k").mkdir(parents=True, exist_ok=True)
    (data / "coda").mkdir(parents=True, exist_ok=True)
    shutil.copy(bundle / "lists" / "bdd_val2k.json", data / "bdd100k" / "bdd_val2k.json")
    cdir = data / "coda"
    for f in ("instance_val_common", "instance_val_agnostic", "instance_val_agnostic_corner"):
        if not (cdir / f"{f}.json").exists():
            urllib.request.urlretrieve(CODA_GT_URL + f + ".json", cdir / f"{f}.json")
    if not (cdir / "annotations.json").exists():
        z = WORK / "coda.zip"
        subprocess.run(["gdown", CODA_ZIP_ID, "-O", str(z)], check=True)
        with zipfile.ZipFile(z) as zf:
            m = [n for n in zf.namelist() if n.endswith("annotations.json")]
            assert len(m) == 1, m
            (cdir / "annotations.json").write_bytes(zf.read(m[0]))
        z.unlink()
    agn = json.load(open(cdir / "instance_val_agnostic.json"))
    fine = build_coda_fine(json.load(open(cdir / "annotations.json")), agn)
    assert len(fine["annotations"]) == len(agn["annotations"]), "CODA box count does not match the official file"
    json.dump(fine, open(cdir / "coda_val_fine.json", "w"))
    (cdir / "annotations.json").unlink()   # do not keep annotations in the output
    (repo / "results").mkdir(exist_ok=True)
    json.dump({"coda_has_fine_classes": True}, open(repo / "results" / "data_info.json", "w"))
    (repo / "preds").mkdir(exist_ok=True)
    for f in glob.glob(str(prev / "ovd-driving" / "preds" / "*_lora_*.json")):
        shutil.copy(f, repo / "preds" / Path(f).name)
    log("eval files ready; predictions from previous version:", sorted(Path(f).name for f in glob.glob(str(repo / "preds" / "*_lora_*.json"))))
    return repo, data, prev


def evaluate(repo, data):
    env = dict(os.environ)
    # common.py uses /scratch/<user>/ovd/data when it exists; point it here (HOME is kept from the first runs)
    home = WORK / "home"
    home.mkdir(exist_ok=True)
    if not (home / "ovd-driving").exists():
        (home / "ovd-driving").symlink_to(repo)
    env["HOME"] = str(home)
    scratch = Path(os.environ.get("SCRATCH_ROOT", "/scratch")) / env.get("USER", "user")
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / "ovd").exists():
        (scratch / "ovd").symlink_to(data.parent)   # DATA = /scratch/<user>/ovd/data = WORK/data
    out = {}
    for f in sorted(glob.glob(str(repo / "preds" / "*_lora_*_p0.json"))):
        name = Path(f).stem
        tag = name.split("_")[0]
        res_f = repo / "results" / f"{name}.json"
        log(f"eval start {name}")
        r = subprocess.run([sys.executable, "-u", "scripts/eval.py", "--dataset", tag, "--preds", f"preds/{name}.json",
                            "--out", str(res_f)], cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
        if r.returncode != 0:
            log(f"eval {name} failed: " + " | ".join(r.stdout.splitlines()[-3:])[-400:]); continue
        res = json.load(open(res_f))
        if tag == "bdd":
            show = {"AP": res["all"]["AP"], "AP50": res["all"]["AP50"], "night_AP": res["night"]["AP"],
                    "small_AP": res["small"]["AP"]}
        else:
            show = {k: res[k] for k in ("AR-agnostic-corner", "AR-agnostic", "AP-common", "novel-recall@0.5")}
        out[name] = {k: round(v, 4) for k, v in show.items()}
        log(f"result {name}", out[name])
    json.dump(out, open(WORK / "summary_stage2.json", "w"), indent=2)
    return out


def pack(repo, prev):
    small = WORK / "stage2_small"
    for d in ("preds", "results", "logs", "ckpt"):
        (small / d).mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(repo / "preds" / "*_lora_*.json")) + glob.glob(str(repo / "results" / "*_lora_*.json")):
        shutil.copy(f, small / Path(f).parent.name / Path(f).name)
    for f in glob.glob(str(prev / "ovd-driving" / "logs" / "*")) + glob.glob(str(prev / "logs" / "*")):
        if os.path.isfile(f):
            shutil.copy(f, small / "logs" / Path(f).name)
    for d in glob.glob(str(prev / "ckpt" / "*")):
        if d.endswith("_adapter") or d.endswith("_state"):   # skip merged full models
            shutil.copytree(d, small / "ckpt" / Path(d).name, dirs_exist_ok=True)
    for f in ("status_stage2.json", "stage2_smoke.json", "env_stage2.json"):
        if (prev / f).exists():
            shutil.copy(prev / f, small / f)
    shutil.copy(WORK / "summary_stage2.json", small / "summary_stage2.json")
    z = WORK / "stage2_small.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(small.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(small))
    log(f"archive {z.name} {z.stat().st_size / 2 ** 20:.0f} MB")
    for d in ("repo", "data", "home", "stage2_small"):   # keep only the archive and summary in the output
        shutil.rmtree(WORK / d, ignore_errors=True)


if __name__ == "__main__":
    repo, data, prev = setup()
    evaluate(repo, data)
    pack(repo, prev)
    log("done")
