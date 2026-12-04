"""Kaggle 2xT4 上跑阶段二：D3 过滤 → E2 20 步试跑 → E3 三次 LoRA 训练 → E4 出框。

训练脚本 train_lora.py 和过滤脚本 pseudo.py 与 Mac 上的是同一份；出框用集群原版 infer.py。
评测（B3/B4 的算法）不在这里做，结果文件下载到 Mac 上算。
一次运行最长 12 小时：到时间预算就存断点退出，下一个版本把上一版的输出加为输入后自动续跑。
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
import kaggle_run as kr  # noqa: E402  阶段一的脚本，复用它的建目录和下载数据

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # 减少显存碎片
T0 = time.time()
BUDGET_H = float(os.environ.get("BUDGET_H", "10.3"))   # 训练最晚跑到这个小时数
WORK, REPO, DATA, BUNDLE, LOGS = kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS
CKPT = WORK / "ckpt"
GDINO = kr.CKPT["gdino"]
JOBS = [x for x in os.environ.get("JOBS", "F1,F2,F0").split(",") if x]   # 训练顺序
EXPECT = {"F0": 458605, "F1": 100473, "F2": 167605}    # Mac 上 D3 得到的框数，用来核对
log = kr.log


def hours():
    return (time.time() - T0) / 3600


def setup():
    kr.setup_repo()
    import peft, torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("环境", info)
    (WORK / "env_stage2.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0" and peft.__version__ == "0.21.3"
    assert torch.cuda.device_count() == 2, "需要 GPU T4 x2"
    from huggingface_hub import snapshot_download
    for k in range(8):   # 下载偶尔被限流（HTTP 429），等一会儿重试，已下载的部分会接着下
        try:
            kr.get_data()
            snapshot_download(GDINO)
            break
        except Exception as e:
            log(f"下载失败（第 {k + 1} 次）：{str(e)[:200]}")
            if k == 7:
                raise
            time.sleep(120)
    os.environ["HF_HUB_OFFLINE"] = "1"
    # common.py 里的集群路径 /scratch/<用户>/ovd 指到这里的 /tmp/ovd
    scratch = Path(f"/scratch/{os.environ.get('USER', 'user')}")
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / "ovd").exists():
        (scratch / "ovd").symlink_to("/tmp/ovd")
    shutil.copy(BUNDLE / "lists" / "bdd_train5k.txt", DATA / "bdd100k" / "bdd_train5k.txt")
    for f in ("train_lora.py", "pseudo.py"):
        shutil.copy(HERE / f, REPO / "scripts" / f)
    for d in (CKPT, LOGS, REPO / "logs", REPO / "preds"):
        d.mkdir(parents=True, exist_ok=True)
    # 从输入里拷：两个原始伪标签文件；上一版已经做完的结果、模型和断点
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
    log(f"从输入拷来 {n} 个文件或目录")
    # 阶段一第三轮的输出里只有分块文件，没有合并好的文件：这时按块号顺序拼起来（和 kaggle_run.py 的合并一样）
    for name, n_chunks in (("pseudo_sam3_raw", 20), ("pseudo_gdino_raw", 5)):
        dst = REPO / "preds" / f"{name}.json"
        if not dst.exists():
            chunks = sorted(glob.glob(f"/kaggle/input/**/ovd-driving/preds/chunks/{name}/[0-9][0-9][0-9].json",
                                      recursive=True))
            assert len(chunks) == n_chunks, f"输入里没找到 {name}，要把阶段一笔记本的输出加为输入"
            res = []
            for f in chunks:
                res += json.load(open(f))
            json.dump(res, open(dst, "w"))
            log(f"{name} 由 {n_chunks} 个块合并，{len(res)} 个框")


def d3():
    if not all((REPO / "preds" / f"pseudo_{r}.json").exists() for r in EXPECT):
        kr.sh(f"{sys.executable} -u scripts/pseudo.py", cwd=REPO)
    st = json.load(open(REPO / "results" / "pseudo_stats.json"))
    got = {r: st[r]["n_boxes"] for r in EXPECT}
    log("D3 框数", got)
    assert got == EXPECT, f"D3 框数和 Mac 上不一样：{got} != {EXPECT}"


def train_cmd(name, labels, bs, extra=""):
    return (f"{sys.executable} -u scripts/train_lora.py --labels preds/{labels} --name {name} --batch-size 4 "
            f"--micro-batch {bs} "
            f"--img-dir {kr.BDD / 'train'} --ckpt-root {CKPT} {extra}")


def smoke():
    """E2：F1 标签跑 20 步。每步都是 4 张图；一次放不下就分成 2 张或 1 张的小批前向、梯度累加。"""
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
            m = re.findall(r"\[train\] 20/20 loss ([\d.]+) ([\d.]+) s/步 显存 ([\d.]+) GB", txt)[-1]
            n_par = int(re.search(r"可训练参数 (\d+)", txt).group(1))
            steps = -(-5000 // 4) * 3
            res = {"batch_size": 4, "micro_batch": bs, "loss_20": float(m[0]), "sec_per_step": float(m[1]), "max_mem_gb": float(m[2]),
                   "trainable_params": n_par, "steps_per_training": steps,
                   "est_hours_per_training": float(m[1]) * steps / 3600}
            assert 2_700_000 <= n_par <= 2_900_000
            break
        log(f"试跑 一次 {bs} 张 失败 rc={rc}", "显存不够" if "out of memory" in txt.lower() else "看日志")
        print("\n".join(l[:300] for l in txt.splitlines()[-12:]), flush=True)   # 报错的最后几行
        assert "out of memory" in txt.lower(), f"试跑出错且不是显存问题，看 {logf}"
    assert res, "一次 1 张图也放不下，停下"
    shutil.rmtree(CKPT / "smoke", ignore_errors=True)
    shutil.rmtree(CKPT / "smoke_adapter", ignore_errors=True)
    out.write_text(json.dumps(res, indent=2))
    log("E2 试跑", res)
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
    log("状态", st)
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
                log(f"GPU{gpu} 时间不够，{name} 留到下一版"); continue
            log(f"GPU{gpu} 开始训练 {name}（本次最多 {left:.1f} 小时）")
            rc = subprocess.run(train_cmd(name, f"pseudo_{r}.json", bs, f"--resume --time-budget-h {left:.2f}"),
                                shell=True, cwd=REPO, env=env, stdout=open(LOGS / f"train_{name}.log", "a"),
                                stderr=subprocess.STDOUT).returncode
            log(f"GPU{gpu} 训练 {name} rc={rc}（3 表示到时间存了断点）")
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
                log(f"GPU{gpu} 时间不够，{out.name} 留到下一版"); break
            rc = subprocess.run(infer_cmd(CKPT / name, images, img_dir, classes, out), shell=True, cwd=REPO, env=env,
                                stdout=open(LOGS / f"infer_{tag}_{name}.log", "a"), stderr=subprocess.STDOUT).returncode
            log(f"GPU{gpu} 出框 {out.name} rc={rc}")
        with lock:
            status()


def main():
    setup()
    d3()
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
    for f in ("train_lora.py", "pseudo.py", "kaggle_train.py"):   # 留一份代码在输出里，方便回顾
        shutil.copy(HERE / f, WORK / f)
    log("结束")


if __name__ == "__main__":
    main()
