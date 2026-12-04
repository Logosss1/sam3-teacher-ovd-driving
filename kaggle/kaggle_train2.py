"""Kaggle 2xT4 上跑阶段二第二批：F0 续训、学生自训练对照 S、额外工作 4 的五次短训练，各自训完后出框。

和第一批 kaggle_train.py 的区别：伪标签文件和 F0 断点从输入的数据集里拷（不再重做 D3 和试跑）；
两张卡共用一个按优先级排好的任务队列，哪张卡空了就领下一个；每 5 分钟在页面日志里打一行每张卡的进度；
每个模型出完框马上用 eval.py（和 Mac 上同一份）评测，把主要指标打到页面日志里，不用等整版结束。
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
INFER_END_H = 11.3                                      # 过了这个小时数不再开始新的出框
HEARTBEAT_S = 300
MICRO = 1                                               # 第一批试跑的结论：T4 上一次前向只放得下 1 张图
WORK, REPO, DATA, BUNDLE, LOGS = kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS
CKPT = WORK / "ckpt"
GDINO = kr.CKPT["gdino"]
# 任务按优先级排：(模型名, 伪标签文件)。主线两个长任务先开，之后是额外工作 4 的五个短任务（1,000 张图）。
# 一版跑不完的，下一版接着领（已做完的会跳过，训到一半的从断点续）
JOBS = [("lora_F0", "pseudo_F0.json"), ("lora_S", "pseudo_S.json"),
        ("lora_top20", "pseudo_F1_top20.json"), ("lora_bot20", "pseudo_F1_bot20.json"),
        ("lora_rand20", "pseudo_F1_rand20.json"), ("lora_rand20_s1", "pseudo_F1_rand20_s1.json"),
        ("lora_rand20_s2", "pseudo_F1_rand20_s2.json")]
# 可用环境变量 JOBS_ORDER（逗号分隔的模型名）只跑其中几个并指定顺序，用于把队列拆到两次运行里
if os.environ.get("JOBS_ORDER"):
    _all = dict(JOBS)
    JOBS = [(n, _all[n]) for n in os.environ["JOBS_ORDER"].split(",")]
EVALS = [("coda", BUNDLE / "lists" / "coda_val_images.json", kr.CODA, "configs/classes_coda.json"),
         ("bdd", BUNDLE / "lists" / "bdd_val2k.json", kr.BDD / "val", "configs/classes_bdd.json")]
CODA_GT_URL = "https://raw.githubusercontent.com/coda-dataset/coda-dataset.github.io/main/evaluator/data/"
EVAL_OK = False   # 评测要用的标注文件备齐了才评测，备不齐只是不在这里评测，训练照常
ACTIVE = {}   # 卡号 -> (在做什么, 日志文件, 开始时间)，给进度行用
log = kr.log


def hours():
    return (time.time() - T0) / 3600


def setup():
    kr.setup_repo()
    import peft, torch, transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    log("环境", info)
    (WORK / "env_stage2b.json").write_text(json.dumps(info, indent=2))
    assert transformers.__version__ == "5.23.0" and peft.__version__ == "0.21.3"
    assert torch.cuda.device_count() == 2, "需要 GPU T4 x2"
    from huggingface_hub import snapshot_download
    for k in range(8):   # 下载偶尔被限流（HTTP 429），等一会儿重试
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
    scratch = Path(f"/scratch/{os.environ.get('USER', 'user')}")   # common.py 里的集群路径指到 /tmp/ovd
    scratch.mkdir(parents=True, exist_ok=True)
    if not (scratch / "ovd").exists():
        (scratch / "ovd").symlink_to("/tmp/ovd")
    shutil.copy(BUNDLE / "lists" / "bdd_train5k.txt", DATA / "bdd100k" / "bdd_train5k.txt")
    shutil.copy(HERE / "train_lora.py", REPO / "scripts" / "train_lora.py")
    for d in (CKPT, LOGS, REPO / "logs", REPO / "preds"):
        d.mkdir(parents=True, exist_ok=True)
    # 从输入里拷：伪标签文件；上一版已经出好的框、训练记录、模型和断点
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
    log(f"从输入拷来 {n} 个文件或目录")
    for name, labels in JOBS:
        assert (REPO / "preds" / labels).exists(), f"输入里没有 {labels}"
    step = CKPT / "lora_F0_state" / "step.json"
    setup_eval()
    log("F0 断点", json.load(open(step)) if step.exists() else "没有，F0 会从头训")


def build_coda_fine(ann, agn):
    """和集群上 prep_data.py 生成 coda_val_fine.json 的做法一样：图片 id 以官方文件为准，框取自 annotations.json。"""
    fn2id = {im["file_name"]: im["id"] for im in agn["images"]}
    src = {im["id"]: im["file_name"] for im in ann["images"]}
    anns = []
    for i, x in enumerate(ann["annotations"], 1):
        w, h = x["bbox"][2], x["bbox"][3]
        anns.append({"id": i, "image_id": fn2id[src[x["image_id"]]], "category_id": x["category_id"],
                     "bbox": x["bbox"], "area": w * h, "iscrowd": int(bool(x.get("iscrowd", 0)))})
    return {"images": agn["images"], "annotations": anns, "categories": ann["categories"]}


def setup_eval():
    """备齐 eval.py 要读的文件。CODA 的标注都是运行时现下载、现生成的，不放进数据集。"""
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
                        log(f"下载 {f} 失败（第 {k + 1} 次）：{str(e)[:150]}")
                        if k == 4:
                            raise
                        time.sleep(30)
        src = glob.glob(str(cdir / "**" / "annotations.json"), recursive=True)
        assert len(src) == 1, src
        agn = json.load(open(cdir / "instance_val_agnostic.json"))
        fine = build_coda_fine(json.load(open(src[0])), agn)
        assert len(fine["annotations"]) == len(agn["annotations"]), "CODA 框数和官方文件对不上"
        json.dump(fine, open(cdir / "coda_val_fine.json", "w"))
        (REPO / "results").mkdir(exist_ok=True)
        json.dump({"coda_has_fine_classes": True}, open(REPO / "results" / "data_info.json", "w"))
        EVAL_OK = True
        log(f"评测文件备齐，CODA {len(fine['annotations'])} 个框")
    except Exception as e:
        log(f"评测文件没备齐，这一版不在 Kaggle 上评测（结果下载后在 Mac 上评）：{str(e)[:300]}")


def evaluate(gpu, tag, name):
    """评测一个预测文件，把主要指标打到页面日志。"""
    if not EVAL_OK:
        return
    out = REPO / "results" / f"{tag}_{name}_p0.json"
    if not out.exists():
        r = subprocess.run(f"{sys.executable} -u scripts/eval.py --dataset {tag} --preds preds/{tag}_{name}_p0.json "
                           f"--out {out}", shell=True, cwd=REPO, env=kr.gpu_env(gpu), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            log(f"评测 {tag} {name} 出错 rc={r.returncode}：" + " | ".join(r.stdout.splitlines()[-3:])[-400:])
            return
    res = json.load(open(out))
    if tag == "bdd":
        show = {"AP": res["all"]["AP"], "AP50": res["all"]["AP50"], "night_AP": res["night"]["AP"],
                "small_AP": res["small"]["AP"]}
    else:
        show = {k: res[k] for k in ("AR-agnostic-corner", "AR-agnostic", "AP-common", "novel-recall@0.5")}
    log(f"结果 {tag} {name}", {k: round(v, 3) for k, v in show.items()})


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
    log("状态", st)
    return st


def tail(path):
    """日志文件的最后一行（进度条用回车刷新，所以回车也算换行）。"""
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
            msg = lines[-1][-150:] if lines else "还没有输出"
            m = [re.search(r"\[train\] (\d+)/(\d+) loss ([\d.]+) ([\d.]+) s/步", l) for l in lines]
            m = [x for x in m if x]
            if m:
                done, n, loss, sec = int(m[-1][1]), int(m[-1][2]), m[-1][3], float(m[-1][4])
                msg = f"第 {done}/{n} 步 loss {loss} {sec:.2f} 秒/步 约还要 {(n - done) * sec / 60:.0f} 分钟"
            log(f"进度 GPU{gpu} {what} 已 {(time.time() - t) / 60:.0f} 分钟：{msg}")


def run(gpu, what, cmd, logf):
    ACTIVE[gpu] = (what, logf, time.time())
    log(f"GPU{gpu} 开始 {what}")
    rc = subprocess.run(cmd, shell=True, cwd=REPO, env=kr.gpu_env(gpu), stdout=open(logf, "a"),
                        stderr=subprocess.STDOUT).returncode
    mins = (time.time() - ACTIVE.pop(gpu)[2]) / 60
    log(f"GPU{gpu} 结束 {what} rc={rc} 用了 {mins:.0f} 分钟")
    if rc not in (0, 3):
        print("\n".join(l[-300:] for l in tail(logf)[-12:]), flush=True)   # 报错的最后几行
    return rc


def worker(gpu, q, lock):
    while True:
        with lock:
            if not q:
                return
            name, labels = q.pop(0)
        if preds_done(name):
            log(f"GPU{gpu} {name} 上一版已做完，跳过")
            for tag, *_ in EVALS:
                evaluate(gpu, tag, name)
            continue
        if not (CKPT / name / "config.json").exists():
            left = BUDGET_H - hours()
            if left < 0.3:
                log(f"GPU{gpu} 时间不够，{name} 留到下一版"); continue
            rc = run(gpu, f"训练 {name}（本次最多 {left:.1f} 小时）",
                     train_cmd(name, labels, f"--resume --time-budget-h {left:.2f}"), LOGS / f"train_{name}.log")
            if rc == 3:
                log(f"GPU{gpu} {name} 到时间，已存断点，下一版续训")
            if rc != 0:
                with lock:
                    status()
                continue
        for tag, images, img_dir, classes in EVALS:
            out = REPO / "preds" / f"{tag}_{name}_p0.json"
            if out.exists():
                evaluate(gpu, tag, name)   # 上一版出的框，这里补评
                continue
            if hours() > INFER_END_H:
                log(f"GPU{gpu} 时间不够，{out.name} 留到下一版"); break
            run(gpu, f"出框 {out.name}", infer_cmd(CKPT / name, images, img_dir, classes, out),
                LOGS / f"infer_{tag}_{name}.log")
            if out.exists():
                evaluate(gpu, tag, name)
        if preds_done(name):   # 框都出完了，合并后的大模型不用留（LoRA 权重在 *_adapter 里）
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
    for f in ("train_lora.py", "eval.py", "kaggle_train2.py"):   # 留一份代码在输出里，方便回顾
        shutil.copy(HERE / f, WORK / f)
    log("结束")


if __name__ == "__main__":
    main()
