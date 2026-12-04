"""kaggle_train2.py 的本地自检：用假的训练和出框命令，把调度、续跑、跳过、到时间退出、进度行都走一遍。
python3 selftest_train2.py"""
import json, os, shutil, sys, tempfile, time, types
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
kr = types.ModuleType("kaggle_run")
kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS = tmp / "work", tmp / "work/repo", tmp / "data", tmp / "bundle", tmp / "work/logs"
kr.BDD, kr.CODA, kr.CKPT = tmp / "data/bdd", tmp / "data/coda", {"gdino": "x"}
T0 = time.time()
kr.log = lambda *a: print(f"[{time.time() - T0:5.1f}s]", *a, flush=True)
kr.gpu_env = lambda g: dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
sys.modules["kaggle_run"] = kr
src = open("kaggle_train2.py").read()
src = src.replace('RUN = glob.glob("/kaggle/input/**/kaggle_run.py", recursive=True)', 'RUN = ["/tmp/kaggle_run.py"]')
m = types.ModuleType("kt2"); m.__file__ = os.path.abspath("kaggle_train2.py")
exec(compile(src, "kaggle_train2.py", "exec"), m.__dict__)
for d in (m.CKPT, m.LOGS, m.REPO / "preds"):
    d.mkdir(parents=True, exist_ok=True)
m.HEARTBEAT_S = 1
# 假训练：打几行进度；名字里带 S 的模拟到时间（退出码 3，留下断点），bot20 模拟报错
fake = tmp / "fake_train.sh"
fake.write_text('''name=$1; ck=$2
for i in 50 100 150; do echo "[train] $i/150 loss 1.2345 0.01 s/步 显存 9.50 GB"; sleep 0.7; done
if [ "$name" = lora_S ]; then mkdir -p $ck/${name}_state; echo '{"step": 100}' > $ck/${name}_state/step.json; echo TIME_BUDGET; exit 3; fi
if [ "$name" = lora_bot20 ]; then echo "Traceback: 假的报错"; exit 1; fi
mkdir -p $ck/$name $ck/${name}_adapter; echo '{}' > $ck/$name/config.json; echo RELOAD_OK
''')
m.train_cmd = lambda name, labels, extra="": f"sh {fake} {name} {m.CKPT}"
m.infer_cmd = lambda ckpt, images, img_dir, classes, out: f"sleep 0.5; printf 'infer 10%%\\rinfer 100%%\\r'; echo '[]' > {out}"
# lora_top20 假装上一版已经做完
for tag in ("coda", "bdd"):
    (m.REPO / "preds" / f"{tag}_lora_top20_p0.json").write_text("[]")
m.setup = lambda: None
m.shutil.copy = lambda *a, **k: None
m.main()
st = json.load(open(m.WORK / "status_stage2b.json"))
ok = lambda n: st[n]["coda_preds"] and st[n]["bdd_preds"]
assert ok("lora_F0") and ok("lora_rand20") and ok("lora_rand20_s1") and ok("lora_rand20_s2") and ok("lora_top20")
assert not ok("lora_S") and st["lora_S"]["resume_step"] == 100 and not st["lora_S"]["trained"]
assert not ok("lora_bot20") and not st["lora_bot20"]["trained"]
assert st["lora_F0"]["trained"] and not (m.CKPT / "lora_F0").exists() and (m.CKPT / "lora_F0_adapter").exists()
assert not m.ACTIVE
print("SELFTEST_OK")
shutil.rmtree(tmp)
