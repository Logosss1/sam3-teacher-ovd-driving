"""kaggle_train2.py 里 evaluate() 的本地自检：用 Mac 上已有的 Grounding DINO 零样本预测真跑一遍 eval.py，
打印出来的数应该和之前在 Mac 上评出来的一样。 python3 selftest_eval2.py"""
import os, sys, tempfile, time, types
from pathlib import Path

L = Path("../ovd-local").resolve()
tmp = Path(tempfile.mkdtemp())
(tmp / "results").mkdir()
for d in ("scripts", "preds", "configs"):
    (tmp / d).symlink_to(L / d)
wrap = tmp / "py.sh"   # Kaggle 上是 python -u scripts/eval.py ...；Mac 上路径不同，要经过 local.py
wrap.write_text(f'shift; shift; cd {L} && exec .venv/bin/python scripts/local.py eval.py "$@"\n')
kr = types.ModuleType("kaggle_run")
kr.WORK, kr.REPO, kr.DATA, kr.BUNDLE, kr.LOGS = tmp, tmp, tmp, tmp, tmp
kr.BDD, kr.CODA, kr.CKPT = tmp, tmp, {"gdino": "x"}
kr.log = lambda *a: print(*a, flush=True)
kr.gpu_env = lambda g: dict(os.environ)
sys.modules["kaggle_run"] = kr
src = open("kaggle_train2.py").read().replace(
    'RUN = glob.glob("/kaggle/input/**/kaggle_run.py", recursive=True)', 'RUN = ["/tmp/kaggle_run.py"]')
m = types.ModuleType("kt2"); m.__file__ = os.path.abspath("kaggle_train2.py")
exec(compile(src, "kaggle_train2.py", "exec"), m.__dict__)
m.EVAL_OK = True
sys.executable = f"sh {wrap}"
# preds 路径在命令里是相对的 preds/...，local.py 在 ovd-local 里跑，同名文件在那里
m.evaluate(0, "coda", "gdino")
m.evaluate(0, "bdd", "gdino")
m.evaluate(0, "bdd", "gdino")      # 第二次应直接读已有结果
m.evaluate(0, "bdd", "notexist")   # 出错时只打一行，不抛异常
