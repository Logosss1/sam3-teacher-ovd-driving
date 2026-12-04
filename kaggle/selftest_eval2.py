"""Local self-test of evaluate() in kaggle_train2.py: really run eval.py on existing zero-shot Grounding DINO predictions;
the printed numbers should equal the earlier local evaluation. python3 selftest_eval2.py
Needs preds/bdd_gdino_p0.json, preds/coda_gdino_p0.json and the evaluation ground truth under the repo root (or under $OVD_LOCAL)."""
import os, sys, tempfile, time, types
from pathlib import Path

L = Path(os.environ.get("OVD_LOCAL", "..")).resolve()
tmp = Path(tempfile.mkdtemp())
(tmp / "results").mkdir()
for d in ("scripts", "preds", "configs"):
    (tmp / d).symlink_to(L / d)
wrap = tmp / "py.sh"   # on Kaggle it is python -u scripts/eval.py ...; here the same command runs in the local directory
wrap.write_text(f'shift; shift; cd {L} && exec {sys.executable} scripts/eval.py "$@"\n')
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
# preds paths in the command are relative (preds/...); eval.py runs in the local directory where the same files exist
m.evaluate(0, "coda", "gdino")
m.evaluate(0, "bdd", "gdino")
m.evaluate(0, "bdd", "gdino")      # second call should read the saved result
m.evaluate(0, "bdd", "notexist")   # on error it prints one line and does not raise
