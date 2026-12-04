"""Run the cluster scripts on a local machine: only the paths in common are swapped for local dirs, the scripts are unchanged.
Usage: python scripts/local.py eval.py --dataset bdd --preds preds/x.json --out results/x.json
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

common.REPO = HERE.parent
common.SCRATCH = HERE.parent
common.DATA = HERE.parent / "data"
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(str(HERE / script), run_name="__main__")
