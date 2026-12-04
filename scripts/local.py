"""在 Mac 上跑集群的脚本：只把 common 里的路径换成本地目录，脚本本身不改。
用法：python scripts/local.py eval.py --dataset bdd --preds preds/x.json --out results/x.json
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
