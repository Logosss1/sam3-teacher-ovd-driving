"""Stage-two summary: metric table for all models + bootstrap confidence intervals over evaluation images (same resamples for every model, so differences are paired).

Usage:
  python analysis/analyze_stage2.py --check      check only: with all weights 1 the numbers must match what eval.py saved
  python analysis/analyze_stage2.py --B 1000     run the bootstrap, write summary_ci.{json,md} to --out
Inputs: box predictions <preds-dir>/{bdd,coda}_<tag>_p0.json (not in the repository; produce them with infer.py),
the metric files eval.py wrote for them in <metrics-dir>, and the evaluation ground truth under DATA (see scripts/common.py).
Models whose prediction files are missing are skipped.
How: pycocotools matches each image once (evaluate); each resample then just gives every image a count,
and the PR curve is recomputed with these weights. Same as duplicating images and re-evaluating, without re-matching.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import common  # noqa: E402
import eval as ev  # noqa: E402  the same eval.py that produced the metric files
from pycocotools.cocoeval import COCOeval  # noqa: E402

PREDS = common.REPO / "preds"                # set from --preds-dir
METRICS = common.REPO / "results" / "metrics"  # set from --metrics-dir
# model name -> file tag
MODELS = {
    "zero-shot": "gdino",
    "F0": "lora_F0",
    "F1": "lora_F1",
    "F2": "lora_F2",
    "S": "lora_S",
    "top20": "lora_top20",
    "bot20": "lora_bot20",
    "rand20_s0": "lora_rand20",
    "rand20_s1": "lora_rand20_s1",
    "rand20_s2": "lora_rand20_s2",
    # two reruns with the same data and seed, only to see run-to-run noise
    "bot20_rerun": "lora_bot20_rerun",
    "rand20_s0_rerun": "lora_rand20_rerun",
}
REC = np.linspace(0, 1, 101)


def collect(gt, dts, cat_ids, need_curve):
    """Match each image once. Per category: valid GT count per image, TP count per image (each IoU threshold), plus score-sorted detections when AP is needed."""
    dt = gt.loadRes(dts)
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, dt, "bbox")
        E.params.imgIds = sorted(gt.getImgIds())
        E.params.catIds = sorted(cat_ids)
        E.evaluate()
    p = E.params
    I, NA, T = len(p.imgIds), len(p.areaRng), len(p.iouThrs)
    cats = []
    for k in range(len(p.catIds)):
        npig, tpc = np.zeros(I), np.zeros((T, I))
        sc, im, tp, fp = [], [], [], []
        for i in range(I):
            e = E.evalImgs[k * NA * I + i]   # area range 0 = all
            if e is None:
                continue
            npig[i] = (np.asarray(e["gtIgnore"]) == 0).sum()
            d = np.asarray(e["dtScores"], dtype=float)
            if d.size == 0:
                continue
            m, ig = np.asarray(e["dtMatches"]) > 0, np.asarray(e["dtIgnore"]).astype(bool)
            t_, f_ = m & ~ig, ~m & ~ig
            tpc[:, i] = t_.sum(1)
            if need_curve:
                sc.append(d); im.append(np.full(d.size, i)); tp.append(t_); fp.append(f_)
        c = {"npig": npig, "tpc": tpc}
        if need_curve:
            if sc:
                s = np.concatenate(sc)
                o = np.argsort(-s, kind="mergesort")
                c.update(im=np.concatenate(im)[o], tp=np.concatenate(tp, 1)[:, o], fp=np.concatenate(fp, 1)[:, o])
            else:
                c.update(im=np.zeros(0, int), tp=np.zeros((T, 0), bool), fp=np.zeros((T, 0), bool))
        cats.append(c)
    return cats


def recall(cats, w):
    """[num categories, T]: recall of each category at each IoU threshold; nan for categories with no GT in this resample."""
    out = []
    for c in cats:
        n = (w * c["npig"]).sum()
        out.append(c["tpc"] @ w / n if n > 0 else np.full(c["tpc"].shape[0], np.nan))
    return np.array(out)


def ap(cats, w):
    """[num categories, T]: 101-point interpolated AP as in COCOeval.accumulate, but with per-image weights."""
    out = []
    for c in cats:
        n = (w * c["npig"]).sum()
        T = c["tp"].shape[0]
        if n == 0:
            out.append(np.full(T, np.nan)); continue
        if c["im"].size == 0:
            out.append(np.zeros(T)); continue
        ww = w[c["im"]]
        tps, fps = np.cumsum(c["tp"] * ww, 1), np.cumsum(c["fp"] * ww, 1)
        rc, pr = tps / n, tps / (fps + tps + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        q = np.zeros((T, REC.size))
        for t in range(T):
            ix = np.searchsorted(rc[t], REC, side="left")
            ok = ix < rc.shape[1]
            q[t, ok] = pr[t, ix[ok]]
        out.append(q.mean(1))
    return np.array(out)


def load(name):
    pd, tag = PREDS, MODELS[name]
    data = {}
    # BDD: 9 classes
    gt = ev.coco_from_dict(common.load_json(common.DATA / "bdd100k" / "bdd_val2k.json"))
    data["bdd"] = collect(gt, common.load_json(pd / f"bdd_{tag}_p0.json"), ev.BDD9, True)
    # CODA
    preds = common.load_json(pd / f"coda_{tag}_p0.json")
    cd = common.DATA / "coda"
    gt = ev.coco_from_dict(common.load_json(cd / "instance_val_agnostic_corner.json"))
    data["corner"] = collect(gt, ev.agnostic(preds), gt.getCatIds(), False)
    gt = ev.coco_from_dict(common.load_json(cd / "instance_val_common.json"))
    data["common"] = collect(gt, [p for p in preds if 1 <= p["category_id"] <= 7], gt.getCatIds(), True)
    classes = common.load_json(common.REPO / "configs" / "classes_coda.json")
    gt = ev.coco_from_dict(common.load_json(cd / "coda_val_fine.json"))
    data["novel"] = collect(gt, preds, [c["id"] for c in classes if not c["common"]], False)
    return data


def metrics(data, wb, wc):
    a = ap(data["bdd"], wb)
    return {"BDD AP": np.nanmean(a), "BDD AP50": np.nanmean(a[:, 0]),
            "CODA AP-common": np.nanmean(ap(data["common"], wc)),
            "CODA novel-recall@0.5": np.nanmean(recall(data["novel"], wc)[:, 0]),
            "CODA AR-agnostic-corner": np.nanmean(recall(data["corner"], wc))}


def stored(name):
    rd, tag = METRICS, MODELS[name]
    b, c = common.load_json(rd / f"bdd_{tag}_p0.json"), common.load_json(rd / f"coda_{tag}_p0.json")
    return {"BDD AP": b["all"]["AP"], "BDD AP50": b["all"]["AP50"], "CODA AP-common": c["AP-common"],
            "CODA novel-recall@0.5": c["novel-recall@0.5"], "CODA AR-agnostic-corner": c["AR-agnostic-corner"]}


def work(args):
    global PREDS, METRICS
    name, B, check, PREDS, METRICS = args
    t0 = time.time()
    data = load(name)
    nb, nc = data["bdd"][0]["npig"].size, data["common"][0]["npig"].size
    point = metrics(data, np.ones(nb), np.ones(nc))
    ref = stored(name)
    err = max(abs(point[k] - ref[k]) for k in point)
    print(f"[{name}] check: max diff vs eval.py {err:.2e} ({time.time() - t0:.0f} s)", flush=True)
    assert err < 1e-9, (name, point, ref)
    if check:
        return name, point, None
    rb, rc = np.random.default_rng(0), np.random.default_rng(1)   # same resamples for all models
    WB = rb.multinomial(nb, np.full(nb, 1 / nb), size=B).astype(float)
    WC = rc.multinomial(nc, np.full(nc, 1 / nc), size=B).astype(float)
    boot = {k: np.zeros(B) for k in point}
    for b in range(B):
        for k, v in metrics(data, WB[b], WC[b]).items():
            boot[k][b] = v
        if (b + 1) % 100 == 0:
            el = time.time() - t0
            print(f"[{name}] bootstrap {b + 1}/{B}, {el / 60:.1f} min elapsed, about {el / (b + 1) * (B - b - 1) / 60:.1f} min left", flush=True)
    return name, point, boot


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--B", type=int, default=1000)
    pa.add_argument("--check", action="store_true")
    pa.add_argument("--procs", type=int, default=4)
    pa.add_argument("--only", default="")
    pa.add_argument("--preds-dir", default=str(PREDS))
    pa.add_argument("--metrics-dir", default=str(METRICS))
    pa.add_argument("--out", default=str(common.REPO / "results"))
    a = pa.parse_args()
    PREDS, METRICS, OUT = Path(a.preds_dir), Path(a.metrics_dir), Path(a.out)
    names = a.only.split(",") if a.only else list(MODELS)
    missing = [n for n in names if not all((PREDS / f"{t}_{MODELS[n]}_p0.json").exists() for t in ("bdd", "coda"))]
    if missing:
        print("skipping (no prediction files in", PREDS, "):", ", ".join(missing), flush=True)
    names = [n for n in names if n not in missing]
    assert names, f"no prediction files found in {PREDS}"
    with Pool(a.procs) as pool:
        res = pool.map(work, [(n, a.B, a.check, PREDS, METRICS) for n in names], chunksize=1)
    if a.check:
        print("CHECK_OK"); sys.exit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    point = {n: p for n, p, _ in res}
    boot = {n: b for n, _, b in res}
    keys = list(next(iter(point.values())))
    np.savez_compressed(OUT / "bootstrap_samples.npz", **{f"{n}|{k}": boot[n][k] for n in boot for k in keys})
    summ = {"B": a.B, "note": "95% interval = percentile interval from resampling evaluation images; differences are paired (same resamples)",
            "models": {n: {k: {"value": float(point[n][k]), "ci95": ci(boot[n][k])} for k in keys} for n in names}}
    rm = {k: np.mean([boot[f"rand20_s{i}"][k] for i in range(3)], 0) for k in keys} if all(f"rand20_s{i}" in boot for i in range(3)) else None
    pairs = [("F1", "zero-shot"), ("F1", "S"), ("F1", "F0"), ("F2", "F1"), ("S", "zero-shot"), ("F0", "zero-shot"),
             ("top20", "rand20_mean"), ("bot20", "rand20_mean"), ("top20", "bot20"), ("rand20_mean", "F1"),
             ("bot20", "bot20_rerun"), ("rand20_s0", "rand20_s0_rerun")]
    get = lambda n, k: rm[k] if n == "rand20_mean" else boot[n][k]
    pt = lambda n, k: float(np.mean([point[f"rand20_s{i}"][k] for i in range(3)])) if n == "rand20_mean" else float(point[n][k])
    summ["paired_diff"] = {}
    for x, y in pairs:
        if (x != "rand20_mean" and x not in boot) or (y != "rand20_mean" and y not in boot) or ("rand20_mean" in (x, y) and rm is None):
            continue
        summ["paired_diff"][f"{x} - {y}"] = {k: {"diff": pt(x, k) - pt(y, k), "ci95": ci(get(x, k) - get(y, k)),
                                                 "frac_boot_gt0": float((get(x, k) - get(y, k) > 0).mean())} for k in keys}
    json.dump(summ, open(OUT / "summary_ci.json", "w"), indent=2, ensure_ascii=False)
    f3 = lambda v: f"{v:.3f}"
    lines = ["| Model | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{f3(point[n][k])} [{f3(ci(boot[n][k])[0])}, {f3(ci(boot[n][k])[1])}]" for k in keys) + " |")
    lines += ["", "Paired differences (* = 95% interval excludes 0)", "", "| Comparison | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for nm, d in summ["paired_diff"].items():
        cell = lambda v: f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" + ("*" if v["ci95"][0] > 0 or v["ci95"][1] < 0 else "")
        lines.append(f"| {nm} | " + " | ".join(cell(d[k]) for k in keys) + " |")
    open(OUT / "summary_ci.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("DONE", OUT)
