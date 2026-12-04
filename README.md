# sam3-teacher-ovd-driving

Can a large promptable segmenter teach a small open-vocabulary detector to see driving scenes better, without any human labels?

We use **SAM 3** as a teacher to pseudo-label unlabeled BDD100K training images, then fine-tune **Grounding DINO-T** with LoRA on those labels, and evaluate on BDD100K val (2,000 images) and CODA val (4,884 images of road corner cases).

## What is here

| Path | Content |
|---|---|
| `scripts/` | Core pipeline: data prep (`prep_data.py`), unified inference for Grounding DINO / OWLv2 / SAM 3 (`infer.py`), evaluation (`eval.py`), pseudo-label filtering (`pseudo.py`), student self-training control (`student.py`), disagreement-based image selection (`disagree.py`), LoRA training (`train_lora.py`), naming-vs-localization analysis (`naming.py`), figures (`plot_pseudo_filter.py`, `plot_failure_cases.py`) |
| `kaggle/` | Orchestration for 2x T4 on Kaggle: job queue, checkpoint resume, per-model evaluation right after inference, progress logging, and self-tests |
| `analysis/` | `analyze_stage2.py`: summary table and paired bootstrap confidence intervals over evaluation images |
| `configs/` | Class lists and text prompts |
| `slurm/` | Batch templates for a Slurm cluster |
| `lists/` | File names of the sampled BDD100K images (seed 0) |
| `results/` | Per-model metric files (`metrics/`), summary with confidence intervals, speed table |

## Setup

- Student: Grounding DINO-T (`IDEA-Research/grounding-dino-tiny`), LoRA r=16, lr 1e-4, effective batch 4, 3 epochs.
- Teacher: SAM 3 (`facebook/sam3`) prompted with class names.
- Pseudo-labels on 5,000 BDD100K train images. No ground-truth boxes are used for training.
- Filters: **F0** score >= 0.1 (no real filtering), **F1** score >= 0.5, **F2** F1 plus low-score boxes that agree with zero-shot Grounding DINO.
- **S**: control where the student is trained on its own pseudo-labels, with the same number of boxes as F1.
- top20 / bot20 / rand20: 1,000 images with the highest / lowest / random cross-model disagreement, F1 labels.
- `transformers==5.23.0`, `peft==0.21.3`, Tesla T4.

## Results

95% intervals come from a bootstrap over evaluation images (1,000 resamples). Full table and paired differences: [`results/summary_ci.md`](results/summary_ci.md).

| Model | BDD AP | BDD AP50 | CODA AP-common | CODA novel recall@0.5 | CODA AR-agnostic-corner |
|---|---|---|---|---|---|
| Grounding DINO-T zero-shot | 0.263 | 0.454 | 0.241 | 0.727 | 0.623 |
| F0 | 0.240 | 0.443 | 0.228 | 0.647 | 0.584 |
| F1 | 0.277 | 0.507 | 0.286 | 0.733 | 0.601 |
| F2 | 0.240 | 0.441 | 0.251 | 0.763 | 0.602 |
| S (self-training control) | 0.241 | 0.420 | 0.236 | 0.707 | 0.619 |
| top20 | 0.264 | 0.478 | 0.290 | 0.697 | 0.609 |
| bot20 | 0.274 | 0.506 | 0.293 | 0.729 | 0.614 |
| rand20 (3 seeds) | 0.277 / 0.273 / 0.274 | 0.505 / 0.499 / 0.500 | 0.300 / 0.299 / 0.299 | 0.714 / 0.709 / 0.715 | 0.612 / 0.613 / 0.613 |

What the numbers say:

- The teacher matters. F1 beats the self-training control S by +0.036 BDD AP [0.027, 0.043] and +0.051 CODA AP-common [0.047, 0.056].
- Filtering matters. Unfiltered labels (F0) are worse than not training at all.
- The gain is on common classes. Novel-class recall does not change (+0.006 [-0.016, +0.026]) and class-agnostic corner-case recall drops by 0.022.
- Picking high-disagreement images does not help: top20 is about one AP point below random; bot20 matches random.
- 1,000 images do as well as 5,000 on BDD AP.
- Speed on a T4: SAM 3 takes 8.88 s per CODA image, Grounding DINO-T 0.59 s (15x faster, still only about 1.7 FPS). See [`results/speed.md`](results/speed.md).

The intervals cover sampling of evaluation images only. Repeating a training run with the same configuration moves metrics by up to 0.005, so smaller differences should not be read as findings.

## Running

```bash
pip install transformers==5.23.0 peft==0.21.3 pycocotools torchvision gdown
python scripts/prep_data.py --part bdd ...        # sample BDD100K, build COCO-style files (see --help)
python scripts/infer.py --model sam3 --ckpt facebook/sam3 --images data/bdd100k/bdd_train5k.txt --img-dir <bdd>/100k/train --classes configs/classes_coda.json --out preds/pseudo_sam3_raw.json
python scripts/pseudo.py                          # writes the F0 / F1 / F2 label files
python scripts/train_lora.py --labels preds/pseudo_F1.json --name lora_F1
python scripts/eval.py --dataset bdd --preds preds/bdd_lora_F1_p0.json --out results/bdd_lora_F1_p0.json
python analysis/analyze_stage2.py --check         # verifies the bootstrap code reproduces eval.py exactly
```

Paths are set in `scripts/common.py`. Each script's docstring lists its arguments.

## Data and external code

No images, annotations, model weights, or box predictions are stored here.

- BDD100K: https://www.bdd100k.com/ (images via https://huggingface.co/datasets/Xing1210/bdd100k)
- CODA: https://coda-dataset.github.io/ . Its license does not allow redistribution; download it yourself. The evaluation ground-truth files come from the official evaluator in https://github.com/coda-dataset/coda-dataset.github.io
- Grounding DINO: https://github.com/IDEA-Research/GroundingDINO , used through Hugging Face `transformers`
- OWLv2: https://huggingface.co/google/owlv2-base-patch16-ensemble
- SAM 3: https://huggingface.co/facebook/sam3 (gated model, needs an access token)
- PEFT (LoRA): https://github.com/huggingface/peft
- pycocotools: https://github.com/cocodataset/cocoapi
