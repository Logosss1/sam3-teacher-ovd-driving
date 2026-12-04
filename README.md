<div align="center">

# SAM 3 as a Teacher for Open-Vocabulary Detection in Driving Scenes

<em>Zero-shot evaluation of three open-vocabulary models on BDD100K and CODA, and label-free adaptation of Grounding DINO-T with SAM 3 pseudo-labels and LoRA.</em>

<img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat" alt="License: MIT">
<img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/Transformers-FFD21E.svg?style=flat&logo=HuggingFace&logoColor=black" alt="Hugging Face Transformers">
<img src="https://img.shields.io/badge/PEFT-LoRA-8A2BE2.svg?style=flat" alt="PEFT LoRA">

</div>

## Overview

Open-vocabulary detectors accept any class name as a text prompt, which makes them attractive for the long tail of objects on the road. This project asks two questions:

1. How do current open-vocabulary models perform zero-shot on driving data, including rare road objects?
2. Can a large promptable segmenter teach a small detector to do better on driving scenes without any human labels?

For the first question we evaluate **Grounding DINO-T**, **OWLv2** and **SAM 3** on BDD100K val (2,000 images) and CODA val (4,884 images of road corner cases). For the second we use SAM 3 as a teacher: it pseudo-labels 5,000 unlabeled BDD100K training images, and Grounding DINO-T is fine-tuned on those labels with LoRA.

## Highlights

- **One inference and evaluation path for three models.** `scripts/infer.py` and `scripts/eval.py` run Grounding DINO, OWLv2 and SAM 3 with the same class lists, prompts and metrics.
- **Three pseudo-label filters and a self-training control**, so the effect of the teacher is separated from the effect of fine-tuning itself.
- **Paired bootstrap confidence intervals** over evaluation images for every reported difference.
- **Naming versus localization analysis** on CODA: whether a missed object was not boxed at all or boxed under the wrong name.
- **Disagreement-based image selection** across the three models, compared with random subsets over three seeds.
- **Resumable orchestration** for two T4 GPUs: job queue, checkpoint resume, evaluation right after each inference job, and regular progress lines.

## Method

<p align="center"><img src="docs/method.png" width="85%" alt="Pipeline: SAM 3 pseudo-labels, filtering, LoRA fine-tuning of Grounding DINO-T, evaluation"></p>

- Student: Grounding DINO-T (`IDEA-Research/grounding-dino-tiny`), LoRA r=16, lr 1e-4, effective batch 4, 3 epochs.
- Teacher: SAM 3 (`facebook/sam3`) prompted with class names.
- Pseudo-labels on 5,000 BDD100K train images. No ground-truth boxes are used for training.
- Filters: **F0** score >= 0.1 (no real filtering), **F1** score >= 0.5, **F2** F1 plus low-score boxes that agree with zero-shot Grounding DINO.
- **S**: control where the student is trained on its own pseudo-labels, with the same number of boxes as F1.
- top20 / bot20 / rand20: 1,000 images with the highest / lowest / random cross-model disagreement, F1 labels.
- `transformers==5.23.0`, `peft==0.21.3`, Tesla T4.

<p align="center"><img src="docs/pseudo_filter.jpg" width="100%" alt="SAM 3 pseudo-labels on one training image under the filters F0, F1 and F2"></p>

SAM 3 pseudo-labels on one training image under the three filters. Orange boxes are the ones F2 adds to F1. The image is from BDD100K and is used under the [BDD100K license](docs/BDD100K_LICENSE.txt).

## Results

### Zero-shot

<p align="center"><img src="docs/zeroshot.png" width="90%" alt="Zero-shot results of Grounding DINO-T, OWLv2 and SAM 3"></p>

| Model | BDD AP | BDD AP50 | CODA AP-common | CODA novel recall@0.5 | CODA AR-agnostic-corner |
|---|---|---|---|---|---|
| Grounding DINO-T | 0.263 | 0.454 | 0.241 | 0.727 | 0.623 |
| OWLv2 | 0.249 | 0.491 | 0.236 | 0.854 | 0.610 |
| SAM 3 | 0.349 | 0.627 | 0.337 | 0.839 | 0.620 |

SAM 3 has the highest AP on both sets, which supports using it as the teacher. Source files: [`results/metrics/`](results/metrics).

### Pseudo-label adaptation

<p align="center"><img src="docs/adaptation.png" width="90%" alt="BDD100K AP and CODA AP-common after LoRA fine-tuning on pseudo-labels, with 95% bootstrap intervals"></p>

The dashed line is the zero-shot student. 95% intervals come from a bootstrap over evaluation images (1,000 resamples). Full table and paired differences: [`results/summary_ci.md`](results/summary_ci.md).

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

**Findings**

- The teacher matters. F1 beats the self-training control S by +0.036 BDD AP [0.027, 0.043] and +0.051 CODA AP-common [0.047, 0.056].
- Filtering matters. Unfiltered labels (F0) are worse than not training at all.
- The gain is on common classes. Novel-class recall does not change (+0.006 [-0.016, +0.026]) and class-agnostic corner-case recall drops by 0.022.
- Picking high-disagreement images does not help: top20 is about one AP point below random; bot20 matches random.
- 1,000 images do as well as 5,000 on BDD AP.
- Speed on a T4: SAM 3 takes 8.88 s per CODA image, Grounding DINO-T 0.59 s (15x faster, still only about 1.7 FPS). See [`results/speed.md`](results/speed.md).

The intervals cover sampling of evaluation images only. Repeating a training run with the same configuration moves metrics by up to 0.005, so smaller differences should not be read as findings.

## Project Structure

```
.
├── scripts/      # core pipeline
│   ├── prep_data.py             # sample BDD100K, build COCO-style files
│   ├── infer.py                 # unified inference: Grounding DINO / OWLv2 / SAM 3
│   ├── eval.py                  # BDD100K and CODA metrics
│   ├── pseudo.py                # F0 / F1 / F2 pseudo-label filters
│   ├── student.py               # control S: student self-training labels
│   ├── disagree.py              # disagreement-based image selection
│   ├── train_lora.py            # LoRA fine-tuning of Grounding DINO-T
│   ├── naming.py                # naming-vs-localization analysis
│   ├── ens.py                   # prompt ensemble
│   ├── plot_results.py          # result charts in docs/
│   └── plot_*.py                # other figures
├── kaggle/       # orchestration for 2x T4: job queue, resume, progress logging, self-tests
├── analysis/     # analyze_stage2.py: summary table and paired bootstrap intervals
├── configs/      # class lists and text prompts
├── slurm/        # batch templates for a Slurm cluster
├── lists/        # file names of the sampled BDD100K images (seed 0)
├── results/      # per-model metric files, summary with intervals, speed table
└── docs/         # method diagram, result charts, one BDD100K example figure with its license
```

## Getting Started

### Prerequisites

- Python 3 with PyTorch and a CUDA GPU (all reported runs used a 16 GB Tesla T4).
- A Hugging Face account with access to the gated `facebook/sam3` model.
- BDD100K and CODA downloaded from their official sources (see [Data and External Code](#data-and-external-code)).

### Installation

```bash
git clone https://github.com/Logosss1/sam3-teacher-ovd-driving
cd sam3-teacher-ovd-driving
pip install transformers==5.23.0 peft==0.21.3 pycocotools torchvision gdown
```

Paths are set at the top of `scripts/common.py`; edit them to match your machine.

### Usage

```bash
python scripts/prep_data.py --part bdd ...        # sample BDD100K, build COCO-style files (see --help)
python scripts/infer.py --model sam3 --ckpt facebook/sam3 --images data/bdd100k/bdd_train5k.txt --img-dir <bdd>/100k/train --classes configs/classes_coda.json --out preds/pseudo_sam3_raw.json
python scripts/pseudo.py                          # writes the F0 / F1 / F2 label files
python scripts/train_lora.py --labels preds/pseudo_F1.json --name lora_F1
python scripts/eval.py --dataset bdd --preds preds/bdd_lora_F1_p0.json --out results/bdd_lora_F1_p0.json
```

Each script's docstring lists its arguments.

### Testing

```bash
python analysis/analyze_stage2.py --check         # verifies the bootstrap code reproduces eval.py exactly (needs prediction files)
cd kaggle && python selftest_train2.py            # scheduling, resume and progress lines with fake jobs, no GPU needed
```

## Limitations

- The gain from SAM 3 pseudo-labels is confined to common classes; novel-class recall is unchanged and class-agnostic corner-case recall drops slightly.
- Apart from the random subsets (three seeds), configurations were not repeated across seeds.
- Pseudo-labels come from 5,000 images of one dataset; larger pools and other teachers were not tried.
- Grounding DINO-T runs at about 1.7 FPS on a T4, so the student is faster than the teacher but not real-time.

## Data and External Code

No dataset annotations, model weights, or box predictions are stored here, and no images apart from one BDD100K example used as a figure.

- BDD100K: http://bdd-data.berkeley.edu/ (images via https://huggingface.co/datasets/Xing1210/bdd100k)
- CODA: https://coda-dataset.github.io/ . Its license does not allow redistribution; download it yourself. The evaluation ground-truth files come from the official evaluator in https://github.com/coda-dataset/coda-dataset.github.io
- Grounding DINO: https://github.com/IDEA-Research/GroundingDINO , used through Hugging Face `transformers`
- OWLv2: https://huggingface.co/google/owlv2-base-patch16-ensemble
- SAM 3: https://huggingface.co/facebook/sam3 (gated model, needs an access token)
- PEFT (LoRA): https://github.com/huggingface/peft
- pycocotools: https://github.com/cocodataset/cocoapi

## License

Code in this repository is released under the [MIT License](LICENSE). The datasets and pretrained models keep their own licenses. The example image `docs/pseudo_filter.jpg` is derived from BDD100K and is covered by the [BDD100K license](docs/BDD100K_LICENSE.txt), not by MIT.
