# Inference speed (Kaggle Tesla T4, one GPU, one process, mean seconds per image from the inference logs)

| Model and data | Images | Mean s/img | Min to max | Approx. FPS |
|---|---|---|---|---|
| SAM 3 (teacher), CODA val, 28 classes | 3884 | 8.88 | 8.50 to 9.28 | 0.11 |
| Grounding DINO-T zero-shot, BDD train pseudo-labels | 5000 | 0.59 | 0.56 to 0.63 | 1.69 |
| Grounding DINO-T + LoRA (merged), CODA val, 28 classes | 53724 | 0.59 | 0.57 to 0.61 | 1.69 |
| Grounding DINO-T + LoRA (merged), BDD val | 22000 | 0.53 | 0.50 to 0.57 | 1.88 |

On CODA val, SAM 3 takes 15.0x as long per image as Grounding DINO-T.
Notes: timing includes image loading and post-processing. The other T4 on the same machine was running another job, sharing the CPU. The 16 SAM 3 logs cover only part of the CODA chunks (logs of the rest are in earlier runs). Merged LoRA weights add no inference time.
