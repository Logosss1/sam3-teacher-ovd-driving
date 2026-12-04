# 推理速度（Kaggle Tesla T4，单卡单进程，每张图的平均秒数，来自 infer 日志）

| 模型和数据 | 图像数 | 平均 s/张 | 最小到最大 | 约合 FPS |
|---|---|---|---|---|
| SAM 3（老师），CODA val，28 类 | 3884 | 8.88 | 8.50 到 9.28 | 0.11 |
| Grounding DINO-T zero-shot，BDD train 伪标签 | 5000 | 0.59 | 0.56 到 0.63 | 1.69 |
| Grounding DINO-T + LoRA（已合并），CODA val，28 类 | 53724 | 0.59 | 0.57 到 0.61 | 1.69 |
| Grounding DINO-T + LoRA（已合并），BDD val | 22000 | 0.53 | 0.50 到 0.57 | 1.88 |

同在 CODA val 上，SAM 3 每张图用时是 Grounding DINO-T 的 15.0 倍。
说明：计时包含读图和后处理；测的时候同一台机器的另一张 T4 也在跑别的任务，CPU 是共用的；SAM 3 的 16 个日志只覆盖 CODA 的一部分分块（其余分块的日志在更早的运行里）。LoRA 合并进权重后不增加推理时间。
