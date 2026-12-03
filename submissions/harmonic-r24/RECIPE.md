# Frozen 200-seed finalist: progressive R24 harmonic

**Identity**: `VERIFY200_FREEZE.json`, seeded jobs `v200_conf_lift_71001` through `v200_conf_lift_71200`. Hashes of the active worker and controller: `v200-source.sha256`. These seeds are disjoint from the 5 paired development and 20 confirmation seeds. No weights, BN buffers or optimizer states carry over; only compiled kernels are reused. Retain failures, never replace or pool runs.

**Head and loss**. For feature vector h and trainable prototype w_k, define points on the unit sphere in 257 dimensions:

    x = (h, 24) / sqrt(||h||² + 24²)
    p_k = (w_k / max(||w_k||, 1e-8), 0)
    d_k = 1 - <x,p_k> = 0.5 ||x-p_k||²     (for nondegenerate prototypes)
    z_k = -16 log(d_k + 1e-4)
    P(k|h) = (d_k+1e-4)^(-16) / Σ_j (d_j+1e-4)^(-16)
    loss = -Σ_i Σ_k (0.8 [k=y_i] + 0.2/10) log P(k|h_i)

Prototype and score arithmetic is FP32; body convolutions are FP16. The code evaluates this NLL via `cross_entropy` on the harmonic log scores; there is no trained linear CE classifier or CE warm start. Lifting preserves some feature-length information, unlike cosine-normalizing h alone. The direction-only prototypes, smoothed targets, altered backbone/training schedule and augmentation need organizer approval; this is not a claim about strict unmodified Euclidean harmonic loss.

**One training run**. CIFAR-10 official 50k/10k splits, no external training data. Commit-pinned Hiverge architecture (64,256,256), Muon conv optimizer (initial LR .205), SGD biases (.0573) and harmonic prototypes (initial LR .0026171875 × 2000/1536 × .5, no decay), 7 whitening-bias updates. Whiten with first 960 training examples. Exactly 272 updates at batch 1536: indices 0–107 bilinear 24×24 (pool last grid with 2×2), 108–271 standard 32×32. Crop, alternating flips and donor color jitter precede resize. Full-resolution original six-view weighted-score TTA on 10k; no ensembling or BN recalibration. The *stock* loader kernel work is **not used** by this donor-based finalist.

**Clock**. Warm the graph with an entire random-label trial before scoring. Include whitening + all training including resize/augmentation + final TTA and prediction count. In the verification worker the training event is recorded before each epoch reseed. Initial loader construction/standard device staging and optimizer/model reset precede the clock as in the reference; per-epoch single-view evaluation and artifact serialization are outside. Durations are sums of CUDA-event intervals, not allocation-to-disk or rental wall time. Every scored trial saves the 10k score vectors, labels, predictions, raw epoch rows, checkpoint and checksums. Fixed-budget endpoint, not a measured first crossing or a proved minimum. No simultaneous live CE benchmark. Published 1.98 s successor uses CE and is not beaten by these times.
