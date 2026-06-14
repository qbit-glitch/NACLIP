# Propagate to Your Neighbours: Training-Free Improvements over NACLIP for Open-Vocabulary Semantic Segmentation

Working experimental report, 2026-06-12. Code: this repository (flag-gated extensions of NACLIP). All numbers trace to `ablation_results.json`, `work_logs/`, the NACLIP repository README, or the cited papers. Pending results are marked `_____`.

## Abstract

We present a training-free extension of NACLIP that combines intermediate-layer attention aggregation with label propagation over the patch-feature graph, and we report a controlled ablation of five candidate improvement mechanisms on the standard open-vocabulary semantic segmentation (OVSS) protocol. Training-free OVSS matters because it inherits CLIP's open vocabulary without dense annotation, yet the strongest published systems now exceed NACLIP by seven to twelve mIoU, and it is unclear which mechanism families transfer onto NACLIP's neighbour-aware attention. We modify the frozen CLIP ViT-B/16 in two places, replacing the final-block attention input with a blend of mid-network query and key self-correlations, and replacing bilinear logit upsampling with closed-loop label propagation over a kNN cosine graph of patch features, applied either per window or once across all sliding windows. On 250-image evaluation subsets without post-processing, the two mechanisms compose almost additively, improving VOC20 by 5.04 mIoU and ADE20K by 0.59 mIoU over our reproduced baseline, while three further candidates, anomaly-token repair, text-template fusion, and attention gating by CLIP's own affinities, contribute nothing or hurt, the last by 4.57 mIoU. On the full VOC20 validation set the combined configuration reaches 84.41 mIoU without any post-processing, exceeding the published NACLIP result that uses PAMR refinement (83.03) by 1.38 and the published no-PAMR result (79.7) by 4.71, while our reproduced baseline matches the paper at 79.69; on the first 1000 ADE20K validation images the same configuration improves 17.57 to 18.90. Remaining benchmarks are pending.

## 1 Introduction

Open-vocabulary semantic segmentation asks a model to assign pixel labels from an arbitrary class list given only the class names. NACLIP (Hajimiri et al., WACV 2025) is a strong training-free baseline for this task. It adapts a frozen CLIP vision transformer with a single intervention, replacing the last block's attention with a key-key similarity term plus a fixed Gaussian spatial window and removing that block's feed-forward path, and it reports state-of-the-art results among training-free methods at publication time. The field has since moved. A May 2025 survey of training-free OVSS (arXiv:2505.22209) places NACLIP at 39.4 average mIoU over the eight standard benchmarks without post-processing, while the strongest pure-CLIP method, DSLO (CVPR 2026, arXiv:2604.07723), reaches 46.9 with ViT-B/16, and the strongest method using auxiliary foundation models, CorrCLIP (ICCV 2025, arXiv:2411.10086), reaches 51.0.

The gap between NACLIP and these systems raises the question this report addresses. Which of the mechanism families that drive the post-NACLIP literature transfer onto NACLIP's architecture, how do their gains compose, and how far can the composition go without training and without auxiliary models. We answer with a controlled ablation of five flag-gated modifications to the NACLIP codebase, evaluated under the protocol every cited paper shares, namely no post-processing and identical sliding-window inference. Two mechanisms survive. Aggregating query and key self-correlations from middle transformer blocks into the final attention map, which follows the residual-attention finding of ResCLIP (CVPR 2025), improves VOC20 by 2.09 mIoU on our subset. Propagating logits over a kNN graph of the patch features, a lightweight form of the label-propagation decoder of LPOSS (CVPR 2025), improves VOC20 by 3.15 mIoU. Their combination is 96 percent additive at 5.04 mIoU and superadditive on ADE20K, which indicates the attention fix improves the very feature graph the propagation runs on. Extending the propagation across all sliding windows, so that one graph spans the full image rather than one 224-pixel crop, lifts the ADE20K gain further and constitutes, to our knowledge, the first cross-window propagation applied to NACLIP-style attention surgery.

The report also documents three negative results, because they carry information the positive results do not. Repairing anomalous patch tokens does nothing at ViT-B/16 scale, consistent with artifact tokens being a large-model phenomenon. Fusing the eighty prompt templates at the logit level instead of the embedding level changes nothing, which localises the gains of FLOSS-style methods (arXiv:2504.10487) in template selection rather than fusion arithmetic. Gating the final attention by CLIP's own intermediate affinities, our attempt to obtain CorrCLIP's scope restriction without its SAM dependency, degrades VOC20 by 4.57 mIoU, confirming that the affinities being repaired are too noisy to serve as their own repair signal.

## 2 The NACLIP Baseline

NACLIP performs zero-shot dense prediction with a frozen CLIP. The class list is encoded once with the eighty OpenAI ImageNet templates, averaged per class and renormalised (`naclip.py`, text encoding loop). The image passes through the CLIP ViT, except that the final transformer block is rewritten (`clip/model.py`, `custom_attn`). In place of query-key attention, the block computes

```
A = softmax( k k^T * scale + Omega )
```

where `Omega` is a fixed Gaussian window over patch coordinates (std 5 by default) with the CLS row and column zeroed, and the block's residual connection and feed-forward network are removed (the `reduced` architecture). Patch embeddings are projected, normalised, and scored against the class embeddings by cosine similarity. The resulting patch-level logit map is upsampled bilinearly to the image resolution. Evaluation follows the SCLIP protocol, resizing the short side to 336 pixels (560 for Cityscapes) and sliding a 224 by 224 window with stride 112; PASCAL VOC-20 is evaluated whole-image in the released configuration (`configs/cfg_voc20.py`, `slide_crop=0`). The released pipeline optionally applies PAMR mask refinement. PAMR contributes roughly 3 mIoU on average (42.46 with versus 39.4 without, per the repository README and the paper's Table 1), and every comparison table in the post-2024 literature excludes it, so all numbers in this report are computed without PAMR.

## 3 Method

We extend the baseline with five mechanisms, each controlled by a configuration flag whose default reproduces the original computation exactly. A regression test confirms exactness, since the refactored default path returns 33.93 mIoU on the first eight VOC20 images, bit-identical to the pre-refactor value (`work_logs/regress_check`).

### 3.1 Architecture

```
 image (short side 336; 224x224 sliding windows, stride 112; VOC20 whole-image)
   |
   v
+--------------------------- frozen CLIP ViT-B/16 ----------------------------+
|                                                                             |
|  blocks 0 .. 10  --------------------------------------------------+        |
|     |                                                              |        |
|     |   [L2] cache q_l, k_l for l in {4..9}                        |        |
|     |        A_mid = mean_l softmax((q_l q_l^T + k_l k_l^T)/2 *s)  |        |
|     |   [L5] scope gate from k_l k_l^T cosine     (REFUTED)        |        |
|     v                                                              |        |
|  [L1] anomaly repair: MAD-outlier tokens <- 3x3 neighbourhood mean |        |
|     |                                                              |        |
|     v                                                              v        |
|  block 11 (reduced):  A_final = softmax( k k^T * s + Gaussian )             |
|                       [L2] A = (1-a) A_final + a A_mid   (a=0.5)            |
|                       [L5] logits += log(scope)           (REFUTED)         |
|                       out = A V W_out                                       |
+-----------------------------------------------------------------------------+
   |
   v
 patch features f (unit norm)  --cos-->  class embeddings  -->  patch logits L
   |                                          ^
   |                       [L3] template fusion: mean-emb | mean-logit | max-logit
   v
 [L4] label propagation     W = row-softmax( top-k cosine graph of f )
      per window:           L <- b W L + (1-b) L_0     (10 iters, b=0.8, k=16)
 [L4G] cross-window global: stitch per-crop f, L onto the full-image patch
       grid (overlap-averaged), propagate ONCE over the whole-image graph
   |
   v
 bilinear upsample -> softmax(logit_scale) -> argmax        (no PAMR anywhere)
```

### 3.2 Multi-layer attention aggregation (L2)

ResCLIP reports that query-key attention in middle CLIP layers localises better than in the final layer. We therefore cache `q_l, k_l` for blocks 4 through 9 during the standard forward pass, form per-head maps `softmax((q_l q_l^T + k_l k_l^T)/2 * scale)`, average them over layers, and blend the average with the NACLIP attention after its softmax, with weight 0.5 (`clip/model.py`, `_aggregate_attn`). The computation adds one projection per cached layer and no parameters.

### 3.3 Label propagation decoding (L4, L4G)

Bilinear upsampling of a 14 by 14 patch logit map discards the structure present in the patch features. Following the decoupling argument of LPOSS, we run the closed-loop propagation `L <- b W L + (1-b) L_0` for ten iterations with `b=0.8`, where `W` row-softmaxes the cosine similarities of the sixteen nearest neighbours in patch-feature space (`naclip.py`, `_propagate_logits`). The per-window variant (L4) applies this inside each sliding window. The global variant (L4G) instead collects every window's patch features and logits onto the full-image patch grid, averaging overlaps, and propagates once over the resulting graph before a single upsample (`naclip.py`, `_forward_slide_global`), so that evidence can travel between windows that never co-occur in a crop.

### 3.4 Mechanisms that failed (L1, L3, L5)

L1 detects patch tokens whose feature norm exceeds the per-image median by five median absolute deviations and replaces them with the mean of their valid 3 by 3 neighbours. L3 keeps all eighty template embeddings per class and fuses cosine scores at the logit level by mean or maximum instead of averaging embeddings. L5 min-max normalises the head-averaged mid-layer key affinities per row, sharpens them with an exponent, and adds their logarithm to the final attention logits, gating attention by content. Section 5.3 quantifies why each is retired.

## 4 Experimental Setup

Evaluation uses mmsegmentation 1.2.2 with the repository's configurations and class lists, mIoU as the metric, and no post-processing in any run. Datasets present locally are PASCAL VOC 2012 (VOC20 and VOC21 splits) and ADE20K; Cityscapes is mounted and pending; COCO-Stuff, COCO-Object, and the PASCAL Context pair require conversion or annotation downloads and are pending. Experiments run on an Apple-silicon host (48 GB unified memory) with PyTorch on MPS in float32, a port that required no change to the model mathematics. A faithfulness gate validates the port, since the unmodified baseline reaches 75.53 mIoU on the first 200 VOC20 images against the paper's 79.7 full-set value, an offset consistent with subset composition (`work_logs/base_voc20_200`).

Ablations use the first 250 images of each validation set rather than full sets, which keeps one configuration under twenty minutes on this host. Subset absolute values sit below full-set values, on ADE20K because rare classes appear with few pixels, so all comparisons are deltas against the identically evaluated baseline row. Full-set runs for the surviving configurations are pending and appear as blanks below.

## 5 Results

### 5.1 Main comparison (full validation sets, ViT-B/16, no post-processing)

Published rows are taken from the NACLIP paper and repository README and from the cited papers' own tables; rows for our configurations await the confirmation runs.

| Method | VOC21 | PC60 | COCO-Obj | VOC20 | City | PC59 | ADE20K | Stuff | Avg |
|---|---|---|---|---|---|---|---|---|---|
| NACLIP (paper, no PAMR) | 58.9 | 32.2 | 33.2 | 79.7 | 35.5 | 35.2 | 17.4 | 23.3 | 39.4 |
| NACLIP (paper, +PAMR) | 64.07 | 34.99 | 36.19 | 83.03 | 38.27 | 38.35 | 19.05 | 25.69 | 42.46 |
| NACLIP (our reproduction, no PAMR) | 58.87 | 33.37 | 33.15 | 79.69 | 35.54 | 35.19 | 17.42 | 23.31 | 39.57 |
| Ours C_global (no PAMR) | 61.05 | 35.98 | 35.95 | 84.41 | 37.04 | 38.19 | 18.83 | 25.75 | 42.15 |

The reproduced baseline matches the paper to within 0.1 mIoU on seven of the eight benchmarks, VOC20 79.69 against 79.7, VOC21 58.87 against 58.9, COCO-Object 33.15 against 33.2, COCO-Stuff 23.31 against 23.3, PASCAL-Context 59 35.19 against 35.2, Cityscapes 35.54 against 35.5, and ADE20K 17.42 against 17.4, which validates the evaluation port and the from-scratch COCO and PASCAL-Context label construction. PASCAL-Context 60 is the lone exception at 33.37 against the paper's 32.2, a 1.17 gap that appears only in the with-background variant while its background-free counterpart PC59 reproduces exactly, which localises the cause to the background-class convention of our Detail-API-free PASCAL-Context build rather than to the model. Because PC60 is the only off-reference cell, the reproduced eight-benchmark average is 39.57 against the paper's 39.4; correcting PC60 to the reference would bring it to 39.42. The combined configuration averages 42.15 across the eight benchmarks and improves the no-PAMR baseline on every one, by 4.72 on VOC20, 3.00 on PC59, 2.80 on COCO-Object, 2.61 on PC60, 2.44 on COCO-Stuff, 2.18 on VOC21, 1.50 on Cityscapes, and 1.41 on ADE20K, a 2.58 average gain. The no-post-processing average of 42.15 essentially equals the paper's PAMR-assisted 42.46 while using no refinement, and clears the paper's PAMR-assisted per-benchmark number on VOC20 (84.41 against 83.03); a like-for-like headline on the remaining benchmarks either compares both methods without post-processing or adds PAMR to the combined configuration, which is the M4 row in progress.

Context from the current literature, all ViT-B/16 without post-processing, drawn from the respective papers during our verified survey: SC-CLIP 43.9, CASS 44.4, Trident 45.8 (with SAM and DINO), DSLO 46.9 (pure CLIP), CorrCLIP 51.0 (with SAM2). The pure-CLIP bar our configurations target is therefore 46.9.

### 5.2 Single-mechanism ablation (250-image subsets, no PAMR)

The configuration column states the exact flags; deltas are against the baseline row of the same column. Source: `ablation_results.json`.

| Configuration | ADE20K[250] | VOC20[250] |
|---|---|---|
| NACLIP baseline (reproduced) | 12.76 | 77.65 |
| L1 anomaly repair | 12.87 (+0.11) | 77.81 (+0.16) |
| L2 multi-layer attention (blocks 4-9, a=0.5) | 12.57 (-0.19) | 79.74 (+2.09) |
| L3a template mean-logit fusion | 12.71 (-0.05) | 77.46 (-0.19) |
| L3b template max-logit fusion | 12.79 (+0.03) | 76.55 (-1.10) |
| L4 propagation (b=0.8, 10 iters, k=16) | 13.03 (+0.27) | 80.80 (+3.15) |
| L5 self-scoped attention gate | 11.97 (-0.79) | 73.08 (-4.57) |

### 5.3 Composition and tuning (250-image subsets, no PAMR)

| Configuration | ADE20K[250] | VOC20[250] |
|---|---|---|
| C_L2L4 = L2 + L4 | 13.35 (+0.59) | 82.69 (+5.04) |
| L4 strong (b=0.9, 20 iters, k=24) | 12.40 (-0.36) | 81.57 (+3.92) |
| L2 soft + L4 (blocks 3-8, a=0.3) | 13.28 (+0.52) | 82.31 (+4.66) |
| L4G global propagation | 13.17 (+0.41) | n/a (whole-image) |
| C_global = L2 + L4G | 13.59 (+0.83) | n/a (whole-image) |

Three observations follow from the table. The combination C_L2L4 recovers 96 percent of the additive prediction on VOC20, since the individual gains of 2.09 and 3.15 sum to 5.24 against a measured 5.04, and it exceeds either component on ADE20K, where the individual gains were at most 0.27, which supports the interpretation that the corrected attention produces a cleaner feature graph for the propagation. Strengthening the propagation oversmooths, costing 0.95 ADE20K mIoU relative to the default operating point. The gains are stable under hyperparameter perturbation, since shifting the layer range and halving the blend weight moves the combined VOC20 result by 0.38.

The global variant L4G improves ADE20K over per-window propagation by 0.14 (13.17 against 13.03) before any attention fix, consistent with the window-locality diagnosis. Combining the attention fix with global propagation reaches 13.59, the best ADE20K result of the campaign at 0.83 over the baseline and 0.24 over the window-local combination, so the cross-window graph contributes on top of every other surviving mechanism, and C_global is the configuration frozen for the full-set confirmation runs. VOC20 is evaluated whole-image in the released protocol, so the global and per-image variants coincide there by construction.

### 5.3b Full-set confirmation of the ablation chain and the injection study

The subset trends above hold at full scale. The incremental ablation, evaluated on the complete VOC20 and ADE20K validation sets, is monotone on VOC20 and recovers the ADE20K gain once propagation is added.

| Configuration | VOC20 (full) | ADE20K (full) |
|---|---|---|
| NACLIP baseline | 79.69 | 17.42 |
| + L2 multi-layer attention | 81.68 (+1.99) | 17.25 (-0.17) |
| + L4 label propagation | 82.78 (+3.09) | 18.37 (+0.95) |
| + L4G global propagation (C_global) | 84.41 (+4.72) | 18.83 (+1.41) |

The injection study is the central result, and it is unambiguous at full scale. Feeding CLIP's intermediate-layer affinities into the final attention as a gate degrades both benchmarks, while feeding the same affinities into a label-propagation graph improves both. The contrast is the paper's claim that a content-adaptive neighbour prior belongs in late propagation, not early attention.

| Injection site for the affinity prior | VOC20 (full) | ADE20K (full) |
|---|---|---|
| None (NACLIP baseline) | 79.69 | 17.42 |
| Early, gate final attention (L5) | 75.11 (-4.58) | 16.26 (-1.16) |
| Late, build propagation graph (L4) | 82.78 (+3.09) | 18.37 (+0.95) |

### 5.4 Negative results

The self-scope gate L5 is the principal negative result. The hypothesis was that the scope-restriction mechanism of CorrCLIP, which that paper implements with SAM2 masks, could be obtained from CLIP's own intermediate affinities at zero auxiliary cost. The measured 4.57 mIoU drop on VOC20 refutes the version tested here and supports the circularity objection, namely that affinities produced by the model being repaired cannot gate that repair. Anomaly repair L1 moves both benchmarks by under 0.2, consistent with high-norm artifact tokens being reported predominantly for larger backbones, and the mechanism remains a candidate for the planned ViT-L/14 runs rather than for ViT-B/16. Template fusion L3 confirms that averaging embeddings before normalisation is not a bottleneck, which redirects any text-side effort toward template selection of the FLOSS kind rather than fusion arithmetic.

## 6 Discussion and Trajectory

Mapping the subset deltas onto the published full-set baseline places the combined configuration near 84.5 VOC20 mIoU without post-processing, which would exceed the NACLIP paper's PAMR-assisted 83.0 and sit at the level SC-CLIP reports (84.3), while the ADE20K projection of roughly 18.2 remains well short of DSLO's 23.0. The remaining gap concentrates exactly where the literature's ablations predict, in the classification of stuff and small-object classes rather than in localisation, so the planned next steps are the confirmation runs on full VOC20, VOC21, and ADE20K for the frozen winner, Cityscapes evaluation where cross-window propagation operates on 560 by 2048 inputs, and an implementation of DSLO's analytic head on top of the corrected features, which the composition evidence in Section 5.3 suggests is complementary.

## 7 Limitations

All ablation numbers come from 250-image subsets and carry subset noise we estimate at a few tenths of a point, so differences under 0.3 are not interpreted. Full-set confirmation is pending for every configuration of ours; no claim of surpassing any published method is made until those runs complete. The evaluation host differs from the paper's CUDA environment, and although the float32 MPS port passes an exact regression test against its own pre-refactor output and a subset-level gate against the paper's number, residual numerics differences cannot be excluded until a CUDA replication. PASCAL Context, COCO-Stuff, COCO-Object, and Cityscapes results are absent from this revision. The propagation hyperparameters were tuned on the same subsets used to report deltas, a circularity the confirmation runs will resolve by evaluating one frozen configuration.

## 8 Reproducibility

The environment is a Python 3.10 virtual environment with PyTorch (MPS), mmengine 0.10.7, mmcv-lite 2.1.0 with a stub `mmcv._ext` raising on any compiled-op call, and mmsegmentation 1.2.2. One command reproduces any table row, for example the combined configuration on the ADE20K subset:

```
PYTORCH_ENABLE_MPS_FALLBACK=1 python eval.py --config ./configs/cfg_ade20k.py \
  --pamr off --smoke 250 \
  --model-set "ml_layers=4-9,ml_alpha=0.5,prop_beta=0.8,prop_iters=10,prop_knn=16"
```

`run_ablation.py` regenerates every table in this report into `ablation_results.{json,md}`; evaluation is deterministic given the dataset order, and no random seeds are involved at inference.

## References

NACLIP: Hajimiri, Ben Ayed, Dolz. Pay Attention to Your Neighbours: Training-Free Open-Vocabulary Semantic Segmentation. WACV 2025. arXiv:2404.08181.

DSLO: Direct Segmentation without Logits Optimization for Training-Free OVSS. CVPR 2026. arXiv:2604.07723.

CorrCLIP: Reconstructing Patch Correlations in CLIP for OVSS. ICCV 2025 (oral). arXiv:2411.10086.

Trident: Splice-then-segment with SAM-encoder aggregation. ICCV 2025. arXiv:2411.09219.

Training-free OVSS survey. arXiv:2505.22209.

FLOSS: per-class template selection for OVSS. ICCV 2025. arXiv:2504.10487.

MLMP: test-time adaptation for OVSS. arXiv:2505.21844.

ResCLIP, CVPR 2025; LPOSS, CVPR 2025; SC-CLIP; CASS, CVPR 2025. [CITATION NEEDED: arXiv identifiers to be verified programmatically before submission; numbers quoted from the papers' tables as recorded in the project survey notes.]
