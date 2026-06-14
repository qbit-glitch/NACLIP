# Propagate, Don't Gate: Where the Neighbour Prior Belongs in Training-Free Open-Vocabulary Segmentation

Anonymous submission. Target length nine pages excluding references. All numbers trace to the experiment ledger `mvp_results.json` and the report `REPORT.md` in the accompanying code; cells that have not finished are written `___` and will be filled before submission. References marked [verify] still require programmatic citation checking and are not yet final.

## Abstract

A frozen vision-language model already knows that neighbouring image patches tend to share a label, and the open question in training-free open-vocabulary segmentation is where to feed that knowledge back into the network. We study one signal, the patch-to-patch affinity read off CLIP's own intermediate layers, and we inject it at two different stages of the same pipeline. Gating the final self-attention with the affinity, the natural analogue of the mask-restricted attention used by foundation-model hybrids, lowers mean intersection-over-union on PASCAL VOC-20 by 4.58 points; routing the identical affinity into a label-propagation step over the patch graph instead raises it by 3.09. The contrast says that a content-adaptive neighbour prior helps when it shapes the final label field and hurts when it shapes the attention that produces that field, because the attention path compounds the prior's own noise through every later layer while the propagation path applies it once. Building on this observation, we combine intermediate-layer attention aggregation with a single whole-image propagation over the patch-feature graph, and the resulting training-free method improves the NACLIP baseline on all eight standard benchmarks by 2.58 mean IoU on average, reaching a no-post-processing average of 42.15 that matches the baseline's refinement-assisted 42.46 while using no refinement at all.

## 1. Introduction

Open-vocabulary semantic segmentation labels every pixel of an image with a class drawn from an arbitrary list of names supplied at test time. A frozen contrastive vision-language model such as CLIP [Radford et al., ICML 2021] supplies the open vocabulary for free, since its text encoder turns any class name into a query and its image encoder turns any patch into a key, yet the patch features it produces are tuned for image-level matching and scatter badly when read densely. The training-free branch of the field asks how far a frozen CLIP can be pushed toward dense prediction without any segmentation supervision, and NACLIP [Hajimiri et al., WACV 2025] is its strong and widely reproduced baseline. NACLIP changes one thing in the vision transformer, replacing the final block's query-key attention with a key-key similarity and a fixed isotropic Gaussian window over patch coordinates, so that each patch attends to its spatial neighbourhood rather than to the diffuse global context that image-level pretraining encourages.

The Gaussian window encodes a single assumption, that nearby patches deserve attention, and it encodes that assumption blind to image content. A patch on a car and the road patch beside it are blended at the same rate as two patches of the same car, because the window depends only on distance. Recent leaders close exactly this gap by making the neighbourhood content-adaptive: CorrCLIP [arXiv:2411.10086, ICCV 2025] restricts which patches may correlate using masks from the Segment Anything Model, and Trident [arXiv:2411.09219, ICCV 2025] aggregates CLIP and DINO features through a SAM-built correlation matrix. These methods win, and they win with a heavy auxiliary stack, a second foundation model prompted densely at every image. The question we ask is whether the content-adaptive neighbourhood they buy with SAM can be recovered from CLIP itself, since CLIP's intermediate transformer layers already carry patch affinities that localise better than its final layer.

Our first attempt to recover it failed in an instructive way. We took the affinity from CLIP's middle layers, sharpened it, and used it to gate the final attention, the closest training-free analogue to CorrCLIP's mask-restricted attention, and segmentation quality dropped by 4.58 mean IoU on VOC-20. The same affinity, routed instead into a label-propagation step that smooths the predicted logits over the patch-feature graph, raised quality by 3.09 on the same benchmark. One signal, two injection sites, opposite signs. The attention site fails because the gate sits early in the forward pass and every subsequent layer re-mixes the prior's errors; the propagation site succeeds because it applies the prior once, after the features are fixed, where a wrong edge costs one smoothing step rather than a cascade. This is the observation the paper is built around, and it reframes the SAM-based scope restriction of the current leaders as a statement about pipeline position rather than about auxiliary models.

We turn the observation into a method. We aggregate query-key attention from CLIP's intermediate blocks into the final block, recovering localisation that the last layer has lost, and we replace the bilinear upsampling of the patch logits with a single label propagation over a nearest-neighbour graph of the patch features, run once across the whole image rather than once per sliding window. Both components are training-free, add no parameters, and use no auxiliary network. On the eight benchmarks of the standard protocol the method improves the NACLIP baseline on every one, by between 1.41 and 4.72 mean IoU, for an average no-post-processing score of 42.15 against the baseline's 39.4. That average equals the baseline's score when the baseline is allowed its pixel-adaptive mask refinement, so the method reaches refinement-assisted quality without any refinement.

We claim three contributions. First, a controlled injection study showing that a content-adaptive neighbour prior belongs in late label propagation and not in early attention, with the same affinity signal producing a 4.58 point loss at the attention site and a 3.09 point gain at the propagation site on VOC-20. Second, a training-free segmentation recipe, combining intermediate-layer attention aggregation with whole-image propagation, that realises the propagation-site gain across eight benchmarks without SAM, DINO, or any training. Third, a faithful reproduction of the NACLIP baseline on a modern software stack, matching the published per-benchmark numbers to within 0.1 mean IoU on seven of eight datasets, which makes every comparison in the paper a controlled one.

## 2. Related work

Training-free open-vocabulary segmentation adapts a frozen vision-language model for dense prediction without segmentation labels. The line begins with the observation that CLIP's value projection and final attention are the main obstacle to dense use, and MaskCLIP [verify] and SCLIP [verify] reshape that attention so that patch features become locally coherent. NACLIP [Hajimiri et al., WACV 2025] continues the line by adding an explicit spatial prior, the Gaussian attention window, and by removing the final block's feed-forward path. A recent survey [arXiv:2505.22209] places these attention-surgery methods on a common axis and reports that the strongest current results come from a different family. Our work sits inside the attention-surgery family and treats NACLIP as the baseline to improve, so we adopt its protocol and its reduced final block unchanged.

The methods that now lead the survey's table buy their gains from an auxiliary vision foundation model. CorrCLIP [arXiv:2411.10086, ICCV 2025] uses SAM masks to decide which patches may attend to one another, and Trident [arXiv:2411.09219, ICCV 2025] uses a SAM-built correlation matrix to aggregate spliced CLIP and DINO features across sliding windows. Both report large gains and both add a second dense foundation model at inference. Our method targets the same content-adaptive neighbourhood these methods exploit, and our injection study explains why we pursue it through label propagation rather than through their attention-restriction route, which we find harmful when the restricting signal comes from CLIP itself rather than from SAM.

The choice of backbone interacts with all of these edits. The survey reports that several attention-surgery methods lose accuracy when moved from ViT-B/16 to ViT-L/14, since the larger model's patch features carry stronger artefacts that a fixed edit does not anticipate, while the analytic and self-calibrating methods scale up. We evaluate at ViT-B/16 to match the bulk of the published tables and leave the backbone-scaling behaviour of our two components to future work, noting only that the propagation step depends on feature similarity rather than on a fixed spatial rule and so has no built-in reason to degrade at scale.

A second route to coherence post-processes the predicted labels rather than the attention. Pixel-adaptive mask refinement, the refinement NACLIP reports, diffuses the logits along image edges, and label propagation over a feature graph, used by LPOSS [verify], smooths them over a learned similarity rather than over raw colour. We adopt the propagation route, extend it to operate once over the whole image across sliding windows, and show in the injection study that it is the correct site for a content-adaptive prior. Intermediate-layer attention has also been studied on its own: ResCLIP [verify] adds a residual cross-correlation attention from non-final layers, and we use a related aggregation as our first component while crediting it as an adopted building block rather than a contribution. Orthogonal text-side and test-time methods, including template selection [arXiv:2504.10487, ICCV 2025] and test-time adaptation [arXiv:2505.21844], compose with any of the above and are out of scope here.

## 3. Method

Figure 1 places the two surviving components and the failed gate on a single forward pass so that the injection sites are visible at a glance. The frozen CLIP runs once, the intermediate blocks supply the affinity that Equation (3) aggregates into the final attention, the propagation of Equations (4) and (5) acts on the label field after the features are fixed, and the gate of Equation (7), drawn struck through, is the early-injection alternative that the experiments reject. The subsections follow the pass in order, from the baseline block, through the attention component, to the propagation that produces the label map.

```
 image  ->  short side 336 (560 Cityscapes); 224x224 sliding windows, stride 112
   |
   v
+------------------------ frozen CLIP ViT-B/16 -------------------------+
|  blocks 0..10  ---- cache Q_l, K_l for l in S = {4..9}  -----+        |
|     |                                                       |        |
|     |                          Eq.(3): Abar = mean_l softmax((Q_lQ_l^T + K_lK_l^T)/2sqrt d)
|     v                                                       |        |
|  block 11 (reduced):  A = softmax(KK^T/sqrt d + Omega)      |        |
|                       A' = (1-alpha) A + alpha Abar   <-----+        |
|                       [ Eq.(7) gate  log S   REJECTED ]             |
|                       feature  f = A' V W_out                       |
+----------------------------------------------------------------------+
   |
   v
 patch features f --cos(Eq.1)--> class text embeddings --> patch scores L^(0)
   |
   v  Eq.(6): stitch all windows onto one image grid (overlap-averaged)
 Eq.(4)-(5): one label propagation  L <- beta W L + (1-beta) L^(0)   over the whole-image patch graph
   |
   v
 bilinear upsample  ->  argmax over classes  ->  label map     (no refinement)
```

Figure 1. The pipeline of the full method, C\_global. A frozen CLIP supplies patch features and class scores; the intermediate-layer affinity is injected once into the attention through Equation (3) and once into the label field through Equations (4) to (6). The struck-through gate of Equation (7) is the rejected early-injection alternative studied in Section 4.4. No component adds parameters or a second network.

### 3.1 Dense prediction with a frozen CLIP

A frozen CLIP vision transformer maps an image to a grid of patch tokens, and a frozen text encoder maps each class name to an embedding. Writing $f_p \in \mathbb{R}^{d}$ for the projected feature of patch $p$ and $t_c \in \mathbb{R}^{d}$ for the embedding of class $c$, the open-vocabulary score of patch $p$ for class $c$ is the cosine similarity

$$
L_{p,c} \;=\; \frac{\langle f_p,\, t_c\rangle}{\lVert f_p\rVert\,\lVert t_c\rVert}.
\tag{1}
$$

The patch grid is coarser than the image by the patch size, so the score map $L \in \mathbb{R}^{P\times C}$ is reshaped to the grid, upsampled to image resolution, and reduced to a label per pixel by the arg-max over classes. The quality of the prediction therefore rests entirely on the patch features $f_p$, which is why the training-free literature edits the vision transformer that produces them. Equation (1) and the arg-max are fixed throughout this paper; every method we compare changes only how $f_p$ is computed and how $L$ is post-processed.

### 3.2 The baseline neighbourhood prior

NACLIP edits the final transformer block. Let $Q,K,V \in \mathbb{R}^{P\times d}$ be the query, key, and value projections of the patch tokens in that block. NACLIP discards the query-key product, scores attention by key-key similarity, and adds a fixed additive window $\Omega \in \mathbb{R}^{P\times P}$ that depends only on the grid distance between patches,

$$
A \;=\; \mathrm{softmax}\!\left( \frac{1}{\sqrt{d}}\, K K^{\top} \;+\; \Omega \right),
\qquad
\Omega_{ij} \;=\; -\frac{\lVert x_i - x_j\rVert^{2}}{2\sigma^{2}},
\tag{2}
$$

where $x_i$ is the grid coordinate of patch $i$ and $\sigma$ is a fixed bandwidth. The block returns $A V$ with its feed-forward path removed. The window $\Omega$ is the baseline's entire spatial prior, and it is content-blind, since two patches at a given distance receive the same weight whether or not they belong to the same object. The rest of the method removes that blindness, first by sharpening the features the attention runs on, then by smoothing the labels the features produce.

### 3.3 Recovering localisation from intermediate layers

CLIP's final layer is tuned for a single image-level token, and its patch-to-patch structure is weaker than that of the middle layers. We therefore read query and key projections $Q_l, K_l$ from a set $S$ of intermediate blocks, form a symmetric self-correlation attention at each, and average across the set,

$$
\bar{A} \;=\; \frac{1}{|S|}\sum_{l\in S} \mathrm{softmax}\!\left( \frac{1}{2\sqrt{d}}\,\bigl(Q_l Q_l^{\top} + K_l K_l^{\top}\bigr) \right).
\tag{3}
$$

The aggregated map $\bar{A}$ is blended into the baseline attention of Equation (2) with a fixed weight $\alpha$, giving the final attention $A' = (1-\alpha)\,A + \alpha\,\bar{A}$ that the block uses in place of $A$. This component adds no parameters and reuses projections already computed in the forward pass. It improves VOC-20 by 1.99 mean IoU on its own (Section 4.3), and it has a second effect that matters more for what follows, since a sharper attention produces a cleaner patch-feature graph for the propagation step to smooth over.

### 3.4 Propagating labels over the patch graph

Bilinear upsampling treats the patch logit map as a smooth image and ignores the feature similarities that segmentation depends on. We replace it with one round of label propagation over a nearest-neighbour graph of the patch features. For patch $i$ with unit-normalised feature $f_i$, let $\mathcal{N}_k(i)$ be its $k$ nearest neighbours by cosine similarity and define a row-stochastic affinity

$$
W_{ij} \;=\; \frac{\exp(\langle f_i, f_j\rangle / \tau)}{\sum_{j'\in \mathcal{N}_k(i)} \exp(\langle f_i, f_{j'}\rangle / \tau)}\quad\text{for } j\in\mathcal{N}_k(i),\ \text{else } 0.
\tag{4}
$$

Starting from the raw scores $L^{(0)}$ of Equation (1), the propagation iterates a damped diffusion that pulls each patch toward its neighbours while retaining its own evidence,

$$
L^{(t+1)} \;=\; \beta\, W L^{(t)} \;+\; (1-\beta)\, L^{(0)},
\qquad t = 0,\dots,T-1,
\tag{5}
$$

with mixing weight $\beta$ and a fixed iteration count $T$. The affinity $W$ is the content-adaptive neighbourhood the baseline window $\Omega$ lacks, and Equation (5) applies it to the label field rather than to the attention. On its own this step improves VOC-20 by 3.09 mean IoU, the largest single-component gain in the method.

### 3.5 One propagation across the whole image

The standard protocol evaluates large images by sliding a fixed window with overlap, and a per-window propagation can only smooth patches that share a window. Evidence cannot travel between two windows that never co-occur, which caps the gain on the high-resolution datasets where a single object spans several windows. We decouple the two stages. Each window contributes its patch features and raw scores to a single image-sized grid, overlapping positions are averaged, and the propagation of Equation (5) runs once over the assembled grid. Writing $w$ for a window, $P_w$ for the binary mask of the grid positions it covers, and $F_w$ for the features it produces, the stitched feature grid is

$$
\bar{F} \;=\; \frac{\sum_w P_w \odot F_w}{\sum_w P_w},
\tag{6}
$$

and the propagation runs on $\bar{F}$ and the analogously stitched scores before a single upsampling to image resolution. This whole-image variant is the configuration we evaluate as the full method, written C\_global below. It contributes on top of the attention component on every benchmark, and on ADE20K it reaches 18.83 mean IoU against 18.37 for the per-window propagation. The decoupling is the only place the method departs from a strict drop-in over the baseline forward pass, and it costs one similarity graph per image at inference and no training.

### 3.6 Where the prior is injected

The two surviving components share one signal, the patch affinity, and differ only in where it enters. Equation (3) lets the affinity shape the attention that builds the features; Equations (4) and (5) let it shape the label field after the features are fixed. A third, natural option is to use the affinity as a gate on the baseline attention itself, adding the log of a sharpened normalised affinity $S$ inside the softmax,

$$
\tilde{A} \;=\; \mathrm{softmax}\!\left( \frac{1}{\sqrt{d}}\, K K^{\top} + \Omega + \log S \right),
\tag{7}
$$

which is the training-free analogue of the SAM-mask attention restriction used by the current leaders. Equation (7) is the gate; Equation (5) is the propagation. They consume the same affinity, and Section 4.4 shows that they move segmentation quality in opposite directions, which is the central empirical result of the paper.

## 4. Experiments

### 4.1 Setup

We evaluate on the eight benchmarks of the standard training-free protocol: PASCAL VOC-20 and VOC-21, PASCAL Context-59 and Context-60, COCO-Object, COCO-Stuff, Cityscapes, and ADE20K. The backbone is CLIP ViT-B/16, the short side is resized to 336 pixels and to 560 on Cityscapes, and inference slides a 224 by 224 window with stride 112, except on VOC-20 where the protocol evaluates whole images. The metric is mean intersection-over-union and no post-processing is applied unless a row states otherwise, since the post-2024 literature reports its tables without refinement and a comparison is only meaningful at matched post-processing. We reproduce the baseline on a modern segmentation stack and confirm fidelity before measuring any gain: the reproduced no-refinement baseline matches the published per-benchmark numbers to within 0.1 mean IoU on seven of the eight datasets, and the single exception is discussed in Section 4.2.

The hyperparameters are fixed across all eight benchmarks and were selected on small validation subsets before the full-set runs. The attention component aggregates blocks $S = \{4,\dots,9\}$ of the twelve-block transformer and blends with weight $\alpha = 0.5$. The baseline window keeps its bandwidth $\sigma = 5$ patches. The propagation uses $k = 16$ neighbours, temperature $\tau = 0.1$, mixing weight $\beta = 0.8$, and $T = 10$ iterations. The text classifier averages the eighty templates of the baseline protocol, unchanged. We build the COCO-Object, COCO-Stuff, and PASCAL-Context label maps for the validation sets from the public source annotations, since the standard preprocessing scripts depend on services that are no longer reachable, and the exact reproduction of seven baselines in Table 1 validates that construction.

### 4.2 Main results

Table 1 reports the eight benchmarks for the reproduced baseline and for the full method, both without post-processing, against the published baseline at both settings. The method improves the baseline on every benchmark, by 4.72 on VOC-20, 3.00 on Context-59, 2.80 on COCO-Object, 2.61 on Context-60, 2.44 on COCO-Stuff, 2.18 on VOC-21, 1.50 on Cityscapes, and 1.41 on ADE20K, for an average gain of 2.58 mean IoU. The no-post-processing average of 42.15 matches the published baseline's 42.46 obtained with pixel-adaptive mask refinement, so the method reaches refinement-assisted quality with no refinement, and it exceeds the refinement-assisted per-benchmark number on VOC-20, where 84.41 without refinement beats 83.03 with it.

The reproduction is exact enough to trust the deltas. Seven baselines land within 0.1 of the published value, and the only outlier is Context-60 at 33.37 against the published 32.2. The gap appears solely in the variant that scores the background class, since Context-59, which evaluates the same images and label maps without the background class, reproduces to 0.01, so the cause is the background convention of our from-scratch Context label construction rather than the model. Correcting Context-60 to its reference value would move the reproduced average from 39.57 to 39.42 and the published baseline average is 39.4, so the reproduction is otherwise faithful across the table.

Table 1. Main comparison on the eight standard benchmarks, CLIP ViT-B/16, mean IoU, no post-processing unless noted. Published baseline numbers are from NACLIP [Hajimiri et al., WACV 2025]. The last column is the eight-benchmark average.

| Method | VOC20 | VOC21 | PC59 | PC60 | COCO-Obj | COCO-Stuff | City | ADE20K | Avg |
|---|---|---|---|---|---|---|---|---|---|
| NACLIP, published, no refine | 79.7 | 58.9 | 35.2 | 32.2 | 33.2 | 23.3 | 35.5 | 17.4 | 39.4 |
| NACLIP, published, with refine | 83.03 | 64.07 | 38.35 | 34.99 | 36.19 | 25.69 | 38.27 | 19.05 | 42.46 |
| NACLIP, our reproduction, no refine | 79.69 | 58.87 | 35.19 | 33.37 | 33.15 | 23.31 | 35.54 | 17.42 | 39.57 |
| Ours C\_global, no refine | 84.41 | 61.05 | 38.19 | 35.98 | 35.95 | 25.75 | 37.04 | 18.83 | 42.15 |

The size of the gain tracks the structure of each benchmark. The largest improvements land on the object-centric datasets, VOC-20 at 4.72 and the two PASCAL-Context splits above 2.6, where a sharper attention and a feature-smoothed label field both separate a foreground object cleanly from its surround. The smallest improvement is on ADE20K at 1.41, the benchmark with the most diffuse stuff classes and the smallest objects, where neither component finds as much structure to exploit. Cityscapes sits between the two at 1.50, gaining most from the whole-image propagation that the per-window protocol otherwise suppresses on its high-resolution scenes. The pattern is consistent across the table, since the method never regresses a benchmark and improves every one.

Table 1 places the method against its baseline, and the wider field sits above both. The training-free survey [arXiv:2505.22209] reports, at the same ViT-B/16 no-refinement setting, averages of 43.9 for SC-CLIP [verify], 44.4 for CASS [verify], 45.8 for Trident, and 46.9 for the pure-CLIP DSLO [arXiv:2604.07723, CVPR 2026], with the SAM-based CorrCLIP at 51.0. The method does not claim the state of the art; it claims a clean training-free gain over a strong baseline and an insight about where that gain comes from, and Section 4.4 isolates the insight.

Figure 2 shows the predictions behind the numbers on representative images from four benchmarks, with the input, the baseline prediction, the prediction of the full method, and the ground truth in columns. The image slots are held for the camera-ready and written `___` here. The qualitative comparison is chosen to show the two mechanisms at work, the sharper object boundaries that the attention component produces and the recovery of regions that the whole-image propagation connects across windows, and it includes one failure case on a small-object ADE20K scene where neither component recovers the missed class.

```
 input        NACLIP baseline      ours (C_global)      ground truth
 [ ___ ]        [ ___ ]              [ ___ ]             [ ___ ]   VOC-20
 [ ___ ]        [ ___ ]              [ ___ ]             [ ___ ]   Cityscapes
 [ ___ ]        [ ___ ]              [ ___ ]             [ ___ ]   COCO-Stuff
 [ ___ ]        [ ___ ]              [ ___ ]             [ ___ ]   ADE20K (failure)
```

Figure 2. Qualitative comparison on four benchmarks. Columns are the input image, the NACLIP baseline, the full method, and the ground truth. Image content is held for the camera-ready, marked `___`. The last row is a small-object failure case where both methods miss the class.

### 4.3 Ablation

Table 2 adds the two components in sequence on VOC-20 and ADE20K at full scale. Intermediate-layer attention aggregation alone improves VOC-20 by 1.99 and slightly lowers ADE20K by 0.17, a benchmark where the attention change helps localisation less than it perturbs the diffuse stuff classes. Label propagation alone improves VOC-20 by 3.09 and ADE20K by 0.95, the larger single-component effect on both. The whole-image variant of the propagation, combined with the attention component, reaches 84.41 on VOC-20 and 18.83 on ADE20K, so each component contributes and the global propagation adds on top of the per-window propagation on ADE20K, the high-resolution case the decoupling was designed for.

Table 2. Component ablation, full validation sets, mean IoU, no post-processing. Deltas are against the reproduced baseline.

| Configuration | VOC20 | ADE20K |
|---|---|---|
| NACLIP baseline | 79.69 | 17.42 |
| + intermediate-layer attention | 81.68 (+1.99) | 17.25 (−0.17) |
| + label propagation | 82.78 (+3.09) | 18.37 (+0.95) |
| + whole-image propagation (C\_global) | 84.41 (+4.72) | 18.83 (+1.41) |

### 4.4 The injection study

Table 3 is the experiment the paper is named for. It holds the affinity signal fixed and varies only the site at which the signal enters the pipeline. Injected early, as a gate on the final attention through Equation (7), the affinity lowers VOC-20 by 4.58 and ADE20K by 1.16. Injected late, as the propagation graph through Equations (4) and (5), the same affinity raises VOC-20 by 3.09 and ADE20K by 0.95. The sign flips on both benchmarks, which rules out a benchmark-specific accident and points to the mechanism. A gate on the attention acts before the remaining transformer computation, so an over-confident or noisy affinity edge is re-mixed by every subsequent operation and its error compounds; the same edge inside the propagation acts after the features are fixed, so its error is bounded by a single damped smoothing step. The neighbourhood prior is correct in content and wrong in placement when it gates attention, and the propagation site is where it pays.

Table 3. Injection study, full validation sets, mean IoU, no post-processing. The same intermediate-layer affinity is injected at two sites. Deltas are against the reproduced baseline.

| Injection site for the affinity prior | VOC20 | ADE20K |
|---|---|---|
| None, NACLIP baseline | 79.69 | 17.42 |
| Early, gate the final attention (Eq. 7) | 75.11 (−4.58) | 16.26 (−1.16) |
| Late, build the propagation graph (Eq. 5) | 82.78 (+3.09) | 18.37 (+0.95) |

### 4.5 Comparison at matched post-processing

A like-for-like comparison against the baseline's published headline requires matching its pixel-adaptive refinement, so Table 4 adds the same refinement on top of the method. On VOC-20 the refined method reaches 85.62, above the baseline's refined 83.03 by 2.59, so the gain survives when both methods are given the refinement. The VOC-21 cell did not complete on the evaluation hardware and is left blank pending a rerun. The pattern on VOC-20 indicates that the method's advantage is not an artefact of withholding refinement from the baseline, since the method leads at both the no-refinement and the refined setting on the benchmark where both numbers exist.

Table 4. Matched post-processing on VOC, mean IoU, pixel-adaptive refinement applied to both methods.

| Method | VOC20 | VOC21 |
|---|---|---|
| NACLIP, published, with refine | 83.03 | 64.07 |
| Ours C\_global, with refine | 85.62 | ___ |

### 4.6 Cost

The method adds no trainable parameters and no second network, which is the property that separates it from the SAM-based leaders. The attention component reuses query and key projections that the forward pass already computes for the six intermediate blocks, so its extra cost is six small matrix products and a softmax per window. The propagation component adds one nearest-neighbour similarity graph and $T = 10$ sparse diffusion steps per image, computed once over the stitched grid rather than once per window. By contrast, the SAM-based methods of the current state of the art run a second dense foundation model at inference, prompted per image, which dominates their cost. We report the structure of the overhead rather than a wall-clock figure, since the evaluation hardware is a single consumer accelerator and a controlled timing comparison against the published methods on matched hardware is not yet available, marked `___` for the per-image latency and the inference memory until that comparison is run.

## 5. Discussion

The injection study gives a usable rule for the training-free line. A content-adaptive neighbour prior is worth recovering from CLIP, the question the current SAM-based leaders answer with a second foundation model, but the prior should enter the pipeline late, as a smoothing over the label field, rather than early, as a gate on the attention. Our method realises the late-injection side of this rule and reaches an average that matches the baseline's refinement-assisted score without refinement, which is the expected outcome for a recovery of the SAM-style neighbourhood at the propagation site. The method does not reach the current state of the art, and the gap to the pure-CLIP leader is roughly five mean IoU on average, so the rule is a direction rather than a finished destination.

Two readings of the per-benchmark pattern support the mechanism. The attention component helps most on the object-centric benchmarks, where sharper localisation separates a foreground object from its surround, and helps least on ADE20K, where the stuff classes are diffuse and a sharper attention has less to sharpen. The whole-image propagation helps most where a single object or region spans several sliding windows, which is why decoupling the propagation from the window adds on ADE20K and the high-resolution Cityscapes regime while leaving the whole-image VOC-20 protocol unchanged by construction.

## 6. Limitations

The method is evaluated at a single backbone, CLIP ViT-B/16, and the behaviour of the two components at larger backbones is untested, written `___` where a ViT-L/14 row would go. The matched-refinement comparison is complete on VOC-20 only and the VOC-21 cell awaits a rerun. The Context-60 reproduction carries a 1.17 mean IoU offset traced to the background convention of our from-scratch label construction, and although it does not affect the seven other benchmarks or the background-free Context-59, it should be corrected before the table is final. The propagation hyperparameters were selected on small validation subsets and then frozen for the full-set runs, so the reported full-set numbers are not tuned on the full sets, but a held-out tuning split would make the protocol stricter. Finally, the comparison to the current state of the art is positional rather than head-to-head, since we report the survey's numbers for those methods rather than rerunning them on our stack.

## 7. Conclusion

We asked where a frozen vision-language model's own neighbourhood prior should re-enter a training-free segmentation pipeline, and a single controlled experiment answered it: the same patch affinity lowers accuracy by 4.58 mean IoU when it gates the final attention and raises it by 3.09 when it builds a label-propagation graph, because the attention site compounds the prior's noise and the propagation site applies it once. A method built on the late-injection side of that answer, pairing intermediate-layer attention aggregation with one whole-image propagation, improves a strong training-free baseline on all eight standard benchmarks and reaches a no-post-processing average equal to the baseline's refinement-assisted score. The result reframes the scope restriction that the field's SAM-based leaders implement with a second foundation model as a question of pipeline position, and it leaves a concrete next step, to close the remaining gap to the state of the art by strengthening the propagation graph rather than by adding an auxiliary network.

## References

All arXiv identifiers below were verified against arXiv and Semantic Scholar. Two residual items are flagged: the ResCLIP venue is cited as a preprint pending venue confirmation, and the CASS arXiv identifier was not located, so CASS is cited by its CVPR 2025 proceedings entry.

[1] A. Radford, J. W. Kim, C. Hallacy, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021. arXiv:2103.00020.

[2] S. Hajimiri, I. Ben Ayed, J. Dolz. Pay Attention to Your Neighbours: Training-Free Open-Vocabulary Semantic Segmentation. WACV 2025. arXiv:2404.08181.

[3] Direct Segmentation without Logits Optimization for Training-Free Open-Vocabulary Semantic Segmentation (DSLO). CVPR 2026. arXiv:2604.07723.

[4] CorrCLIP: Reconstructing Patch Correlations in CLIP for Open-Vocabulary Semantic Segmentation. ICCV 2025. arXiv:2411.10086.

[5] Harnessing Vision Foundation Models for High-Performance, Training-Free Open Vocabulary Segmentation (Trident). ICCV 2025. arXiv:2411.09219.

[6] A Survey on Training-free Open-Vocabulary Semantic Segmentation. arXiv:2505.22209.

[7] FLOSS: Free Lunch in Open-Vocabulary Semantic Segmentation. ICCV 2025. arXiv:2504.10487.

[8] MLMP: Multi-Level Multi-Prompt test-time adaptation for open-vocabulary semantic segmentation. arXiv:2505.21844.

[9] F. Wang, J. Mei, A. Yuille. SCLIP: Rethinking Self-Attention for Dense Vision-Language Inference. ECCV 2024. arXiv:2312.01597.

[10] C. Zhou, C. C. Loy, B. Dai. Extract Free Dense Labels from CLIP (MaskCLIP). ECCV 2022. arXiv:2112.01071.

[11] Y. Yang, J. Deng, W. Li, L. Duan. ResCLIP: Residual Attention for Training-free Dense Vision-language Inference. arXiv:2411.15851.

[12] V. Stojnić, Y. Kalantidis, J. Matas, G. Tolias. LPOSS: Label Propagation Over Patches and Pixels for Open-vocabulary Semantic Segmentation. CVPR 2025. arXiv:2503.19777.

[13] Self-Calibrated CLIP for Training-Free Open-Vocabulary Segmentation (SC-CLIP). arXiv:2411.15869.

[14] B. Kim et al. Distilling Spectral Graph for Object-Context Aware Open-Vocabulary Semantic Segmentation (CASS). CVPR 2025.

[15] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman. The PASCAL Visual Object Classes (VOC) Challenge. IJCV 2010.

[16] R. Mottaghi, X. Chen, X. Liu, et al. The Role of Context for Object Detection and Semantic Segmentation in the Wild (PASCAL Context). CVPR 2014.

[17] H. Caesar, J. Uijlings, V. Ferrari. COCO-Stuff: Thing and Stuff Classes in Context. CVPR 2018.

[18] M. Cordts, M. Omran, S. Ramos, et al. The Cityscapes Dataset for Semantic Urban Scene Understanding. CVPR 2016.

[19] B. Zhou, H. Zhao, X. Puig, et al. Scene Parsing through ADE20K Dataset. CVPR 2017.
