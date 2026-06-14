# Publication Plan: From NACLIP-Improvement to a Paper-Worthy Contribution

Status date: 2026-06-13. Owner: project. Companion files: `REPORT.md` (current results), `ablation_results.json` (raw numbers), `task_plan.md` (execution log).

This document answers three questions. What is missing between the current result and a publishable paper. How many experiments and ablations a full submission requires. How to transition the current methodology into a defensible novel contribution.

---

## 1. Where we stand today (grounded)

Confirmed, ViT-B/16, no post-processing, mIoU, against the reproduced baseline:

| Benchmark | NACLIP no-PAMR (paper) | NACLIP +PAMR (paper) | Our repro | C_global (ours) | Δ vs repro |
|---|---|---|---|---|---|
| VOC20 | 79.7 | 83.03 | 79.69 | 84.41 | +4.72 |
| VOC21 | 58.9 | 64.07 | 58.87 | 61.05 | +2.18 |
| ADE20K (1000/2000) | 17.4 | 19.05 | 17.57 | 18.90 | +1.33 |

The reproduction is exact (within 0.03), so the deltas are trustworthy. C_global is NACLIP plus two flag-gated additions, mid-layer attention aggregation (blocks 4-9, blend 0.5) and one label propagation over the whole-image patch-feature graph (beta 0.8, 10 iterations, 16 neighbours).

What this is worth. A verified, training-free, parameter-free improvement over NACLIP on the apples-to-apples no-PAMR comparison. What it is not yet. A novel contribution that beats the current state of the art.

---

## 2. The three blockers to publishability (the honest gap)

### Blocker 1 — The baseline is stale, so beating it is not a contribution
NACLIP is WACV 2025. By mid-2026 the training-free OVSS field has moved far past it: SC-CLIP 43.9, CASS 44.4, Trident 45.8, DSLO 46.9 (pure CLIP), CorrCLIP 51.0 (with SAM), all average mIoU over the 8 benchmarks without post-processing, versus NACLIP's 39.4. Our C_global projects to roughly 42-43 average. That beats NACLIP but loses to every 2025 method. A reviewer will ask why we benchmark against NACLIP alone. We currently have no answer.

### Blocker 2 — The winning ingredients are already-published 2025 ideas
Mid-layer attention aggregation is the core of ResCLIP (CVPR 2025). Label propagation with decoupled full-image graphs is the core of LPOSS (CVPR 2025). C_global competently re-combines two existing techniques. The one idea that was ours, self-scoped attention without SAM (L5), failed at minus 4.57 mIoU. We have no working novel mechanism today. This is the central gap.

### Blocker 3 — Coverage is incomplete
Three of eight benchmarks, single backbone, no COCO, no PASCAL-Context, Cityscapes pending, no efficiency table, no boundary metric, no qualitative analysis, no comparison to the 2025 SOTA in our own table. Necessary but not sufficient, and the cheapest of the three to close.

---

## 3. The contribution thesis (how to become novel)

The transition from "re-combination" to "contribution" hinges on a scientific insight we can already evidence. Among four candidate narratives, the recommended one is built from our own data.

### 3.1 Recommended primary thesis — Self-Scoped Propagation (SSP)

The observation that earns the paper. We injected the same affinity signal into two different stages and got opposite results. Gating the final attention by intermediate-layer affinities (L5) hurt by 4.57 mIoU on VOC20. Propagating labels over a graph built from the same affinities (L4G) helped by up to 5 mIoU. Same signal, opposite outcome.

The thesis. The place to inject a content-adaptive neighbour prior is late label propagation, not early attention. Attention gating amplifies CLIP's own affinity noise because every downstream layer compounds it; propagation applies the prior once, at the end, where errors do not compound. This reframes CorrCLIP's lesson, which used SAM to fix attention scope, as a statement about where in the pipeline the scope belongs, and it removes the SAM dependency.

The mechanism we build. A content-adaptive, multi-scale propagation graph that subsumes and replaces both PAMR and naive kNN propagation. Concretely: combine feature-space affinity with spatial locality in the edge weights, build the graph at multiple window scales (224 and 112, following the LPOSS ensemble finding), and make the graph the single object that carries the neighbour prior. The headline ablation is the injection study, attention-gating versus propagation-gating versus both, which turns our negative result into the paper's most informative figure.

Why this is defensible. It is novel (no published method frames the attention-versus-propagation injection question), it is NACLIP-aligned (pay attention to your neighbours becomes propagate to the neighbours that belong to you), it is grounded in evidence we already hold, and it is training-free, which keeps the method in NACLIP's category rather than competing with trained systems.

Risk. The improved mechanism may not reach 46.9 by itself. Mitigation is the secondary thesis below, which stacks.

### 3.2 Secondary thesis — analytic decoding on cleaned features

DSLO reaches 46.9 with an analytic solution to the visual-text logit distribution discrepancy and no auxiliary model. Our composition evidence (C_L2L4 was 96 percent additive on VOC20 and superadditive on ADE20K) predicts that a cleaner feature graph improves any downstream decoder. The secondary contribution is to show the analytic head and the self-scoped propagation are complementary, and that the combination reaches or exceeds the pure-CLIP state of the art. This is lower-novelty on its own but converts SSP from "competitive" to "SOTA-level," which is what main-conference acceptance needs.

### 3.3 High-risk upside — working self-scoped attention
If a soft additive, denoised, or propagation-derived version of L5 can be made to help rather than hurt, that is a second novel mechanism. Treat as optional upside, not a dependency, because we already have one failure on record.

### 3.4 Rejected framings
Beating NACLIP alone (stale, see Blocker 1). A pure synthesis or survey paper (low novelty for a main venue, viable only as a workshop fallback). A trained variant (leaves the training-free category where our advantages live).

---

## 4. Experiment and ablation budget for a full submission

Training-free OVSS papers (NACLIP, SCLIP, ClearCLIP, ProxyCLIP, ResCLIP, LPOSS, SC-CLIP, CorrCLIP) converge on a standard evidence set. The counts below assume the SSP thesis. One full eval means one method on one benchmark validation set.

### 4.1 Required tables and the runs they cost

| # | Table or figure | What it must show | Configs | Benchmarks | Full evals |
|---|---|---|---|---|---|
| T1 | Main comparison | Our method vs 12-15 published methods, ViT-B/16, no post-processing | 1 ours (+ cite others) | 8 | 8 |
| T2 | Post-processing variant | Our method + PAMR, for headline parity | 1 | 8 | 8 |
| T3 | Backbone generalization | ViT-L/14 and one of ViT-H/14 or OpenCLIP; scale-robustness | 2 | 8 | 16 |
| T4 | Component ablation | Incremental add of each module to NACLIP | 7 | 8 (or 4 repr.) | 56 (or 28) |
| T5 | Injection study (hero) | Attention-gate vs propagation-gate vs both | 5 | 4 repr. | 20 |
| T6 | Graph-design ablation | Affinity-only vs spatial-only vs combined, single vs multi-scale | 6 | 4 repr. | 24 |
| T7 | Hyperparameter sensitivity | beta, iterations, k, layer range, blend alpha, scales | ~6 params | 1-2 each | ~60 cheap subset runs |
| T8 | Boundary quality | Boundary IoU vs NACLIP, ProxyCLIP, LPOSS | recompute on saved preds | 8 | metric only |
| T9 | Efficiency | FLOPs, params, FPS, peak memory vs 3-4 baselines | timing | 2-3 | measurement only |
| F1 | Qualitative | Predictions vs NACLIP, including failure cases | ~8-12 images | mixed | negligible |
| F2 | Sensitivity plots | From T7 | from T7 | — | — |

Counted total of full-set evaluation runs: roughly 8 + 8 + 16 + 28 + 20 + 24 = 124 full evals if ablations use a 4-benchmark representative subset, or about 170 if every ablation uses all 8. Add about 60 cheap subset runs for T7 sweeps. Plan for 130 to 230 evaluation runs end to end, the spread depending on subset choices and how many backbones T3 covers.

### 4.2 What is NOT needed
Inference is deterministic, so no seeds or error bars on mIoU; state determinism instead. No training curves, no dataset construction. Trained-method comparisons (CAT-Seg, SED, SAN) appear only as an upper-bound reference row, not as competition.

### 4.3 Compute reality
On the current Apple-silicon MPS host a full ADE20K run is about 75 minutes and Cityscapes is several hours. At 130-plus full evals this is roughly two to four weeks of continuous wall-clock. Strong recommendation: move evaluation to a single CUDA GPU (one A6000 or 4090 class card), where the same suite is days, not weeks, and where T3 large-backbone runs become feasible. This is the single highest-leverage logistical change.

---

## 5. Phased execution plan with go/no-go gates

### Phase 0 — Finish the current evidence floor (in progress, ~1 day)
Complete the running remaining stage (ADE full, Cityscapes), add COCO-Object and COCO-Stuff via `datasets/cvt_coco_object.py` plus the COCO-Stuff annotations, and obtain PASCAL-Context 59 and 60 annotations. Deliverable: the full 8-benchmark T1 row for C_global and the reproduced baseline. Gate G0: the 8-benchmark average is computed and the per-benchmark reproduction matches the paper within about 0.3 mIoU.

### Phase 1 — Build the SSP mechanism (~1-2 weeks)
Implement the content-adaptive multi-scale propagation graph (Section 3.1). Run the injection study T5 and the graph-design ablation T6 on the 4-benchmark representative subset (VOC20, ADE20K, Cityscapes, COCO-Stuff). Gate G1: SSP beats plain L4G by at least 1 mIoU average on the subset, and the injection study shows a clean, explainable attention-versus-propagation contrast. If G1 fails, fall back to the workshop framing in Section 7.

### Phase 2 — Reach competitive numbers (~1-2 weeks)
Implement the analytic decoding head (Section 3.2) on the cleaned features and measure complementarity. Run T3 backbone scaling. Gate G2: the full method reaches at least 45 average mIoU on ViT-B/16, within striking distance of DSLO 46.9, and does not collapse at ViT-L/14. If G2 lands above 46.9, target a main venue; if it lands 43-46, target a strong-but-honest main submission with the injection insight as the carry, or a top workshop.

### Phase 3 — Complete the evidence set (~1-2 weeks)
Run T2, T4 at full coverage, T7 sweeps, T8 boundary IoU, T9 efficiency, and produce F1 qualitatives. Freeze all hyperparameters before the full-set T1/T4 runs to avoid the tuning-on-test circularity noted in REPORT.md limitations. Gate G3: every table is complete with no blanks and every number traces to a logged run.

### Phase 4 — Write and self-review (~1-2 weeks)
Draft with `ml-paper-writing`, enforce prose with `paper-prose-style`, verify every citation with `citation-verification`, run `paper-self-review`. Target venue decided at G2. Realistic calendar venues from now: WACV (round), CVPR, ICCV, or a CVPR/ICCV workshop as the fallback.

Total critical path: about 5 to 8 weeks of focused work, dominated by Phases 1 and 2, contingent on G1 and G2.

---

## 6. How the methodology transitions into contributions

The mapping from current code to paper claims:

The current L4G global propagation becomes the experimental seed for SSP, not the contribution itself. Its value in the paper is that it already works and that its contrast with the failed L5 motivates the thesis.

The failed L5 self-scoped attention becomes the paper's motivating negative result. Papers rarely report a clean same-signal opposite-outcome contrast; it is genuinely informative and it sets up the injection study T5.

The mid-layer attention aggregation L2 is presented as an adopted, credited building block from ResCLIP, used as the feature-cleaning front end, not claimed as novel. Honest crediting here protects against the strongest reviewer objection.

The new content-adaptive multi-scale propagation graph is the first claimed contribution.

The injection principle, that the neighbour prior belongs in late propagation rather than early attention, is the second and more durable contribution, because it is an insight others can reuse.

The analytic-head complementarity result is the third contribution and the SOTA-reaching component.

A reader should be able to state the contribution in one sentence after the introduction: a training-free method that injects a content-adaptive neighbour prior at the propagation stage rather than the attention stage, motivated by a controlled negative result, reaching pure-CLIP state-of-the-art without any auxiliary foundation model.

---

## 7. Risk register and fallbacks

If SSP does not beat L4G (G1 fails): pivot to the honest study paper, a systematic analysis of which training-free components transfer onto NACLIP with the same-signal injection contrast as the centrepiece, targeted at a CVPR or ICCV workshop. The negative result and the additivity analysis carry it.

If the analytic head does not stack (G2 lands 43-46): submit SSP on its own with the injection insight as the carry, accepting a strong-borderline main-venue profile, or upgrade the high-risk soft self-scoped attention (Section 3.3) for a second mechanism.

If compute blocks full coverage: report the 8-benchmark table at ViT-B/16 plus ViT-L/14 only, and move T3 ViT-H to appendix or future work, explicitly logging the reduced scope rather than hiding it.

Cross-cutting risk, tuning circularity: all ablation hyperparameters are currently tuned on the same 250-image subsets used to report deltas. Phase 3 must freeze one configuration before full-set runs and report that single frozen config, as already flagged in REPORT.md Section 7.

---

## 7b. Minimum Viable Paper (the bare-minimum scope)

This section overrides Sections 4 and 5 when the goal is the fewest experiments that still clears a real review, accepting a lower-tier venue than CVPR or NeurIPS main.

### Honest venue ceiling
The minimum scope below targets a CVPR or ICCV workshop, a WACV-tier track, or a mid-tier venue such as BMVC or ACCV. It does not target a main A-star venue, because that bar requires beating the current state of the art with a novel mechanism, which cannot be reached by reducing experiment count. Within the lean target the bar is a complete, honest, reproducible empirical contribution with one defensible insight.

### The one idea that keeps it from being a reject
A pure re-combination of ResCLIP and LPOSS is a reject even at a workshop. The cheapest novelty that survives review is the injection insight we already evidenced: the same affinity signal hurts when it gates attention (L5, minus 4.57) and helps when it builds the propagation graph (L4, plus 5). Framed as a controlled finding with a clean ablation, this is a real contribution and it requires no new mechanism, only experiments we have largely already run.

### Minimum experiment set

| # | Item | Status | New full evals |
|---|---|---|---|
| M1 | Main table, 8 benchmarks, base + C_global, no-PAMR, ViT-B/16 | VOC20, VOC21 done; ADE running; Cityscapes queued; COCO-Object, COCO-Stuff, PC59, PC60 missing | 8 (4 benchmarks x 2 configs), plus COCO conversion and PASCAL-Context annotation download |
| M2 | Component ablation on 2 representative benchmarks (VOC20, ADE20K): base, +L2, +L4, +L4G | mostly present on subsets; needs 2 full benchmarks | ~6 |
| M3 | Injection study (the novelty): L5 attention-gate vs L4 propagation-gate, 2 benchmarks | numbers exist on 250-subset; formalize on full VOC20 + ADE20K | ~2-4 |
| M4 | Headline parity, C_global + PAMR on VOC20 and VOC21 | not run | ~2-4 |

Total new full-set evaluations: about 18 to 22, of which roughly eight are the COCO and PASCAL-Context benchmarks we need regardless. No backbone scaling, no analytic head, no hyperparameter sweep figures, no efficiency table beyond a single parameter-count sentence. The component ablation and the injection study reuse runs already logged.

### What we deliberately drop versus Section 4
Backbone generalization T3, graph-design ablation T6, hyperparameter sensitivity T7, boundary-IoU T8, efficiency T9, and the analytic-head thesis. Each is listed in REPORT.md limitations and future work rather than hidden.

### Minimum timeline
About one to two weeks. Close the 8-benchmark table (data conversion is the gating cost, not compute), formalize the two ablation tables from existing runs, add the PAMR parity rows, then write with the injection insight as the carry. The draft framing is honest from the first line: a training-free recipe that improves NACLIP across all eight benchmarks, plus the finding that a content-adaptive neighbour prior belongs in propagation rather than attention.

### The hard caveat
Even this minimum cannot claim state of the art, and the abstract must not. The claim is an improvement over the NACLIP baseline plus a transferable insight, positioned honestly against the 2025 methods in the related-work discussion. A reviewer who wants a SOTA number will still reject at a main venue; the workshop and mid-tier framing is what makes the lean scope viable.

## 8. Immediate next actions (this week)

Finish the remaining-stage runs already in flight. Convert COCO-Object and COCO-Stuff and acquire PASCAL-Context annotations to close G0. Add a C_global-plus-PAMR variant so the headline comparison against NACLIP is unambiguous. Begin the SSP implementation behind a new flag, reusing the existing `_propagate_logits` and `_forward_slide_global` paths. Decide on CUDA compute before Phase 1 scales the run count.
