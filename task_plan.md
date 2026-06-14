# Task Plan: NACLIP Ablation Campaign (beat-the-paper de-risk)

## Goal
Reproduce NACLIP ViT-B/16 no-PAMR baseline on local benchmarks, then ablate 5 improvement levers and measure mIoU deltas to decide if 46.9 (DSLO, pure-CLIP SOTA) is reachable.

## Protocol (fixed, non-negotiable)
- ViT-B/16, **no PAMR** (pamr_steps=0) — the only setting comparable to literature tables
- SCLIP protocol: short side 336 (Cityscapes 560), slide 224x224 crop, stride 112
- Paper's no-PAMR reference: VOC21 58.9 | PC60 32.2 | COCO-Obj 33.2 | VOC20 79.7 | City 35.5 | PC59 35.2 | ADE 17.4 | Stuff 23.3 | avg 39.4
- Dev suite (local data): VOC20, VOC21, ADE20K; Cityscapes for surviving levers only (slow)

## Datasets
- VOC2012: ~/Desktop/coding-projects/research_papers/segmentation/datasets/VOCdevkit/VOC2012  [PRESENT]
- Cityscapes: /Volumes/code_files/datasets/cityscapes  [PRESENT: gtFine + leftImg8bit]
- ADE20K: downloading ADEChallengeData2016 -> ~/Desktop/.../segmentation/datasets/  [IN PROGRESS]
- COCO-Stuff/Object: raw zips present, conversion deferred
- PC59/60: missing Context annotations, deferred

## Environment
- macOS arm64, MPS, 48GB RAM. Pinned repo stack (torch1.10+cu111) impossible -> modern stack:
  python3.10 venv `.venv-naclip` + torch 2.x (MPS) + mmengine + mmcv(-lite or compiled) + mmsegmentation 1.2.x
- Risk: mmcv/mmseg import on arm64; fallback = compile mmcv --no-build-isolation; last resort = custom eval loop (must replicate protocol exactly)
- Device patches needed: naclip.py + eval.py hardcode cuda

## Phases
- [x] Phase 0: Recon (datasets, git clean, machine)
- [x] Phase 1: Env build + ADE20K download — torch 2.x MPS + mmengine 0.10.7 + mmcv-lite 2.1.0 + mmseg 1.2.2
- [x] Phase 2: Device patches + smoke test — VOC20[8] runs on MPS, healthy per-class IoUs (~2 s/img)
- [ ] Phase 3: Baseline reproduction — VOC20[200] gate RUNNING; full sets after triage (speed: full ablations staged on subsets)
- [x] Phase 4: Implement levers as flags:
  - L1 anomaly_repair: outlier patch tokens -> neighborhood interpolation (SC-CLIP-style)
  - L2 multi_layer: intermediate-layer kk/qq attention aggregated into final block (ResCLIP RCS-style)
  - L3 templates: logit-level template ensemble (mean-of-logits / max) instead of mean-embedding (FLOSS-lite)
  - L4 prop_decode: patch-feature affinity label propagation before upsample (LPOSS-lite)
  - L5 self_scope: content-gated scope mask from intermediate affinities x Gaussian (the novel lever)
- [x] Phase 5: Triage done (04:35 06-12). Deltas vs base(ADE 12.76/VOC 77.65): L4 +0.27/+3.15 WIN,
      L2 -0.19/+2.09 keep+tune, L1 ~0 (B/16 inert), L3 ~0/-1.1 dead (naive fusion != FLOSS selection),
      L5 -0.79/-4.57 REFUTED v1 (self-affinity gating harmful; circularity risk confirmed).
      Round2 running: C_L2L4, L4_strong, L2_soft_L4. Novelty pivot: cross-window full-image propagation.
- [ ] Phase 6: Best combo run (+City), ablation table, verdict vs 46.9 trajectory
- [ ] Phase 7: Report + CCR commit

## Key Questions
1. Does baseline reproduce within ±0.5 mIoU on MPS fp32? (else numerics investigation)
2. Does L1+L2 give >=+2.5 on ADE20K/VOC20 (SC-CLIP path predicts ~+3-4)?
3. Does L5 add anything over L2 alone? (circularity risk — the paper bet)

## Decisions Made
- No-PAMR protocol for all ablations: only literature-comparable setting + avoids PAMR/MPS memory issues
- Modern mm-stack over pinned: cu111 wheels don't exist for arm64; numerics risk accepted, gate via Phase 3
- Dev suite VOC20+ADE20K (fast, ~15-20min/config); City only for keepers

## Errors Encountered
- Triage runner killed twice mid-run by app/session restarts (bg tasks die with session; L2 ADE
  log stops abruptly at iter 200 with no error = SIGKILL, not a crash). Fix: daemonized via
  python double-fork + os.setsid + caffeinate -is -> immune to session kills and Mac sleep.
  Note: macOS has no setsid binary. Launch cmd in triage.log header; results accrue in
  ablation_results.{json,md} regardless of session state.
- mmcv-lite has no compiled `_ext`; mmseg imports mmcv.ops at package level -> stubbed
  `.venv-naclip/.../mmcv/_ext.py` with module __getattr__ returning loud-failure dummies.
  NACLIP's eval path calls no compiled op; any future call raises NotImplementedError.
- tqdm missing (clip vendored loader needs it) -> installed.

## Implementation map (all flag-gated, defaults = original behaviour)
- clip/model.py: set_params(+anomaly_repair, ml_layers, ml_alpha, scope_layers, scope_tau),
  _block_qk/_aggregate_attn/_affinity_scope/_repair_anomalies, custom_attn(inter_attn=, scope=)
- naclip.py: device auto (cuda>mps>cpu) + .float() off-CUDA; template_fusion mean_emb|mean_logit|max_logit;
  _propagate_logits (prop_beta/iters/knn)
- eval.py: --device, --smoke N (dataset indices), --model-set k=v,..., workers=0 off-CUDA
- run_ablation.py: staged runner -> ablation_results.{json,md}

## Remaining-benchmarks stage (launched 2026-06-13 15:16)
- Cityscapes val labelTrainIds generated (500 files, tools/make_cityscapes_trainids.py, official 34->19 LUT, additive on /Volumes/code_files). VOC21 + Cityscapes base smokes pass.
- `remaining` stage: base + C_global on voc21[full], ade20k[full=2000], cityscapes[full=500]. Fastest-first. ~8-10h total (Cityscapes heaviest: 560x2048).
- Pending CONFIRMED full-set numbers: VOC20 base 79.69 / C_global 84.41 (paper 79.7 / +PAMR 83.03); ADE[1000] base 17.57 / C_global 18.90.
- Still missing after this stage: COCO-Stuff/Object (need cvt_coco_object.py conversion), PC59/PC60 (need PASCAL-Context anns). Then DSLO analytic head for the 46.9 chase.

## MVP execution (2026-06-13, user wants bare-minimum publishable set)
- run_mvp.py written: 24-cell matrix (M1 main 8-bench x base/C_global, M2 ablation L2/L4 on voc20+ade, M3 injection L5, M4 C_global+PAMR voc20/voc21). Sequential, resumable (mvp_results.json), --smoke/--full, skip-on-missing-data.
- COCO built: downloaded stuffthingmaps_trainval2017 (628M, calvin-vision.net), tools/make_coco_val_labels.py converted 5000 val -> _labelTrainIds.png (stuff 0-170/255) + _instanceTrainIds.png (object 0-80). configs/cfg_coco_{object,stuff164k}.py data_root wired. Verified counts + value ranges.
- PASCAL-Context (context59/60): NOT present, needs VOC2010 (~1.3G) + Context anns + detail API. run_mvp auto-SKIPs (skipped_data). DECISION PENDING: build PC (heavy) or report 6/8 benchmarks for the minimum paper.
- Smoke test run_mvp --smoke 2 in progress (validates all cells end-to-end before full launch).

## All 8 benchmarks now have data (2026-06-13, option B)
- COCO-Object/Stuff: built (tools/make_coco_val_labels.py, 5000 val maps). coco_object MPS INT_MAX
  bug fixed in naclip.py postprocess (per-class loop replaces num_cls x num_queries x H x W broadcast;
  math identical, only triggers on synonym cls files; voc20[8]=33.93 regression still holds).
- PASCAL-Context 59/60: JSON path dead (CodaLab AccountIsDisabled). Pivoted to Stanford roozbeh
  .mat (459-class) + tools/make_pascal_context_labels.py replicating mmseg's 60-class _mapping
  (selected->0-59, rest->bg0). Val split = VOC2010 Main val.txt (5105 == PASCAL-Context val).
  Built 5105 labels, 0 missing, values 0-58. Both context configs smoke clean.
- Smoke test (run_mvp --smoke 2) passed: 18 ok pre-fixes. All 8 benchmarks data_present now.
- MVP ledger pre-seeded with 5 done full cells (voc20/voc21 base+cglobal, ade base). Waiting on
  C_global/ade[full] to finish, then kill remaining stage + launch run_mvp --full solo.
- VALIDATION GATE pending: full base PC59 should reproduce ~35.2, PC60 ~32.2 (paper no-PAMR) to
  confirm the .mat->59 mapping; COCO-Obj ~33.2, COCO-Stuff ~23.3.

## Status
**Phase 3/5** — VOC20[200] baseline gate running; next: per-lever crash smokes, then triage stage in background
