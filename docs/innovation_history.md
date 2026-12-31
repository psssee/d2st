# D2ST Innovation History

Last full branch audit: 2026-12-18. Experiment ledger updated: 2026-12-18.
Scope: all local and `origin/*` refs after
`git fetch origin`, with `main_old` as the clean experiment base. This ledger
must be read before proposing a new direction and updated before/after every
new innovation.

## Decision rules

- A direction is **implemented** when code/config exists; it is **verified**
  only when a matching log and protocol are available.
- A control is a separate experiment, not evidence that the proposed module
  helps. Compare against the same seed, checkpoint protocol, and episode seed.
- The current SSv2-Full reference is `TASK_MATCH + MULTI_VELOCITY`, with the
  recorded test result 67.426% (1-shot) / 82.338% (5-shot). This is a single
  run, not a confidence interval.
- Do not call a direction novel merely because its branch has a new name. Search
  code, configs, docs, and output logs across all refs first.

## Audited directions

| Direction | What was actually implemented | Branch / commit | Evidence and status |
| --- | --- | --- | --- |
| `TASK_MATCH` | Episode task-aware matcher and learned residual gate | `main_old`, `7b0116a` lineage | Verified; part of the reference system |
| `MULTI_VELOCITY` | Matcher using multiple temporal velocities | `main_old`, `b79c411` lineage | Verified; part of the reference system |
| `TASK_MATCH + MULTI_VELOCITY` | Two-module residual fusion | `main_old` | Verified SSv2-Full: 67.426 / 82.338 |
| FOCUS combinations | Existing FOCUS feature path combined with matcher modules | `main_old` configs | Verified on UCF101/HMDB51/SSv2; no consistent SSv2 gain over the two-module reference |
| `PROTO_CALIB` | Episode prototype calibration; `nearest_contrastive` is inference-time prototype scoring, not a training InfoNCE loss | `main_old`, `PROTO_CALIB_V2` | Verified; SSv2 65.462 / 80.196, below reference |
| Episode label propagation | Graph propagation over support/query episode features | `codex/main-old-episode-label-propagation`, `c3ee167` | Implemented and logged; not the proposed representation auxiliary loss; below reference in the recorded SSv2 run |
| Episode-adaptive velocity | Episode-dependent velocity weights | `codex/main-old-episode-adaptive-velocity`, `b79c411` | Implemented; training log exists, no evidence of beating reference; treat as negative/unfinished, not new |
| Reciprocal confidence matching | Reciprocal query/support confidence correction | `codex/main-old-reciprocal-confidence`, `80394a0` | Implemented and logged; prior experiment did not establish a gain |
| Residual-scale fusion | Reparameterized/calibrated residual fusion | `codex/main-old-residual-scale-fusion`, `dd3a64c` | Implemented and logged; did not establish a gain |
| Team/pattern matching | Alignment-free pattern tokens, residual branch, adaptive gate | `codex/main-old-team-pattern-matching`, `06ce924`; `codex/team-pattern-residual-rework`, `5a4047b`; `codex/team-pattern-adaptive-gate`, `4d5c3d9` | Verified negative on SSv2: pattern diversity collapsed or final validation stayed below 67.386 |
| Spatial pattern | Spatial/pattern matcher and gate fixes | `main_old` / research branches | Verified negative or below reference; do not repackage as a new module |
| Ordered local relation | Ordered local temporal relation + OTAM | `codex/main-old-ordered-local-relation`, `fcd5193` | Verified negative: 66.204 / 81.278 |
| Ordered relation calibration | Bidirectional OTAM and residual scale calibration | `codex/main-old-ordered-local-relation-calibrated`, `1fee4c5` | Verified negative: 66.568 / 81.428 |
| Ordered relation motion magnitude | Adds motion/acceleration magnitude features | `codex/main-old-ordered-local-relation-motion-magnitude`, `5c3f6a6` | Verified negative: 66.176 / 81.206 |
| Temporal visual prompt | Training-time temporal visual prompt branch | `codex/main-old-temporal-visual-prompt`, `1edca3a` | Implemented and logged; no established gain |
| Class-conditional semantic motion | Class-specific appearance/motion affinity and velocity router | `research/d2st-class-conditional-semantic-motion`, `d773971` | Implemented and logged with control; no established gain |
| Query-adaptive fusion | Query-wise gate using margins/entropy and calibrated branch disagreement | `research/d2st-adaptive-fusion`, `9c3dc90` | Implemented; no established gain over matched control |
| Core temporal alignment | Stable temporal alignment matcher | `research/d2st-core-temporal-alignment`, `ef96414` | Implemented/logged; no established gain |
| Support aggregation | Compare support videos before class aggregation | `research/d2st-support-aggregation`, `80d4485` | Implemented/logged; no established gain |
| Soft Bi-MHM | Softened bidirectional matching / temperature variants | `research/d2st-soft-bimhm`, `5317ea9` | Implemented/logged; no established gain |
| Trajectory geometry | Trajectory geometry/local interaction matcher | `research/d2st-trajectory-geometry`, `cf84f40` | Implemented/logged; recorded SSv2 validation 66.088 and test 1/5-shot 66.020 / 81.468, below reference |
| Layerwise spatiotemporal adapter | Depth-dependent spatial/temporal adapter routing | `research/d2st-layerwise-spatiotemporal-adapter`, `920ea29` | Implemented with control and logs; no established gain |
| Motion-guided token selection | Motion-guided action token selector | `research/d2st-motion-guided-token-selection`, `2e58b49` | Implemented/logged; recorded SSv2 validation 65.840 and test 1/5-shot 66.058 / 81.198, below reference |
| Frame-selector triplet/matchability losses | Triplet, class CE, and matchability objectives for BiMHM frame selector | `codex/main-old-baseline-after-exclusion` lineage | Implemented, but this is a separate frame-selector objective, not an episode classifier representation loss |
| Class-conditioned cross-attention | Query-frame to class-prototype cross-attention with learned residual logit gate | `codex/main-old-class-conditioned-cross-attention`; later three-module comparison on `codex/original-best-three-module` | Three-module run 67.182 / 81.962; matched dual-module ablation without cross-attention 67.100 / 82.304. No consistent gain. Logs also exposed a 6-frame short-video sampling bug affecting one train-listed and one test-listed clip. Treat the tiny differences as unresolved until rerun with corrected sampling. |

## Completed direction: episode representation separation

**Question:** has a training-only episode-level intra/inter-class
information-maximization or supervised-contrastive/prototype-margin loss been
implemented for the `TASK_MATCH + MULTI_VELOCITY` classifier representation?

**Historical audit conclusion:** before implementation, no exact implementation
was found. The later experiment below records the implementation and its result.
The repository search
found no `InfoNCE`, `SupCon`, mutual-information, or intra/inter-class auxiliary
loss in `runs/train_net_few_shot.py` or the main adapter path. The nearest
matches are deliberately excluded from the “done” label:

1. Frame-selector triplet loss acts on selected frame distances.
2. `PROTO_CALIB_V2` `nearest_contrastive` changes prototype scoring at inference,
   without adding a representation-training objective.
3. Episode label propagation refines episode logits after feature extraction;
   it is graph-based inference/refinement, not the proposed loss.

At implementation time this direction had **not yet been tested**, and it is
also not proof of novelty relative to the literature. The loss formula
previously discussed (`L_ce + lambda_intra L_same + lambda_inter L_different`)
is our adaptation hypothesis, not a verified reproduction of any cited paper.
It was isolated on a new branch from `main_old` with a dedicated config and
output directory.

### Implementation record — 2026-12-07

| Field | Record |
| --- | --- |
| Status | Implemented and evaluated on SSv2-Full; negative against the recorded reference in this single run |
| Hypothesis | A supervised contrastive objective over support and query video embeddings in each training episode will pull same-action representations together and separate different-action representations, complementing the existing episode matcher and class-level CE. |
| Base / branch | Local `main_old` at `6dc146a`; `codex/main-old-episode-representation-separation` |
| Changed files | `models/base/adapter.py`, `runs/train_net_few_shot.py`, dedicated SSv2 config, implementation notes |
| Config | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_SEPARATION.yaml` |
| Output | `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_SEPARATION` |
| Training protocol | SSv2-Full, seed 18, 5-way/1-shot training, 1 query/class, 30,000 tasks, validation every 10,000 tasks; loss weight 0.1, temperature 0.07. Test episode seed 2026, 10,000 episodes per shot, best checkpoint selected by training-time validation. |
| Result | Train validation 60.142 / 65.848 / 66.466 at 10k / 20k / 30k tasks. Test 1-shot/5-shot 66.412 / 81.316. Against the recorded reference 67.426 / 82.338, deltas are -1.014 / -1.022 percentage points. Negative for this run. |
| Artifacts | `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_SEPARATION/train.log`, `test.log` |
| Run history | `train.log` contains an earlier run with evaluations at 10k/20k (58.392 / 65.840), followed by a fresh run (`AUTO_RESUME=false`) that completed 30k tasks. The metrics above use the complete run. |
| Protocol caveat | `train_net_few_shot.py` builds the training-time validation loader with split `test`, and `few_shot_dataset.py` maps every non-train split to `test_few_shot.txt`. Thus the best checkpoint was selected using test-list episodes, so the test scores are not an independent held-out estimate. The recorded reference used the same legacy route, which permits a same-protocol comparison but does not remove the leakage. |
| Test metric mapping | The two test invocations follow `TEST.SHOT: [1, 5]`, so their scores map in order to 1-shot and 5-shot. The config dump prints the original top-level `SUPPORT_SHOT` value for both invocations because `Config.dump()` serializes the original dictionary, while the launcher sets the runtime attribute for each run. |

### 2026-12-08 - Late decay of episode representation loss

| Field | Record |
| --- | --- |
| Status | Completed; negative for the primary comparison, with duplicate-run contamination noted |
| Hypothesis | Preserve the fixed 0.1 episode representation loss early, then reduce it after task 20,000 to reduce possible late interference. |
| Base / branch | Local `main_old` at `6dc146a`; `codex/main-old-episode-representation-decay` |
| Config / output | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_DECAY.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_DECAY` |
| Training result | Two overlapping launches wrote the same log. Readable validation sequences were Run A `59.566 / 65.644 / 66.426%` and Run B `57.978 / 65.626 / 66.476%` at 10k / 20k / 30k. The fixed-weight reference was `60.142 / 65.848 / 66.466%`. |
| Final test | The server's test-only run scored 66.560% / 81.552% on 1-shot / 5-shot using the shared `checkpoint_best.pyth`, 10,000 episodes per shot, and episode seed 2026. The test log and config are in commit `19aeb2c` on the decay branch. |
| Verdict | Negative against the dual-module reference (67.426% / 82.338%). The overlapping runs and shared checkpoint path limit conclusions about the effect of decay. |

### 2026-12-10 - Episode-conditioned feature normalization

| Field | Record |
| --- | --- |
| Status | Completed and evaluated on SSv2-Full; negative against the recorded reference |
| Hypothesis | The two reference matchers consume raw CLIP frame features whose episode-specific appearance statistics can shift between support and query videos. A support-only per-dimension normalization, blended through a small residual gate, may reduce this shift before both `TASK_MATCH` and `MULTI_VELOCITY` compute distances. |
| Prior work checked | The ledger contains prototype logit calibration, support aggregation, query-adaptive fusion, episode-adaptive velocity, and representation losses. None performs support-statistics normalization of shared frame features before the reference matchers. |
| Base / branch | Local `main_old` at `6dc146a`; `codex/main-old-episode-conditioned-normalization` |
| Changed files | `AGENTS.md`, `models/base/adapter.py`, dedicated SSv2 config, innovation ledger |
| Config / output | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_CONDITIONED_NORM.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_CONDITIONED_NORM` |
| Protocol | SSv2-Full, training seed 18, evaluation episode seed 2026, 5-way/1-shot training, 30,000 tasks, validation every 10,000 tasks, `TEST.ENABLE: true`, 1-shot and 5-shot final testing. The existing training loop selects checkpoints through the legacy `test_few_shot.txt` loader route, so checkpoint selection is not independent of the final test list. |
| Result | Training validation was `59.784 / 65.600 / 66.290%` at 10k / 20k / 30k tasks. Final test was `65.980% / 81.304%` for 1-shot / 5-shot. Against the recorded `TASK_MATCH + MULTI_VELOCITY` reference `67.426% / 82.338%`, deltas were `-1.446 / -1.034` percentage points. The learned normalization gate decreased from `0.007873` at 10k to `0.003778` at 30k, so the branch was effectively suppressed. |
| Exact protocol | SSv2-Full, seed 18, 5-way/1-shot training, 1 query/class, 30,000 tasks, validation at 10,000-task intervals, episode seed 2026, 10,000 test episodes per shot, `TEST.ENABLE: true`, best checkpoint from `checkpoint_best.pyth`. The training-time validation route read `test_few_shot.txt`, matching the reference protocol but preventing an independent held-out claim. |
| Run status / verdict | Completed without duplicate `Start epoch` entries, missing checkpoints, NaN, or traceback in the collected logs. `negative`. |

## Required record for the next innovation

Add a dated row before editing code with:

- hypothesis and the specific failure mode it targets;
- prior directions searched and why this is not a duplicate;
- base commit (`main_old`), new branch, changed files, full config path;
- seed, train-task count, validation/test episode seed, and output directory;
- after training: validation values, 1-shot/5-shot values if tested, and a
  verdict (`positive`, `negative`, `mixed`, or `unresolved`).

Do not delete negative rows. A direction that is only implemented or only has a
partial log must not be presented as a successful experiment.

## 2026-12-18 — Attention literature and local-history audit

This scan is a candidate-selection note, not a claim that any paper's method
has been reproduced. Search focused on few-shot action recognition and
attention, and candidates were cross-checked against the audited branches and
the current three-module result.

| Candidate | Literature evidence | Fit and overlap with this repository | Decision |
| --- | --- | --- | --- |
| Task-level self-attention across support/query videos | Task-Adapter (Cao et al., 2024) reuses frozen image-backbone self-attention to exchange task context across videos. https://arxiv.org/abs/2408.00249 | Mechanistically overlaps the current episode-conditioned `TASK_MATCH` branch, which already generates task-specific matching context. A direct transplant risks duplicating the same episode-conditioning signal. | Do not add as a new module without a representation-level ablation demonstrating a distinct signal. |
| Joint image-instance spatial-temporal attention | I2ST (Qian et al., 2025) adds action-related object/instance features and jointly attends to frame and instance representations. https://arxiv.org/abs/2503.14430 | It targets foreground/background dilution, which is not explicitly handled by the current frame-level matching heads. It requires region/instance features or an external segmentation/instance extraction path, absent from the current adapter. It is not a drop-in attention-only parameter change. | Plausible separate direction only if an instance feature source can be added and evaluated as a controlled pipeline. |
| Semantic-temporal cross-attention | STAR (Liu et al., 2026) aligns frame features with temporal semantic cues and refines class prototypes with temporal-aware sequence modeling. https://arxiv.org/abs/2605.13202 | The repository already tested class-conditional semantic motion and temporal visual prompts without establishing a gain. STAR's external temporal descriptions and Mamba-style refiner would be a broader system, with substantial overlap in semantic/motion conditioning. | Do not adopt as a small attention replacement. Revisit only with an explicit component-level novelty map and a cleaned evaluation protocol. |
| Trajectory-aligned or relational trajectory tokens | TAT (Kumar et al., 2024) and Trokens (Kumar et al., 2025) use point trajectories and trajectory tokens. https://arxiv.org/abs/2407.18249 ; https://arxiv.org/abs/2508.03695 | The repo already contains trajectory geometry, ordered local relation, motion-guided token selection, and pattern-token experiments. These papers are relevant prior art, but another trajectory-attention variant would overlap heavily with tested branches. | Do not recommend as a fresh module without a concrete difference in input representation and a verified prior-art comparison. |

### Current evidence and next decision

The class-conditioned cross-attention module reads frame-level query features,
attends to per-class mean support prototypes, then turns the attended features
into a frame-matching score. Its learnable residual fusion weight is small
(about 0.0256–0.0349 during the three-module run). In the matched experiment,
the complete model scored 67.182 / 81.962 and the leave-cross-attention-out
model scored 67.100 / 82.304. This does not support a stable gain from the
module in its current form.

Before further attention experiments, repair and test the short-video sampling
edge case in an isolated data-pipeline branch. On the server, `113474.webm` and
`96464.webm` each decode successfully to six frames, while this experiment
requests eight. The existing high-sampling-rate sampler computes
`vid_length // num_frames`, producing a zero segment width for these clips,
then the dataset path falls back to a zero tensor. The files are listed in
`test_few_shot.txt` and `train_few_shot.txt`, respectively. Keep the recorded
results as historical evidence, but do not tune attention based on sub-0.4 pp
differences until the sampling behavior is consistent.

Among alternative attention directions, instance-aware spatial attention has
the clearest distinct target in this architecture, but it needs reliable
instance/region features and a matched control. Current image-level features
alone are insufficient to claim an implementation of I2ST. The simpler
task-level, semantic-temporal, and trajectory-attention candidates overlap
with mechanisms already tested here. No new attention module is approved by
this audit alone.

## 2026-12-18 — Adaptive patch-region attention audit and pilot plan

### Prior-work audit

The exact action-instance extraction plus image-instance spatial-temporal
attention mechanism has **not** been implemented in the audited local or remote
branches. A nearby direction has been tested: `SPATIAL_PATTERN` pools CLIP ViT
patch tokens into fixed 2x2 grid cells and compares class pattern prototypes.
Its SSv2 results were below the dual-module reference. That experiment is
spatial patch-pattern matching, not action-instance discovery or adaptive
region assignment.

The proposed pilot uses content-adaptive soft region slots over existing CLIP
patch tokens, then compares query-region tokens with support class region
tokens. This differs from the fixed grid pooling in `SPATIAL_PATTERN`, while
remaining a proxy for instances. It does not use a detector, segmentation
mask, or claim true object-instance segmentation. The closest literature is
I2ST (Qian et al., 2025), which explicitly perceives action-related instances
and jointly attends to image and instance features. Its reported mechanism
depends on instance features from a text-guided segmentation path, which this
pilot does not reproduce. https://arxiv.org/abs/2503.14430

Other checked neighbors include Task-Adapter (task-level support/query context,
overlapping with `TASK_MATCH`), STAR (semantic-temporal alignment, overlapping
with prior semantic-motion and temporal-prompt experiments), and TAT/Trokens
(trajectory tokens, overlapping with prior trajectory and motion-token
branches). Their references and distinctions are recorded above.

### Implementation and evaluation plan — not yet evaluated

| Field | Plan |
| --- | --- |
| Failure mode | Frame-level CLS matching may suppress localized object/contact cues and mix them with background. Existing fixed-grid patch pooling does not adapt region boundaries to image content. |
| Hypothesis | Content-adaptive soft region slots over CLIP patch tokens can form a small set of query/support region descriptors. Matching these within each support class can add localized appearance evidence complementary to temporal `TASK_MATCH + MULTI_VELOCITY`. |
| Prior directions checked | `SPATIAL_PATTERN` fixed 2x2 grid pooling (negative); motion-guided token selection; trajectory geometry; ordered local relations; class-conditioned cross-attention (no stable gain). Exact adaptive instance-region attention was not found in code/config/docs/logs across local and origin branches. |
| Literature distinction | I2ST (Qian et al., 2025) uses action-instance features from a segmentation model. This pilot uses differentiable soft region slots over the existing CLIP patch features and makes no claim of true segmented instances or reproduction of I2ST. |
| Base / branch | `main_old` at `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad`; `codex/main-old-instance-spatial-attention` |
| Implemented changes | `models/base/instance_spatial_attention.py` adds four content-adaptive soft region slots and support/query region attention; `models/base/adapter.py` adds a residual branch and diagnostics; `runs/train_net_few_shot.py` keeps the new matcher and fusion scalar trainable and logs slot usage/assignment entropy; `datasets/base/base_dataset.py` fixes zero-width sampling for videos shorter than the requested frame count; `tests/test_instance_spatial_attention.py` and `tests/test_short_video_sampling.py` cover matcher shapes/gradients and the 6-frame/8-frame sampler case. |
| Config / output | Candidate: `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_INSTANCE_SPATIAL_ATTENTION.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_INSTANCE_SPATIAL_ATTENTION`. Matched control: `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_INSTANCE_SPATIAL_ATTENTION_CONTROL.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_INSTANCE_SPATIAL_ATTENTION_CONTROL`. |
| Planned protocol | SSv2-Full; training seed 18; 5-way/1-shot training; 30,000 tasks; 10,000-task evaluation interval; test episode seed 2026; 1-shot and 5-shot test. Preserve the current full config and disclose the legacy training-time test-list evaluation route. |
| Required comparison | Run the corrected dual-module control and this candidate with otherwise identical settings. Existing 67.426/82.338 result remains a historical reference because its short clips could be replaced by zero tensors. |
| Expected evidence | Raw train-time evaluation and final 1-shot/5-shot metrics; region assignment utilization/collapse diagnostics; decode failures; exact comparison against the corrected control. |
| Status | Code and configs implemented on this branch. Runtime tests and experiments have not yet run, so effectiveness is unresolved. The local Python environment has no PyTorch installed. |

## 2026-12-18 — Migration to the original three-module experiment directory

The historical entries above were migrated from the earlier working clone so
future work can check completed and negative directions before proposing another
module. Their branch names, protocols, and results describe those original runs.

### Active instance-spatial-attention experiment in this directory

| Field | Record |
| --- | --- |
| Working directory | /mnt/data/yanyi2025/lrc/code/D2ST-original-best-three-module |
| Base / branch | Original three-module snapshot 4179edae8b906ef691e6b1dba82ad65fc815c99e; codex/original-best-three-instance-spatial-attention |
| Baseline | Existing TASK_MATCH + MULTI_VELOCITY + CLASS_CONDITIONED_CROSS_ATTENTION result and logs in output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_THREE_MODULES. Historical test result: 67.182% / 81.962% (1-shot / 5-shot). |
| Hypothesis | Content-adaptive soft regions pooled from existing CLIP patch features may preserve localized object/contact evidence alongside the three existing episode/video matching modules. These regions are proxies and are not segmented action instances. |
| Prior directions checked | Consult the complete audited-direction table above. Closest spatial work is fixed-grid SPATIAL_PATTERN, which was negative. Exact adaptive patch-region slots are distinct from fixed-grid pooling. |
| Data and training pipeline | Preserve this directory's baseline source and existing sampling behavior for protocol consistency. Do not port the sampler change from the earlier working clone into this experiment. |
| Candidate config / output | config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_INSTANCE_SPATIAL_ATTENTION.yaml; output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_INSTANCE_SPATIAL_ATTENTION. |
| Changed files | models/base/instance_spatial_attention.py; models/base/adapter.py; runs/train_net_few_shot.py; tests/test_instance_spatial_attention.py; candidate YAML; AGENTS.md; this ledger. The dataset sampler is unchanged. |
| Protocol | Copy the full TASK_MATCH + MULTI_VELOCITY config, retain the original three-module switches and SSv2-Full protocol, and add only the instance-spatial module plus a unique output directory. Training and test remain enabled, seed 18, 30,000 tasks, validation every 10,000 tasks, episode seed 2026, test shots 1 and 5. |
| Expected comparison | Candidate versus the existing completed three-module run above, using its matching config, checkpoint selection, and episode protocol. |
| Status | The matcher, adapter wiring, trainable-parameter markers, diagnostics, full candidate config, and shape/gradient test are implemented in this branch. Python syntax and YAML checks passed, and the matcher shape/gradient smoke check passed when called directly in the d2st environment. Pytest is not installed there. Training started on 2026-12-18 at 11:54 server time; final metrics remain unresolved. The data sampler is unchanged. Existing baseline outputs and .three-module-ablation/ files are preserved. |

### Server launch preparation

- Original source and four completed ablation logs are archived locally in
  commit 019bfb29bad48c2d535c359c8457182aa30e9e16, tagged
  original-best-three-results-20261218.
- The candidate retains all three existing modules and adds adaptive patch-region
  attention. It is a four-module pilot compared with the existing three-module run.
- Preflight completed on the server. GPU 1 was idle, no training Python process
  was active, and tmux d2st was at a shell prompt. The candidate output directory
  was unused. Python compilation, matcher forward/backward smoke check, and the
  repository's complete Config loader passed.
- Run command from the directory recorded above is
  `CUDA_VISIBLE_DEVICES=1 /home/gis007/.conda/envs/d2st/bin/python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_INSTANCE_SPATIAL_ATTENTION.yaml`.
- Launch target is tmux d2st:0.0. Console output is saved as console.log in the
  candidate OUTPUT_DIR alongside train.log and the later test.log.
- Training uses the existing legacy test-list route for checkpoint selection.
  Candidate results are unresolved until matching training and final testing finish.

### Launch verified on 2026-12-18

Source/config snapshot: e41f432. The run started at 11:54 server time in tmux d2st:0.0, with main PID 609638 on GPU 1. At 11:55:53, train.log reported task 200/30000, loss 9.896006, learning rate 0.000253, and training top-1 accuracy 34.8%. GPU utilization was 93%. These are initial training measurements. Validation and final test metrics are pending.

### Completed spatial attention run

- Status: completed on 2026-12-18. Verdict: negative against the archived
  three-module run under the legacy protocol, with data-loading errors.
- Training-time test-list evaluation at 10k/20k/30k: 59.368%, 65.534%,
  66.110% (train.log lines 583, 702, 822). Final 1-shot/5-shot: 66.000%,
  80.738% (test.log lines 433, 931), using the best checkpoint.
- Archived three-module test scores: 67.182%, 81.962%. Candidate differences
  are -1.182 and -1.224 percentage points. The console logged 83
  UnboundLocalError messages from the dataset path. Their effect on accuracy
  is unresolved. The sampler and evaluation route were kept as in the baseline.

## 2026-12-21 - Q/K normalization inside class-conditioned cross-attention

- Status: completed on the GPU 1 rerun, negative for this comparison. Branch: codex/original-best-three-cross-attention-qknorm.
  Base: 019bfb29bad48c2d535c359c8457182aa30e9e16 (original-best-three-results-20261218).
- Hypothesis: the fixed-temperature dot product makes attention weights depend
  on projected feature norms. Normalize projected Q and K before softmax and
  learn a positive cosine scale. Keep the value path and final frame matching.
- Prior work checked: original cross-attention, matched residual ablation,
  support aggregation, and adaptive spatial slots. The audited refs did not
  show this change inside the class-conditioned matcher's score calculation.
- Source: Henry et al., Findings of EMNLP 2020, peer-reviewed,
  https://aclanthology.org/2020.findings-emnlp.379/. Transfer the pre-softmax
  Q/K normalization and learned scale to class-conditioned frame attention.
- Files: models/base/class_conditioned_cross_attention.py, models/base/adapter.py,
  candidate config, and this ledger.
- Config: config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_QKNORM.yaml
- Output: output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_QKNORM
- Protocol: SSv2-Full, seed 18, 30,000 training tasks, evaluation every 10,000,
  10,000 episodes per shot, test seed 2026, shots 1 and 5, no resume. Legacy
  test-list checkpoint selection and original short-video sampling are retained.
- Comparison: archived original three-module run (67.182% / 81.962%). Check
  whether 5-shot improves while preserving 1-shot under the same protocol.
- Verification: Python compilation and CPU 1-shot/5-shot forward/backward
  passed. The default matcher is bitwise identical to the archived version
  on the test inputs. Resolved configs differ only by the Q/K switch and
  output directory. The learned scale starts at 10 and is capped at 100.
- Launch plan: GPU 1, tmux d2st, from this experiment directory.
  Run the candidate config with the d2st Python environment once GPU 1 is
  idle. Verify test completion and compare decode warnings before drawing
  conclusions. Record training and test metrics after the run.

- Launch update (2026-12-21): GPU 0 became available while the GPU 1 queue
  was still waiting. Stopped the pending queue before it created run outputs
  and selected GPU 0 for the same candidate configuration and protocol.

- GPU 1 rerun (2026-12-21): The user stopped the GPU 0 attempt. Its partial
  logs remain in the original QKNORM output directory. Restart from scratch
  with the same full config on GPU 1 and a separate output directory
  output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_QKNORM_GPU1_RERUN.
  The GPU and output directory are the only config differences.

### QKNorm results reviewed on 2026-12-22

| SSv2-Full configuration | 10k evaluation | 20k evaluation | 30k evaluation | Final 1-shot | Final 5-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| TASK_MATCH + MULTI_VELOCITY | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% |
| Original cross-attention + dual modules | 60.668% | 65.938% | 67.230% | 67.182% | 81.962% |
| QKNorm cross-attention + dual modules | 60.432% | 66.132% | 67.096% | 67.048% | 81.852% |

- The GPU 1 rerun used commit 2adbde5 and completed 30,000 tasks, followed
  by both final tests from checkpoint_best.pyth. See QKNORM_GPU1_RERUN
  train.log lines 567, 686, 804 and test.log lines 425 and 915. The GPU 0
  attempt has no completed evaluation and is excluded.
- QKNorm fell by 0.134 / 0.110 percentage points against original
  cross-attention and by 0.052 / 0.452 points against the dual-module
  control. This is the outcome for one seed and the legacy test-list
  checkpoint-selection protocol.
- Each run's console had 83 dataset UnboundLocalError messages with
  identical counts by evaluation phase. This shared issue limits accuracy
  claims and gives no evidence of a QKNorm-specific data-loading failure.
- The selected checkpoint's effective QK scale was 2.461 (initial 10),
  and the final logged cross-attention residual weight was 0.039216
  (original 0.034902). Neither scalar isolates the residual's effect.

## 2026-12-22 - Isolate the cross-attention gradient into shared features

Branch `codex/original-best-three-cross-attention-detach` starts at the
archived three-module tag `original-best-three-results-20261218`, commit
`019bfb29bad48c2d535c359c8457182aa30e9e16`. QKNorm results are archived on
the previous branch at `02441ce`.

### Evidence from the archived original checkpoints

The fixed-clip diagnostic used one temporal draw per video (seed 20261211
plus list index), 10,000 candidate episodes per shot (seed 18 + 2026 plus
episode index), and identical inputs across all arms. Episodes containing
the invalid video 113474 were excluded for this diagnostic. The batched
scorer was checked against native forward with the residual on and off.
See /mnt/data/yanyi2025/lrc/code/d2st-legacy-cross-eval.yGS8xjD1/summary.json
and the adjacent evaluate.py and prediction files.

| Shot | Valid episodes | Dual checkpoint | Three-module checkpoint, residual off | Residual on | Corrected / broken |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 9986 | 66.976% | 66.932% | 67.120% | 896 / 802 |
| 5 | 9945 | 82.061% | 81.490% | 81.876% | 656 / 464 |

Within the original three-module checkpoint, the 5-shot residual contribution
was +0.386 pp (paired episode bootstrap 95% interval +0.249 to +0.525).
Relative to the dual checkpoint, the full model difference was -0.185 pp
(interval -0.455 to +0.078). These intervals characterize episode variation
for these checkpoints. The fixed-clip analysis is separate from official
run metrics and cannot establish a training-gradient cause.

### Experiment plan

- Failure mode and hypothesis. Cross-attention helps at inference but its
  training may degrade the shared features used by the other matchers.
  Detach the support and query feature inputs only at the cross-attention
  call. Train the head and residual scalar normally. The shared loss still
  depends on the fused predictions, so indirect interaction remains.
- Audited prior work includes raw cross-attention, the matched residual
  ablation, QKNorm, adaptive spatial slots, confidence fusion and per-support
  Bi-MHM. The original subtraction of detached base logits only stops the
  baseline term. Input detachment was used for other optional heads.
- Peer-reviewed context: [DeFRCN, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Qiao_DeFRCN_Decoupled_Faster_R-CNN_for_Few-Shot_Object_Detection_ICCV_2021_paper.html)
  separates forward and backward behavior in few-shot detection.
  [ConsMTL, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Qin_Towards_Consistent_Multi-Task_Learning_Unlocking_the_Potential_of_Task-Specific_Parameters_CVPR_2025_paper.html)
  studies how task-specific parameters affect shared gradients. Here we test
  a single branch boundary in one classification loss, with no auxiliary
  objective, gradient aggregation or detector.
- Files: models/base/adapter.py, full candidate YAML below, AGENTS.md and
  docs/innovation_history.md carried forward from the archived experiment.
- Config: config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_DETACH_INPUT.yaml
- Output: output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_DETACH_INPUT
- SSv2-Full, training seed 18, 5-way 1-shot training, 30,000 tasks, evaluation
  every 10,000 tasks, no resume, best checkpoint, final 1/5-shot testing
  with episode seed 2026 and 10,000 tasks per shot. Legacy evaluation uses
  the test list for checkpoint selection. Keep original short-clip sampling.
- Compare to the archived original three-module run (67.182 / 81.962)
  and dual-module control (67.100 / 82.304) under the same protocol.
  Goal: reduce the 5-shot deficit while preserving 1-shot.
- Preflight passed. The original checkpoint loads strictly. On fixed synthetic
  1-shot and 5-shot feature tensors, the two settings produced identical logits
  and matching gradients for the tested projection and gates. Both feature
  gradients changed, and the head inputs were detached only in the candidate.
  Resolved configs differ only by DETACH_INPUT and the output path.
- Launch target: GPU 1 in tmux d2st:cross-detach, once available. Run training
  and both tests in one invocation. Status: prepared, results unresolved.

- Launch verified on 2026-12-22 at 16:41 server time, source snapshot
  c163ba2, GPU 1, tmux d2st:cross-detach, PID 2669228. The single training
  process logged DETACH_INPUT=true and reached 400/30000. Status: running,
  unresolved. Training-time evaluations and both final tests are pending.

#### Completed SSv2-Full result (2026-12-23 review)

Training reached 30,000/30,000 tasks (seed 18). The legacy training-time
1-shot evaluation reads the test list every 10,000 tasks. The best checkpoint
was saved at 30,000 and loaded for both final tests (10,000 episodes per shot,
episode seed 2026). All values below are accuracy percentages.

| Run | 10k | 20k | 30k | Final 1-shot | Final 5-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched dual | 61.164 | 66.256 | 67.202 | 67.100 | 82.304 |
| Original cross-attention | 60.668 | 65.938 | 67.230 | 67.182 | 81.962 |
| Detached cross-attention | 60.394 | 66.204 | 66.848 | 66.978 | 81.772 |

Status: completed, negative for this run. Detachment gained 0.644 points
from 20k to 30k, versus 0.946 for dual and 1.292 for original cross-attention.
The temporary advantage over original cross-attention did not carry through
to either final shot. One training seed cannot establish a gradient mechanism.
The console contains sampling/decoding exceptions; their contribution is unknown.

## 2026-12-23 - Class competition on the dual matcher's training scores

- New server branch `codex/main-old-episode-class-competition` from local
  `main_old` at `8c2de817f614e5636b0dd7951905ce346327fa10` (ancestry checked).
  The previous archive is `fe832c7`. This experiment changes training of the
  original dual matcher. No spatial or cross-attention branch is enabled.
- Diagnosis used the archived WITHOUT_CROSS_ATTENTION checkpoint at 019bfb2
  and fixed clips from the disjoint SSv2-Full val manifest. Frame seed
  20261211 + index, episode seed 2044 + index. Scripts and logs on the server
  are in `../d2st-val-geometry.zGKsDfan/`. These are diagnostic samples.
  Early screens on the first 300 or 400 videos included cross-class density
  correction, matching direction, support consensus and temporal alignment.
  No clear improvement. On videos [400,900), 5,000 episodes at each shot,
  changing the directional weights from 1:1 to 5:1 changed 5-shot from
  82.256 to 82.288 (paired episode 95% bootstrap interval for change
  [-0.152, +0.208] percentage points). Directional weighting is dropped.
- On that same diagnostic slice, 16,701/25,000 queries were correct in
  1-shot. For 1,178 of those a different-class query had higher probability
  for the correct class (1,143 also selected that class). Corresponding
  5-shot counts were 20,564 correct, 486 outranked and 467 collisions.
  Row CE penalizes each mistake but does not directly rank the clips
  competing for one support class. These counts motivate a hypothesis only.
- Prior audit after fetch covered all refs and history of models, runs, YAML,
  docs, logs. Prototype calibration, reciprocal frame confidence, episode
  feature normalization, supervised embedding separation and decay, support
  aggregation and label propagation differ from training the final fused
  logits to rank queries within each class. No equivalent ranking loss found.
- Peer-reviewed context: [P2A, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Qi_Protect_to_Adapt_Orthogonal_Subspace_Control_with_Ranked_Negative-Prompt_Curriculum_CVPR_2026_paper.html)
  uses ranked language negatives. Here hard negatives come from labeled
  videos in the training episode. [MPL, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_MPL_Match-guided_Prototype_Learning_for_Few-shot_Action_Recognition_CVPR_2026_paper.html)
  uses match-guided prototypes and cross-shot aggregation. We retain the
  original prototype construction. [CLIP, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html)
  motivates supervision along both axes. Our reverse ranking uses class
  log-odds computed within each query to remove arbitrary row score offsets.
  The specific objective below is a local hypothesis.

### Design decisions before implementation

- For query i and class c let evidence be its logit minus logsumexp of
  all other classes in row i. For each labeled positive, rank its evidence
  above all different-label queries for that class with a softmax loss.
  Same-label queries never compete. Average over positives. Preserve CE if
  the episode has no negative queries. The objective uses training labels
  only and prediction remains independent of other queries.
- Use 0.75 episode CE + 0.25 ranking loss as a conservative initial mixture.
  This is an unoptimized design choice. Keep the 64-way auxiliary coefficient
  2.0, frame sampling, encoder, two matchers and evaluation code fixed.
  TRAIN.CLASS_COMPETITION_WEIGHT defaults to zero for existing configs.
- Files: `runs/train_net_few_shot.py`, the full YAML below, this ledger and
  the transferred server AGENTS.md. Config:
  `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_COMPETITION.yaml`
  Output: `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_COMPETITION`
- SSv2-Full, seed 18, 5-way 1-shot, 1 query per class, 30,000 tasks,
  no resume. Original training-time test-list route every 10,000 tasks,
  best checkpoint, final 1/5-shot tests of 10,000 episodes each with
  episode seed 2026. Compare to the archived dual 67.100 / 82.304 after
  confirming matching baseline settings. Check both shots and query
  collisions. Status: planned, unresolved.

### Preflight and second diagnostic slice

On val indices [900,1500), the same strict probability comparison gave
1,243/16,695 correct queries outranked at 1-shot and 558/20,549 at 5-shot.
Of those, 1,207 and 534 top competitors also predicted that class. Report
both rates among correct queries and accuracy when comparing a future run.
The first and second slices have disjoint video IDs by manifest position.
Only the specified slices were used. Extra cache extraction encountered
the known empty sampling interval after 1,600 clips. No sampler change.

Checked the full config against the saved dual config, including episode
settings. Differences were the new loss weight, output path and omission
of disabled cross-attention settings. Model-state and CPU RNG digests at
initialization (seed 18) match the archived control built at 019bfb2.
The dataset code and lists match. The old dual checkpoint loads strictly
and its native 1/5-shot forward matches the diagnostic scorer. Entry-point
expansion yields train, test 1-shot, test 5-shot. CPU training using four
real training episodes produced finite losses and an optimizer update.
Independent formula and gradient checks included permuted queries, several
queries per class, one-class fallback, extreme logits, shift invariance and
exact CE at zero weight. No candidate accuracy measured. GPU 1 scheduled
via tmux d2st:competition on availability. Status: unresolved.

### Completed class competition experiment — 2026-12-23

The `codex/main-old-episode-class-competition` run completed from source
`a1f3f78` with the full config and `TEST.ENABLE=true`. It used SSv2-Full,
seed 18, 5-way/1-shot training, 30,000 tasks, validation every 10,000 tasks,
and final 1/5-shot tests with episode seed 2026. The legacy training-time
loader selected checkpoints through `test_few_shot.txt`.

| Train validation | 10k | 20k | 30k |
| --- | ---: | ---: | ---: |
| 1-shot accuracy | 60.068 | 64.920 | 65.854 |

Final test accuracy was **65.650% / 80.850%** for 1-shot / 5-shot. The
archived same-protocol dual reference is **67.100% / 82.304%**. Deltas are
-1.450 / -1.454 percentage points. The ranking loss is therefore negative in
this run. Its CPU smoke test and gradient checks passed, but the experiment
provides no evidence that query-level class competition improves this model.
The result and logs are preserved and this direction should not be reused as
a baseline.

## 2026-12-23 — Velocity-magnitude residual for normalized motion matching

### Pre-implementation record

- Failure mode. `MULTI_VELOCITY` forms frame differences and immediately applies
  feature normalization. This preserves motion direction but discards the norm of
  the temporal change. The negative class-competition run reached only 65.854%
  at 30k and 65.650/80.850 final 1/5-shot, so a new loss is not a useful rescue.
  The prior dual model also has a direct representation gap because two actions
  can have similar change directions at different speeds.
- Hypothesis. Add an independent residual matcher over scalar speed sequences
  computed from normalized frame features. Match log-scaled speed profiles at
  velocities 1 and 2 with bidirectional OTAM. Preserve the existing direction
  matcher and learn a small residual gate. This uses information currently
  removed by `_motion_features` without changing the base or multi-velocity
  outputs.
- Prior directions checked. Existing `MULTI_VELOCITY` already matches normalized
  directions. Ordered-local-relation motion magnitude was tested and negative,
  but it operates on a different relation branch. Motion-guided token selection,
  trajectory geometry, temporal alignment, support aggregation and cross-
  attention branches are recorded as negative or unresolved. No prior branch
  adds a scalar speed-profile residual to the active multi-velocity matcher.
- Literature context. MPL, CVPR 2026, reports match-guided prototypes and a
  cross-shot temporal aggregator. This experiment adopts neither component. It
  tests the narrower representation hypothesis that discarded temporal-change
  magnitude complements direction matching.
- Base / branch. Exact `4179edae8b906ef691e6b1dba82ad65fc815c99e` three-module
  ablation base. New branch `codex/main-old-velocity-magnitude-fusion`.
- Changed files. `models/base/adapter.py`, `runs/train_net_few_shot.py`, full
  candidate YAML and this ledger. The new branch is disabled unless its config
  block is enabled.
- Config. `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE.yaml`.
  Output `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE`.
  Seed 18, 30,000 training tasks, validation every 10,000 tasks, test episode
  seed 2026 and final 1/5-shot tests of 10,000 episodes each. The legacy test
  loader is used for training-time checkpoint selection.
- Expected comparison. Match the archived dual-module reference under the same
  protocol, 67.100/82.304 or the corrected three-module archive when available.
  Expected evidence is raw 10k/20k/30k validation, final 1/5-shot accuracy,
  fusion gate, speed-profile diagnostics and decode failures. Status planned.

### 2026-12-24 — Correct the support-label mask and retest the saved weights

Original run at e6b1c3b completed 30,000 tasks with training-time 1-shot
59.662 / 65.326 / 65.982% on the legacy test-list route. The 1-shot test
logged 66.026%. The 5-shot test failed on a length-5 mask for 25 supports.
The speed matcher overwrote per-video labels with unique class IDs. This
also misassigned shuffled 1-shot supports during training and evaluation.
Status unresolved. Preserve the original logs and best checkpoint.

Repair the mask in models/base/adapter.py on the same experiment branch
and compare grouped prototypes to manual class means. Test only, with
config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_TEST.yaml
and output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_TEST.
Keep seeds 18 and 2026, 10,000 episodes each for 1-shot and 5-shot.
The user requested reuse of the original checkpoint. Retest results
describe corrected inference with weights trained under the original bug.

#### Corrected checkpoint-only retest result — 2026-12-24

The support prototype bug was fixed by preserving `unique_labels` while using
the original per-video `labels` for boolean masks. A synthetic test confirmed
that shuffled 1-shot and 5-shot support videos produce the same logits as the
unshuffled episode, with maximum numerical difference below 1e-6.

No training was rerun. The original checkpoint
`output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE/checkpoints/checkpoint_best.pyth`
was loaded strictly with no unmatched keys. Test-only config:
`config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_TEST.yaml`.
Output:
`output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_TEST`.

Corrected checkpoint-only test results were 66.084% 1-shot and 81.176% 5-shot,
using 10,000 episodes per shot and episode seed 2026. These scores describe
inference after correcting the matcher, while the checkpoint was trained with
the original buggy matcher. They must not be treated as a clean retrained
candidate result. Recounted on 2026-12-25. The test log contains 69 'Error at decoding'
records (13 direct records for 113474.webm plus 56 episode retries, 14 in
1-shot and 55 in 5-shot). The archived dual test had the same counts.
No checkpoint load mismatch was reported. Status: diagnostic, unresolved.

#### 2026-12-25 — Archive original training and verify the diagnostic comparison

Original e6b1c3b training logged one start and 150 ordered 200-task reports
through 30,000, with no NaN or restart. The best checkpoint was saved at 30k.
The original console preserves the 5-shot mask exception. The separate b16f966
retest finished with exit code 0. Its 66.084 / 81.176% trails the 019bfb2 dual
67.100 / 82.304% by 1.016 / 1.128 percentage points. Only 9 / 7 of 24 classes
improved. The magnitude gate was 0.028387 / 0.022647 / 0.022014 at 10k / 20k /
30k. Correcting inference alone added 0.058 points on 1-shot. The training
misassignment prevents a verdict on correctly trained magnitude matching.
Preserve the original train.log, test.log and console.log. No weights archived.

## 2026-12-25 — Retrain with correct support labels in the velocity magnitude matcher

- Base 4179edae8b906ef691e6b1dba82ad65fc815c99e on codex/velocity-magnitude-label-fix-retrain.
  Prior records ce9af9c7db0350c2e6f0e925bc26aed427c54c34 on codex/main-old-velocity-magnitude-fusion.
- Failure mode. Replacing shuffled support labels with sorted class indices
  misassigned 1-shot prototypes and caused a mask length mismatch at 5-shot.
  The b16f966 inference fix left the original training gradients unchanged.
- Hypothesis. Using the true per-video labels throughout optimization may
  let the existing speed residual contribute useful class evidence.
  This is a controlled rerun of the mechanism described on December 23.
  The audit of refs, model, configs, logs and ledger found the original run,
  its checkpoint retest, ordered relation magnitude, cross attention and
  class competition. No fresh corrected magnitude training was found.
- Files. Reuse models/base/adapter.py and runs/train_net_few_shot.py from
  ce9af9c. Preserve docs/three_module_ablation_results.md and update
  docs/innovation_history.md. Only the output path changes in the original
  full training configuration.
- Configured in config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_RETRAIN.yaml
- Output in output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_RETRAIN
- SSv2-Full, seed 18, 5-way 1-shot, 30000 training tasks, both training
  and testing enabled, no automatic resume or prior experiment weights.
  Evaluate every 10000 tasks on the legacy test loader (test_few_shot.txt).
  This selection is not independent validation. Keep the same short-clip
  sampling limitation. Test checkpoint_best.pyth on 10000 episodes per shot,
  episode seed 2026, shots [1, 5]. Target GPU 1 in tmux d2st:magnitude-fix.
- Compare against 019bfb2 dual TASK_MATCH + MULTI_VELOCITY, training-time
  61.164 / 66.256 / 67.202% and final tests 67.100 / 82.304%. The earlier
  66.084 / 81.176% retest is diagnostic only. Check gate evolution, decoding
  retries, input order, starts and final iteration counters before interpretation.
  Status unresolved pending execution and complete logs.

#### 2026-12-27 — Completed corrected retraining on SSv2-Full

Run f93151a waited for GPU 1, then ran on December 25 from 14:43:07 to
22:37:29 CST with exit code 0. The command in the d2st environment was
`python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_VELOCITY_MAGNITUDE_LABEL_FIX_RETRAIN.yaml`.
The launcher and text logs are archived in the output directory above.
Keep the weights on the server only.

| Run | 10k | 20k | 30k | 1-shot test | 5-shot test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual baseline 019bfb2 | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% |
| Original weights, corrected inference only (ce9af9c archive) | — | — | — | 66.084% | 81.176% |
| Corrected training and inference f93151a | 61.088% | 66.350% | 67.258% | 67.002% | 81.864% |

- The resolved training configs for the dual baseline and retrain differ only
  in output path and the disabled cross-attention / added magnitude sections.
  Both use seed 18 and select the 30k best checkpoint on the legacy test
  list. The 10k interval scores and final tests share this split. Each final
  shot setting has 10,000 five-way episodes with episode seed 2026.
- One start and 150 ordered training reports through 30,000. Each of the
  three selection passes and two final tests has 50 ordered 200-task reports.
  Both test loads of checkpoint_best.pyth had zero unmatched keys. No NaN,
  infinite metrics, out-of-memory error or fatal exception was found.
- The config dumps both show SUPPORT_SHOT 1 because Config.dump serializes
  the original dictionary. Replaying _prepare_data without launching jobs
  confirmed runtime shots 1 then 5. Retry logs independently show 2 then 6
  sampled items per class including the query.
- Both runs logged 44 training/selection and 69 test decoding records
  (14 then 55). Each console shows 30 short-clip sampling ValueErrors
  (96464.webm and 113474.webm) and 83 retry UnboundLocalErrors.
  The cached path in get_seq returns index before assignment. The first
  failure can substitute a zero tensor. These shared limitations remain.
- The magnitude gate was 0.031727 / 0.026608 / 0.025677. The run did not
  log separate magnitude speed profiles. Gate values alone cannot isolate
  the branch contribution.
- Compared with inference-only correction, retraining gained 0.918 / 0.688
  percentage points. Compared with the dual baseline, it lost 0.098 / 0.440
  points (relative changes of -0.146% / -0.535%). Only 9 / 24 and 8 / 24
  classes improved respectively. In 5-shot, 15 of 50 corresponding 200-task
  windows improved, one tied and 34 declined.
- Verdict **negative** for adding the magnitude branch under this single-seed
  protocol. The 0.056 point edge at 30k did not carry over to either final
  test. Retain the dual baseline. A future controlled comparison should use
  consistent short-clip handling and independent checkpoint selection for both
  arms. The current run does not establish statistical significance.

## 2026-12-27 — Episode-conditioned soft keyframe weighting

- **Status before execution:** unresolved pending the matching training and test logs.
- **Base and branch:** exact three-module ablation commit `4179edae8b906ef691e6b1dba82ad65fc815c99e`; branch `codex/episode-keyframe-saliency`.
- **Failure mode:** uniform frame averaging in the Bi-MHM loss gives every sampled frame the same influence, although short action clips can contain redundant frames and a small number of transition or contact frames. Earlier hard Bi-MHM frame-selector pretraining and motion-guided patch-token selection were audited. Neither is an episode-conditioned soft frame weighting branch for the existing frame-distance loss.
- **Hypothesis:** a small selector can use support-class prototype affinity and local temporal novelty to produce episode-specific soft frame weights. Keeping every frame with a nonzero floor and initializing its score network to zero should preserve the uniform baseline at initialization while allowing the matching loss to emphasize frames that are more discriminative within the current episode. This tests frame selection without pretraining a second video encoder.
- **Literature checked:** the peer-reviewed ICCV 2021 paper *Adaptive Focus for Efficient Video Recognition* (AdaFocus) uses a lightweight policy to select informative spatial-temporal regions for efficient recognition. The transferable mechanism is lightweight content-adaptive selection. This implementation differs by retaining all frames, using only CLIP frame features plus two episode signals, and applying a normalized soft weight directly to the existing bidirectional frame matching distance. It is not a reproduction of AdaFocus and its reported results are not evidence for this repository.
- **Changed files:** `models/base/adapter.py` adds `D2STEpisodeKeyframeSelector`, weighted Bi-MHM distance, a residual logit gate, and entropy/max-weight buffers. `runs/train_net_few_shot.py` logs selector diagnostics. `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_KEYFRAME_SELECTOR.yaml` records the complete run protocol.
- **Config and output:** `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_KEYFRAME_SELECTOR.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_KEYFRAME_SELECTOR`.
- **Protocol:** SSv2-Full, seed 18, 5-way 1-shot training, 1 query per class, 30,000 training tasks, validation every 10,000 tasks, `TRAIN.ENABLE: true`, `TEST.ENABLE: true`, `AUTO_RESUME: false`; final test uses episode seed 2026, 10,000 episodes per shot, shots `[1, 5]`, GPU 1 in tmux session `d2st`. Validation is built through the legacy `test` loader route and is not an independent validation split. The run retains the repository's short-clip sampling behavior.
- **Expected comparison:** compare raw 10k/20k/30k validation and final 1-shot/5-shot test accuracy with the matched `TASK_MATCH + MULTI_VELOCITY` dual baseline at `019bfb2`, using the same seed, checkpoint selection, and episode protocol. Inspect selector gate, normalized entropy, maximum frame weight, starts, retries, and complete logs before interpreting any delta.

#### 2026-12-28 — Completed SSv2-Full run 781bd1a

Previous experiment records were saved in 6584877. This branch carries its
ledger and restores its three-module report unchanged. The run in the d2st
environment finished at 04:50:46 CST in tmux d2st:episode-keyframe.

| Run | 10k selection | 20k selection | 30k selection | 1-shot test | 5-shot test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual 019bfb2, WITHOUT_CROSS_ATTENTION | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% |
| Dual + soft keyframe weighting 781bd1a | 59.214% | 63.992% | 64.726% | 64.878% | 80.030% |

- Both training logs use seed 18 and 30,000 five-way 1-shot tasks. The only
  resolved configuration differences were the disabled cross-attention section,
  selector section and output path. Both selected the 30k checkpoint using
  the legacy test list, also used for final evaluation. Each test had 10,000
  episodes with one query per class and TEST.EPISODE_SEED 2026.
- Each run had one start, 150 ordered training reports, 50 ordered reports
  per selection pass and per test, two best-checkpoint loads with no unmatched
  keys, finite metrics and the launcher finish marker. Both test config dumps
  show the original SUPPORT_SHOT 1. Replaying _prepare_data gave runtime test
  shots 1 and 5. Retry samples contained 2 and 6 indices per class respectively.
  Scores above use the two val_epoch rows in each test.log.
- The candidate logged 47 training/selection decoding or retry records and
  14 / 55 in the tests. The dual logged 44 and 14 / 55. Console counts were
  32 vs 30 short-clip ValueErrors and 84 vs 83 cached-index UnboundLocalErrors.
  The two six-frame videos 96464.webm and 113474.webm can trigger zero
  substitution and retries under the shared eight-frame sampler.
- The selector added 66 trainable parameters including the gate. At 10k / 20k /
  30k the gate was 0.066339 / 0.086918 / 0.093880, normalized entropy was
  0.965078 / 0.994265 / 0.995228 and maximum weight was 3.825982 / 1.639785 /
  1.771111. These are last-episode snapshots. Entropy pools all support and
  query frames. The final snapshot is close to uniform, with no evidence here
  about the distribution over the full test set. The detached base logits in
  the residual allow training gradients to change even at uniform weights.
- Test changes were -2.222 and -2.274 percentage points (-3.311% and -2.763%
  relative). Of 24 classes, 7 improved and 17 declined at 1-shot. At 5-shot
  4 improved, 1 tied and 19 declined. Of 50 corresponding 200-episode windows,
  47 and 49 declined respectively. This is a descriptive single-seed comparison.
- Verdict **negative** for this soft weighting branch. Retain the dual model.
  All eight sampled frames still enter the encoder. This run leaves open whether
  choosing different frames from a larger candidate pool would help.

Original command in the server worktree, recorded for provenance only.
Use a new output directory for any rerun.

```bash
python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_KEYFRAME_SELECTOR.yaml 2>&1 | tee output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_KEYFRAME_SELECTOR/console.log
```

## 2026-12-28 — Input frame sampling by local motion within temporal segments

Previous archive d5b709f. Branch `codex/segment-motion-sampling` verified at
`4179edae8b906ef691e6b1dba82ad65fc815c99e` before carrying the records forward.
Status **unresolved** pending complete training and both tests.

- Failure mode. Reweighting eight already encoded frames cannot recover missed
  transitions. The soft selector scored 64.878% / 80.030%. The high-rate legacy
  sampler picks a random frame per fixed-width bin, discarding leftover frames.
- Hypothesis. Preserve all eight phases and favor local changes within each
  phase. Score up to four candidates per segment on a small luminance grid
  before CLIP. Compare short and wider temporal neighborhoods and subtract
  typical background change. Keep random exploration in training and choose
  deterministically in evaluation. Repeat nearest frames for clips shorter
  than eight. This changes short-clip handling and test randomness, so the
  comparison measures the complete sampling policy.
- Checked git history, configs, loaders, models, ledger and output logs.
  Earlier cached Bi-MHM anchor and learned phase-offset selectors (0346014
  lineage), patch selection (2e58b49), short-video fallback (71cd98c) and
  post-encoder weighting (781bd1a) differ from this parameter-free pixel score.
- Peer-reviewed sources, conference abstracts reviewed. [AKS, CVPR 2025](https://cvpr.thecvf.com/virtual/2025/poster/34055)
  balances query relevance with coverage. We enforce one frame per segment
  with no text query. [WFS-SB, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/38254)
  detects boundaries across scales in a query similarity signal. We use two
  temporal spans on pixels without wavelets, semantic encoders or adaptive
  clip budgets. Neither paper establishes a gain for SSv2-Full.
- Files include `datasets/base/base_dataset.py`, `datasets/base/segment_motion.py`,
  `tests/test_segment_motion.py` and the full configuration
  `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_SEGMENT_MOTION.yaml`.
  Output goes to `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_SEGMENT_MOTION`.
- SSv2-Full, 5-way 1-shot training, one query per class, seed 18, 30,000 tasks,
  no auto-resume. Train and test enabled. Every 10,000 tasks run 10,000
  selection episodes via the legacy test loader (test_few_shot.txt). Selection
  and final tests share the list. Evaluate checkpoint_best.pyth on 10,000
  episodes per shot, TEST.EPISODE_SEED 2026, shots [1, 5]. Target physical GPU 1
  in d2st:segment-motion. No changes to CLIP, matchers, optimizer or losses.
- Compare to the dual WITHOUT_CROSS_ATTENTION run at 019bfb2, selection
  61.164 / 66.256 / 67.202%, tests 67.100 / 82.304%. Require gains on both
  shots before considering a follow-up. Inspect decoding, ordered counters
  and checkpoint loads. A matched uniform candidate control would be needed
  to attribute any gain to the motion score alone.

Preflight on December 28. Four CPU tests passed, including synthetic local
change, temporal coverage, seeded exploration and short clips. The resolved
training config differs from 019bfb2 only in SEGMENT_MOTION and OUTPUT_DIR.
The loader returned 40 / 200 support frames and 40 query frames for 1 / 5
shots. On 64 test videos sampled without labels using seed 18, 31.125 frames
per clip were decoded on average. The CPU score uses a 32 by 32 luminance grid.
412 of 512 selections differed from center tie-breaking. Median decode and
selection time with an open reader was 16.8 ms. Both six-frame videos returned
indices [0, 1, 1, 2, 3, 4, 4, 5]. These checks do not measure recognition accuracy.
Physical GPU 1 was verified with PCI bus ordering before launch.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_SEGMENT_MOTION.yaml 2>&1 | tee output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_SEGMENT_MOTION/console.log
```

Launch confirmed for 11b0641 on 2026-12-28 at 09:34 CST. One training start,
physical GPU 1, 7,790,916 trainable parameters. At 200/30000 the training loss
was 9.800808 and training top-1 was 36.399999%. No validation or test claim.
The shell expanded the pipeline status before launch, so its exit-code output
is discarded. Verify completion from the launcher footer, ordered metrics and
checkpoint loads. The run-local summarize.py checks these after tee exits and
writes summary.json. It reproduced the archived d5b709f test metrics and
rejected a truncated log. Status **unresolved** while training.

#### 2026-12-28 — Completed input sampling run 11b0641, verdict **negative**

The run in d2st:segment-motion finished at 15:39:39 CST. The server retained
the best checkpoint. The command and full config are recorded above.

| SSv2-Full | 10k selection | 20k selection | 30k selection | 1-shot test | 5-shot test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual 019bfb2 | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% |
| Soft weights 781bd1a | 59.214% | 63.992% | 64.726% | 64.878% | 80.030% |
| Segment motion 11b0641 | 60.384% | 65.278% | 65.996% | 65.996% | 80.806% |

- The two final scores are separate 10,000-episode val_epoch rows in test.log
  in launcher order [1, 5]. Runtime shots were checked in preflight. Both
  loaded the 30k best checkpoint without unmatched keys. Single start, 150
  ordered training reports, 50 ordered reports per selection and test pass,
  normal finish marker, no nonfinite metrics, decoding errors or tracebacks.
  The exit status was unavailable as noted above.
- Both dual and candidate used 5-way 1-shot training, one query per class,
  seed 18, 30,000 tasks, evaluation every 10,000, episode seed 2026 and
  selection on the legacy test list. The 30k and 1-shot scores use the same
  list. The resolved training configs differ only in SEGMENT_MOTION and
  OUTPUT_DIR. Candidate selection, time bins, test determinism and short clip
  handling all changed together. This measures the total policy difference.
- Relative to soft weighting the gains are 1.118 / 0.776 percentage points.
  Relative to dual the changes are -1.104 / -1.498 points (-1.645% / -1.820%
  relative). 18 / 16 of 24 classes declined, with 16 declining on both.
  Of 50 corresponding 200-task reports, 42 / 43 declined. This single-seed
  result supports retaining the dual model. Statistical significance and
  generalization to an independent split remain unestablished.
- Linking the 2,857 test IDs to SSv2 annotations yielded one template per
  class. Throwing and letting fall (22) lost 5.635 / 8.500 points. Failing
  to fit an object (4) lost 6.602 / 7.084. Showing objects side by side
  (18) gained 6.283 / 2.782. Class accuracy does not identify confusions.
- Input diagnostic only. On the 2,856 test clips with at least eight frames,
  the fraction of successive selected indices exactly one source frame apart
  was 12.31% for deterministic motion selection. Simulated uniform sampling
  from the same candidates gave 7.28%, legacy fixed-width bins 4.85%
  (64 draws per clip with NumPy default_rng seeded by 18 + numeric clip ID,
  legacy draws first). Mean first-to-last coverage was 84.82% vs 82.61% for
  legacy. Multi-velocity offsets 1 and 2 index sampled positions. Irregular
  timing could affect these features, but the diagnostic cannot show causality.

#### Diagnostic for future work, no change to model or training

Used the archived dual checkpoint and 1,600 available cached validation videos
from ../d2st-val-geometry.zGKsDfan, frame seed 20261211 + index. The cache is
partial and prior diagnostics have used this split. No test predictions were
used to select pairs. With the original dual scorer, split the cache by row
[0,800) and [800,1600), with 12 classes per slice. For each shot setting use
2,000 five-way episodes per slice (2044 + episode index, one query per class).
Rank 66 unordered class pairs by reciprocal confusion count divided by the
number of directed opportunities in the first slice. The same count includes
both directions of a pair. In the second slice the top 10 accounted for
1,159/3,268 (35.47%) and 698/1,683 (41.47%) errors at 15.48% and 15.33% of
40,000 opportunities. Ranking by summed class-level marginal confusion rates
instead captured 24.27% and 29.11%. These repeated episodes share clips and
the label set. This is descriptive evidence for testing a curriculum, not
evidence of a gain on unseen classes.

- [P2A, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36274) motivates
  progressive hard negatives. A possible adaptation would sample confusable
  training class pairs from training-only statistics while preserving the
  original loss. Unlike a1f3f78 it would change which classes co-occur.
- [MPL, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36569) motivates
  neighboring-frame aggregation across shots. A support-only local alignment
  before prototype averaging would differ from per-video scoring in 80d4485
  and query-to-prototype temporal alignment. This targets 5-shot only.
  Both conference papers are peer-reviewed. Neither verifies these proposals.
## 2026-12-28 — Online hard class-pair episode curriculum

- **Status before execution:** unresolved.
- **Base and branch:** exact base `4179edae8b906ef691e6b1dba82ad65fc815c99e`;
  branch `codex/hard-episode-pair-curriculum`. Previous records commit `16a1062`.
- **Observed failure:** soft weighting and motion-selected input frames both
  underperformed the dual baseline. A diagnostic on an existing 1,600-video
  validation feature cache found that ten reciprocal class pairs selected on
  one 800-video half accounted for 35.47% of 1-shot and 41.47% of 5-shot errors
  on the other half, at about 15% of pairwise opportunities. This validation-only
  analysis is exploratory and did not establish a test-set effect.
- **Hypothesis:** random 5-way episodes may underexpose the model to training
  categories that it confuses. Use the first 5,000 training episodes to collect
  online prediction confusions from training labels only. From 5,001 through
  15,000 assign 20% hard slots, then 30% through task 30,000. Randomize
  slot locations with seed 18. Use cumulative training mistakes and pair
  opportunities. Every 200 observed episodes, keep pairs seen together at
  least ten times with at least one confusion. Weight by squared reciprocal
  error rate smoothed toward the global error rate with a 20-exposure prior.
  The parent selects pairs for upcoming tasks. Prefetch can delay feedback
  by a few tasks. Empty pools fall back to random. Sample the other three ways
  uniformly. All per-class support/query counts, clips and original CE losses
  stay fixed. Validation and test sampling bypass this curriculum.
- **Prior work checked:** fetched all refs and audited the ledger, code, logs,
  and configs. Class competition loss `a1f3f78` altered logits/loss within an
  episode. Episode label propagation `c3ee167` is inference refinement.
  Earlier online/scalar balance directions are recorded separately. This
  experiment changes training episode class co-occurrence, not matcher or loss.
- **Literature:** peer-reviewed [Protect to Adapt, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36274)
  uses a ranked negative-prompt curriculum to enlarge decision margins in
  few-shot action recognition. Transferable concept is progressively exposing
  the learner to difficult negatives. This implementation uses only real
  training labels and observed training errors to construct class pairs. It
  adds no generated language, prompt branch, model parameters or loss.
  Paper results are not evidence for this repository.
- **Changed files:** `datasets/base/builder.py`, `datasets/base/hard_episode_pairs.py`,
  `datasets/base/few_shot_dataset.py`, `runs/train_net_few_shot.py`,
  `tests/test_hard_episode_pairs.py`, and complete config
  `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS.yaml`.
- **Output:** `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS`.
- **Protocol:** SSv2-Full, seed 18, five-way one-shot training, one query per
  class, 30,000 tasks, validate every 10,000 tasks. Train and test enabled,
  auto-resume disabled. Final tests use 10,000 episodes per shot, episode seed
  2026, shots [1, 5]. Selection continues to use the legacy test loader
  (`test_few_shot.txt`), as does the comparison. GPU 1 in
  `tmux d2st:hard-pairs`.
- **Expected comparison:** dual baseline `019bfb2`, 10k/20k/30k
  61.164/66.256/67.202%, final 1/5-shot 67.100/82.304%. Use raw scores,
  confusion-pair coverage, schedule and complete logs. A single seed does not
  establish significance.

Preflight completed before launch. The full project config matched 019bfb2
after removing the output directory and training curriculum section. Four
tests passed. An isolated two-worker loader test used synthetic predictions
on 16 real training episodes with a compressed schedule and verified 8 random
and 8 forced episodes. Both test loaders bypassed curriculum sampling.
Expected cumulative forced counts are 0 / 2000 / 6500 at 5k / 15k / 30k.
The original short-clip fallback and retries are retained for parity.
The server queue in scripts/run_hard_pairs.sh waits for three idle GPU 1
checks, then executes the following in the d2st environment with PCI bus
ordering. The run-local summarize.py checks both tests and the schedule.
At preflight, no result had yet been established; the completed outcome is recorded below.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS.yaml 2>&1 | tee output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_HARD_EPISODE_PAIRS/console.log
```


#### 2026-12-29 Completed online hard-pair curriculum, verdict **negative**

The run completed at 02:16 CST on 2026-12-29 in `d2st:hard-pairs` on
physical GPU 1. `summary.json` reports complete status and passes its one-start,
training, selection, tests, checkpoint, finish, finite-metric, schedule and
exit checks. The launcher exit code is 0. The recorded split was 30,000
training tasks, three 10,000-task selection passes and 10,000 test episodes
for each shot, with episode seed 2026 and shots [1, 5]. Selection still used
the legacy test loader and `test_few_shot.txt`.

| SSv2-Full | 10k selection | 20k selection | 30k selection | 1-shot test | 5-shot test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual baseline 019bfb2 | 61.164% | 66.256% | 67.202% | 67.100% | 82.304% |
| Hard episode pairs ea1d092 | 61.212% | 66.196% | 66.776% | 66.622% | 81.738% |
| Difference, percentage points | +0.048 | -0.060 | -0.426 | -0.478 | -0.566 |

The training sampler reached 0 / 2,000 / 6,500 hard tasks at 5k / 15k / 30k.
At 30k it had recorded 29,018 mistakes over 600,000 pair opportunities and
1,226 unique eligible hard pairs. This confirms execution of the intended
schedule. It does not establish that the mined training pairs cover held-out
test errors. The result is negative relative to the stated baseline on both
final shot settings.

Post-run class audit corrected an earlier class-name interpretation. Class
IDs in the test log are local to the 24-way test split. Training IDs are local
to the 64-way training split. Joining `test_few_shot.txt` video IDs to the
official SSv2 annotation templates gives the following candidate per-class
accuracies. These are absolute accuracies, not deltas from baseline.

| Test template | 1-shot | 5-shot |
| --- | ---: | ---: |
| Dropping something onto something | 53.19% | 70.58% |
| Pretending to put something into something | 68.39% | 83.41% |
| Pretending to put something underneath something | 32.55% | 49.93% |
| Pretending to put something behind something | 49.40% | 64.14% |
| Dropping something next to something | 79.22% | 91.23% |
| Showing something next to something | 84.17% | 93.62% |

The test categories are a disjoint set from the 64 training templates. Thus a
test-local ID must not be interpreted as the same numeric training class ID.
The test log stores per-class accuracy only, not each query's predicted class
or video ID. These results do not establish whether underneath, behind and
dropping-onto errors are confused with one another. They suggest a shared
spatial-destination/terminal-relation difficulty, while the stronger into and
next-to controls show that this is not a blanket failure on all spatial
prepositions. This remains a hypothesis pending a test-set confusion matrix.

`summary.json` marks `review_errors: true`. The run has 112 decode error
records / tracebacks across training and tests, including repeated reports for
one test video. Logs are complete and the process exited successfully, but
these decode issues must remain disclosed. No video-level cause is inferred.


## 2026-12-29 Paired class-confusion diagnostic for spatial destination errors

- **Status:** unresolved, diagnostic harness being prepared.
- **Base and branch:** exact base `4179edae8b906ef691e6b1dba82ad65fc815c99e`; branch `codex/spatial-relation-confusion`; records carried from `735b424`.
- **Failure mode:** the completed hard-pair run has low candidate accuracy on test templates `Pretending to put something underneath something` (32.55 / 49.93%), `Pretending to put something behind something` (49.40 / 64.14%) and `Dropping something onto something` (53.19 / 70.58%) for 1 / 5 shot. Test categories are disjoint from training classes. Existing per-class logs do not say which wrong class was predicted. Do not infer mutual confusion from low per-class accuracy.
- **Diagnostic hypothesis:** some errors may exchange visually related destination relations among underneath, behind and onto. Test against into and next-to categories. If errors concentrate on other actions, reject this relation-specific hypothesis.
- **Prior directions checked:** hard class-pair curriculum `ea1d092` was negative overall. Existing instance spatial-attention ablation `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION_INSTANCE_SPATIAL_ATTENTION` is archived and not presumed effective. Prior relation modules are listed in earlier ledger entries. No new model mechanism is selected before pairwise errors are observed.
- **Changed files planned:** `runs/test_net_few_shot.py` will optionally write pairwise counts and directed opportunities, plus a full diagnostic config `config/ssv2_full/ViT_SSv2_full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC.yaml`. No training/model code changes in this diagnostic.
- **Config and output:** full config above; unique output `output/SSv2_Full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC`.
- **Protocol:** reuse exact same 2,000 deterministic test episodes (episode seed 2026) for each of shots [1, 5] and both baseline and hard-pair checkpoints. No training. The baseline checkpoint is the archived `WITHOUT_CROSS_ATTENTION/checkpoint_best.pyth`; confirm it matches the 019bfb2 reported result before use. Candidate checkpoint is from `HARD_EPISODE_PAIRS/checkpoint_best.pyth`. Save true test class, predicted class and co-occurrence opportunity counts. Report rows and columns by SSv2 annotation templates, not split-local numeric IDs.
- **Expected comparison:** paired class confusion rates for baseline versus hard-pair candidate, 1-shot and 5-shot. The diagnostic alone is not a model gain claim. GPU launch is deferred while both GPUs are occupied.


The optional confusion counter is implemented in runs/test_net_few_shot.py.
It records true-to-predicted class counts and directed co-occurrence
opportunities. config/ssv2_full/ViT_SSv2_full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC.yaml
keeps the complete baseline model and data configuration, enables train and
test in-file, and sets the diagnostic to 2,000 episodes per shot. Runtime
launch overrides disable training and use the two archived checkpoints.

The queue is running in tmux d2st:spatial-confusion. Its exact test commands
are issued by scripts/run_spatial_relation_confusion.sh. It waits for GPU 1
to report below 10% utilization and below 1,500 MiB, runs baseline then
hard-pair candidate, and uses separate output directories. The first check at
queue start saw GPU 1 at 29% and 10,074 MiB, so no inference had launched yet.


Queue launch recovery on 2026-12-29. The first queued attempt reached the
GPU-idle condition but failed before inference because noninteractive tmux did
not activate conda and python was not on PATH. No test process started. The
failed output at output/SSv2_Full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC/baseline
was retained. The queue now sources /opt/miniconda3/etc/profile.d/conda.sh,
activates d2st, and uses fresh output directories baseline_retry1 and
hard_pairs_retry1. The activation was checked with Python 3.10.20 and CUDA
availability true.


Scheduling adjustment on 2026-12-29. GPU 1 remained occupied at 95% and
about 10,266 MiB, while GPU 0 became idle at 0% and 2 MiB. Per the
server rule to default to GPU 1 when available, the diagnostic was moved to
free GPU 0. The waiting retry2 queue was stopped before it launched. The
script now uses CUDA_VISIBLE_DEVICES=0 and fresh baseline_retry3 /
hard_pairs_retry3 output directories.


Diagnostic config correction. The project Config applies command-line
overrides recursively while loading the base YAML, before custom top-level
keys are merged. This rejected command-line OUTPUT_DIR and custom confusion
path fields before inference. Two complete diagnostic YAMLs now contain their
own checkpoint, output path and confusion path. Runtime command only overrides
TRAIN.ENABLE, a base key. Config construction was dry-run successfully in d2st.
Prior retry3 produced no inference and is retained. Fresh retry4 outputs are
used.


Another preflight note. Config construction itself creates OUTPUT_DIR/checkpoints.
A dry-run left an empty baseline_retry4/checkpoints directory before launch,
so the no-overwrite guard correctly refused to reuse it. No inference started.
The per-checkpoint configs and queue now use fresh baseline_retry5 and
hard_pairs_retry5 paths.


The runtime false override was unsafe: this project's command-line parser keeps
override values as strings, so the non-empty string false evaluated true and
run.py entered training. That attempt was stopped at startup before any 200-step
report, and is not a diagnostic result. A dedicated runs/class_confusion_eval.py
now loads the complete config, sets the boolean TRAIN.ENABLE = False in memory,
and calls only test_few_shot for both shots. Fresh baseline_retry6 and
hard_pairs_retry6 outputs are configured.


#### Completed paired classification-confusion diagnostic

The diagnostic completed for both checkpoints and shots using 2,000 fixed
episodes per shot with episode seed 2026. CSV-derived class names use the
official SSv2 templates joined through test video IDs. Outputs are in
output/SSv2_Full_SPATIAL_RELATION_CONFUSION_DIAGNOSTIC/baseline_retry6 and
hard_pairs_retry6. The confusion TSVs report true class, predicted class,
misclassification count, co-occurrence opportunities and errors/opportunities.
The sample class totals below are 396 to 423 appearances per class across the
2,000 five-way episodes. These are diagnostic estimates, not the 10k final
benchmark or a significance test.

| True test class | Baseline 1-shot | Hard-pair 1-shot | Baseline 5-shot | Hard-pair 5-shot |
| --- | ---: | ---: | ---: | ---: |
| Dropping something onto something | 206/419 (49.2%) | 211/419 (50.4%) | 312/419 (74.5%) | 304/419 (72.6%) |
| Pretending to put something underneath something | 124/417 (29.7%) | 130/417 (31.2%) | 185/417 (44.4%) | 206/417 (49.4%) |
| Pretending to put something behind something | 173/396 (43.7%) | 189/396 (47.7%) | 239/396 (60.4%) | 271/396 (68.4%) |
| Pretending to put something into something | 298/423 (70.4%) | 290/423 (68.6%) | 351/423 (83.0%) | 365/423 (86.3%) |

The classification confusion hypothesis is supported for underneath versus
behind. True underneath was predicted as behind 19/70 = 27.1% of paired
opportunities in baseline 1-shot, rising to 24/70 = 34.3% in hard-pair 1-shot.
For 5-shot the counts were 21/70 = 30.0% and 24/70 = 34.3%. The reverse
direction, behind to underneath, was 15/70 = 21.4% and 14/70 = 20.0% at
1-shot, and 18/70 = 25.7% and 12/70 = 17.1% at 5-shot. The asymmetry matters.
The hardest underneath errors also went to picking up and lateral-motion classes.
Thus it appears the model often recognizes object manipulation but confuses
the destination relation or action outcome. This is based on predicted class
labels, not video-to-video confusion.

Dropping-onto has a different error profile. Its most common baseline 1-shot
errors were throwing in the air and letting it fall (19/73 = 26.0%), pretending
to put into (17/78 = 21.8%), and dropping next to (16/72 = 22.2%). At 5-shot
the largest were throwing/falling (18/73 = 24.7%) and dropping next to
(16/72 = 22.2%). It does not primarily confuse with underneath or behind.
Pretending-into was a stronger control at 70.4%/83.0% baseline and was most
often confused with failing to fit, not with underneath. A single blanket
spatial-relation tweak would therefore not address all three classes equally.

The hard-pair candidate did not reliably reduce the key relation confusions.
Underneath-to-behind rose in both shots. Dropping-onto-to-next-to rose slightly
at 1-shot (16/72 to 19/72) and fell at 5-shot (16/72 to 14/72). For the most
frequent dropping-onto error to throwing/falling, 1-shot rose 19/73 to 23/73,
while 5-shot fell 18/73 to 17/73. These 2k-episode differences are descriptive.

**Targeted next direction:** add one lightweight, support-conditioned
terminal-relation comparison that explicitly compares the query's last sampled
frames to support examples' end-state features, while preserving the existing
appearance and temporal matcher and original episodic CE loss. Give particular
attention to separating under/behind/into relations, but measure dropping-onto
against throwing/falling and dropping-next-to as its own error group. The
training classes are disjoint from test classes, so do not add test-class-ID
weights. Use coarse relation supervision derived only from the training class
templates if needed, and report it as compositional supervision. Prior instance
spatial attention and fixed-grid spatial pattern experiments were negative, so
this must be a small paired ablation and must demonstrate improvement on the
identified pairwise errors as well as both aggregate shot metrics.

Two launch attempts before retry6 did not produce diagnostic results. The first
lacked conda activation. The next exposed config-parser override behavior and
was stopped immediately after accidental training startup. Both attempts were
retained in queue logs; no completed experiment is claimed from them. Retry6
used the dedicated test-only runner, d2st environment, GPU 0 (GPU 1 remained
busy), and succeeded. Existing short-video decoder traceback for test video
113474.webm recurred, as in the prior training/test logs.


## 2026-12-29 Terminal-state episodic matching

- **Status before execution:** unresolved.
- **Base and branch:** exact base `4179edae8b906ef691e6b1dba82ad65fc815c99e`; branch `codex/terminal-state-matching`; records carried from `13f7612`.
- **Observed classification errors:** paired 2,000-episode diagnostics found underneath-to-behind errors at 19/70 and 21/70 pair opportunities in baseline 1/5-shot, respectively. Dropping-onto errors primarily went to throwing/falling and dropping-next-to. Into was a stronger control. Per-class candidate and baseline accuracy, and all rates, are recorded in the previous ledger entry.
- **Hypothesis:** classifying a clip partly by the mean feature of its last two sampled frames will help compare the query terminal state with support examples, especially for simulated underneath versus behind outcomes. It may also help separate onto from next-to or throwing/falling, though these may require motion cues. This is a generic support-conditioned class score with no test-class IDs.
- **Prior work checked:** fixed-grid spatial pattern, instance spatial attention, segment motion, keyframe selector and hard class-pair curriculum are documented above. They were negative overall. This experiment adds only a two-frame endpoint comparison, without changing frame sampling, backbone, matcher, optimizer or episodic CE loss. The 2k confusion diagnostic is descriptive evidence, not a gain claim.
- **Mechanism:** average the final two normalized temporal features per support class and query, compute cosine similarity, scale by 16, and fuse as a learned residual with alpha initialized to -4. It adds one scalar parameter and operates on existing frame features.
- **Changed files:** `models/base/adapter.py`; complete config `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE.yaml`; output `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE`.
- **Protocol:** SSv2-Full; seed 18; 5-way, 1-shot training with one query per class; 30,000 tasks; selection every 10,000 tasks; 10,000 test episodes per shot; episode seed 2026; shots [1,5]; GPU 1 in tmux d2st. Training selection still uses the legacy `test_few_shot.txt` loader. Compare to dual baseline 019bfb2 with matching protocol. Require both-shot aggregate comparison and targeted confusion rates.
- **Expected comparison:** baseline test 67.100% / 82.304%; candidate change must reduce underneath-to-behind errors without trading off the main dropping-onto confusion group and improve or preserve both aggregate shot scores. One seed is exploratory.


GPU scheduling update on 2026-12-29. The original terminal-state queue was
waiting on GPU 1 and had not started training. The user reported GPU 0 free.
I stopped the waiting queue before any training process and created a complete
GPU0 config with output output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0.
The original untouched output remains reserved for the aborted queue record.
The new launcher checks GPU 0 and uses the d2st environment.

### GPU 0 outcome (2026-12-29) — negative

Run source a7d233c. Full config `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0.yaml`. Output `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0`. Command in d2st (historical, do not reuse the output):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TERMINAL_STATE_GPU0.yaml
```

| SSv2-Full, seed 18 | legacy 10k | 20k | 30k | best test 1-shot | best test 5-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual 019bfb2 | 61.164 | 66.256 | 67.202 | 67.100 | 82.304 |
| Terminal a7d233c | 60.130 | 66.288 | 66.820 | 66.990 | 81.342 |

Percent accuracy, same protocol as planned except GPU. Selection reuses the legacy test route. Both use the last selected checkpoint. Test changes -0.110 / -0.962 pp. One run cannot establish significance. One start, sequential 150 train, 3 x 50 selection and 2 x 50 test reports, finite metrics, best epoch index 2 restored twice without missing keys. Launcher reached completion, no separate exit code. Early tee failed to open console.log before directory creation, sibling queue.log retained. Decode errors 44 train / 69 test like the reference. Queue had 83 UnboundLocalError and 30 short-video ValueError traces. No decoder fix in this comparison.

Correction to hypothesis above. The scalar was omitted from trainable_markers in runs/train_net_few_shot.py. Its saved raw value remains -4 (sigmoid 0.017986), with 7,790,916 tunable parameters. Shared features still receive gradients. This tests a fixed residual and does not validate the intended learned gate.

| Test class ID | Dual 1/5 (%) | Terminal 1/5 (%) |
| --- | --- | --- |
| 12 pretend underneath | 33.255 / 48.051 | 32.081 / 45.420 |
| 10 pretend behind | 45.976 / 62.120 | 44.000 / 59.566 |
| 3 drop onto | 53.478 / 71.449 | 53.430 / 69.807 |
| 19 show empty | 45.186 / 63.619 | 49.686 / 67.537 |
| 11 pretend into | 68.388 / 82.783 | 72.310 / 84.888 |
| 20 spill behind | 64.202 / 81.703 | 59.102 / 75.152 |

The three target recalls all fell. Global final-frame averages may capture visible outcomes but lose evidence during approach or withdrawal. This is a hypothesis. The candidate's test log lacks predicted classes, so directed error changes are unresolved.

Separate exploratory CPU probe using the existing dual features (1600 val clips, two disjoint 800-video halves sharing 12 classes, 2000 five-way episodes per half and shot, seed 2044 + episode index, one query per class). First episode parity checked per half and shot. Fixed gate added to dual logits on identical episodes. This is not a switch-off ablation of the trained terminal checkpoint. Counts below are correct / 10000 per half.

| shot | dual | frames 1–2 | 4–5 | 7–8 | 4–5 alone | 7–8 alone |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6763,6732 | 6756,6717 | 6762,6732 | 6764,6723 | 6162,6133 | 5927,5801 |
| 5 | 8377,8317 | 8381,8322 | 8386,8323 | 8383,8320 | 7969,7849 | 7657,7572 |

Tail corrected 39 / 35 and broke 47 / 26 predictions (1 / 5 shot). Middle corrected 42 / 37 and broke 43 / 22. Small and inconsistent net effects. No evidence for simply increasing the terminal weight.

## 2026-12-29 Midpoint ablation of two-frame state matching

- Status unresolved. Branch `codex/midpoint-state-gpu0` created and verified at `4179edae8b906ef691e6b1dba82ad65fc815c99e`. Records from 061991d. Three-module report restored from 56a4784.
- Failure and hypothesis. Both simulated placement classes and drop-onto lost recall with the frozen terminal residual. The location cue may occur before the hand withdraws. The mean of frames 4 and 5 could retain it. This fixed midpoint is a proxy, with no explicit contact detection. The cached dual probe above favors the middle over the tail as a standalone score on both halves, but shows little net gain in fusion. This motivates one exploratory trial only.
- Audit. Fetched refs and compared logs, code, config, ledger and history including a0d45d4, 781bd1a, 11b0641 and 13f7612. Reuse the two-frame cosine residual with scale 16. Shift the window and correct its gate training. No new sampler, attention module, class-specific weights or change to the dual path, optimizer, decoder or CE losses. This is a location ablation of the same mechanism. [I2ST, arXiv 2503.14430](https://arxiv.org/abs/2503.14430) motivates checking foreground evidence lost in global features. Its text-guided instance segmentation is absent here. That limitation remains and the prior soft region pilot is separate. No paper result is evidence for the midpoint choice.
- Files. `models/base/adapter.py`, `runs/train_net_few_shot.py`, `runs/test_net_few_shot.py`, `runs/state_diagnostics.py`, `tests/check_midpoint.py`, `runs/queue_midpoint_gpu0.sh`. Full config `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_MIDPOINT_STATE_GPU0.yaml`, fresh output `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_MIDPOINT_STATE_GPU0`.
- SSv2-Full, seed 18, 8 frames, 5-way 1-shot training with one query/class for 30000 tasks. Best checkpoint from 10000-task intervals on legacy test_few_shot.txt, not independent validation. Both train and test enabled, auto-resume off. Episode seed 2026, tests [1,5] with 10000 episodes each. GPU 0 only, tmux d2st, d2st environment.
- Compare against 019bfb2 (67.100 / 82.304) and 061991d (66.990 / 81.342). Require both aggregate metrics preserved or improved vs dual and lower underneath-to-behind error without worsening drop-onto to throwing/falling or next-to. Record reverse confusions too. Compare first 2000 episodes to 13f7612 only if opportunities agree. Within the same new checkpoint compare midpoint, branch off and tail at the same learned weight. These are inference contrasts only. Cross-run differences also include training the gate. No test-time selection.

- Additional reading before implementation. [STAR, arXiv 2605.13202](https://arxiv.org/abs/2605.13202), preprint abstract, considers sparse temporal evidence via frame-level semantic alignment and multi-frequency refinement. We test only a fixed local window alongside full-clip matching. There are no language features, Mamba or changes to frame selection.
- Preflight on CPU in d2st. Full Config parser and train/test schedule checked. Synthetic shuffled 1/5-shot inputs passed formula comparisons, branch-off parity and directed-error counts. Real optimizer after freezing updated the scalar from -4 to -3.998 on the first synthetic step, with 7,790,917 tunable parameters. These are implementation checks. No training accuracy is inferred. GPU 0 occupied at preflight. Queue waits for two idle checks 30 seconds apart, creates a new directory and runs once. Inspect the sibling .queue.log for start and exit status.
- Queue command in the server repository and underlying training command (do not run both or reuse an output)
```bash
tmux new-window -d -t d2st -n midpoint-gpu0 -c "$PWD" 'bash runs/queue_midpoint_gpu0.sh'
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_MIDPOINT_STATE_GPU0.yaml
```

### 2026-12-30 GPU 0 result — negative

Run 5c0fbf2, config and command as above. Completed train and both tests on the same legacy test-loader selection protocol, seed 18, 30,000 training tasks, 10,000 episodes per shot, episode seed 2026. Selection is not independent of test. Single-seed comparison.
- Legacy selection at 10k/20k/30k (%) 60.106001, 65.530001, 66.554001. Best saved epoch index 2. Train log had one start, sequential 150 reports and 3 x 50 selection reports. Two sequential sets of 50 test reports, finite logged metrics. Decoder errors 44 / 69 (train / test), as in the baseline.
- Test top-1 1/5 (%) dual 019bfb2 67.100 / 82.304, trained midpoint 66.402 / 81.490, changes -0.698 / -0.814 percentage points. Gate 0.017986 initially, 0.058940 at best checkpoint. Same checkpoint, midpoint off 66.310 / 81.430, tail 66.306 / 81.292. Midpoint vs off corrected 369 / 215, broke 323 / 185 in 50,000 queries per shot. This measures direct inference impact only. Training effects remain in shared features.
- Recall (%) dual to midpoint 1/5. Pretend underneath 33.255 / 48.051 to 29.591 / 43.636. Pretend behind 45.976 / 62.120 to 46.506 / 63.422. Drop onto 53.478 / 71.449 to 52.899 / 69.855. Underneath 5-shot had 14 fixes and 14 regressions vs off, 929/2129 correct either way.
- Directed errors per co-occurring opportunity in all 10k episodes (off to mid). Underneath to behind 96 to 91 of 372 (1-shot), 110 to 111 of 372 (5-shot). Reverse 86 to 79 and 62 to 62 of 372. Drop onto to throwing/falling 115 to 112 and 124 to 119 of 389. Drop onto to next to 107 to 107 and 76 to 76 of 364.
- First 2000 episodes per shot vs archived 13f7612 dual, all pair opportunity counts match. Underneath to behind 19 to 16 and 21 to 27 of 70. Reverse 15 to 14 and 18 to 7 of 70. Drop onto to throwing/falling 19 to 22 and 18 to 22 of 73. Drop onto to next to 16 to 22 and 16 to 16 of 72. Small descriptive subsets. No consistent resolution of the target errors.
- Fixed global temporal averaging plus one shared scalar gives little direct leverage over these relation errors. This does not identify where spatial or temporal evidence is lost. Retire the fixed two-frame variant as a main candidate.

## 2026-12-30 Frozen relative patch motion on SSv2 validation

- Status unresolved. Branch codex/relative-patch-val at verified 4179edae8b906ef691e6b1dba82ad65fc815c99e, previous records 1a4d3f7. No model fitting at this stage. Use dual 019bfb2 best WITHOUT_CROSS_ATTENTION checkpoint from the legacy test-list selection protocol. Evaluation is restricted to val_few_shot.txt, 1926 clips across 12 classes. This validation set has been explored before. No final test claims.
- Failure mode. Underneath to behind persisted on 107/111 midpoint 5-shot errors across all three scoring modes. Drop onto to throw/fall persisted on 115/119. The location of a global two-frame average had little influence. Those are test observations and will not define validation labels or rules.
- Hypothesis. Relative changes between moving and nearby reference patches, conditioned on their spatial offset, carry evidence beyond local appearance. Compare A frozen dual, B dual plus local patch appearance, C dual plus relative motion, D same as C with correspondence between patch location and displacement shuffled within each transition. This is a proxy for relations, without instance labels or depth.
- History audit. Fetched refs, reviewed models, configs, output records and ledger for cf84f40/08cdd55 trajectory geometry, ordered local OTAM, 2x2 patterns, e41f432 soft instance regions, keyframe and midpoint ablations. Test dense short-range patch correspondence without learned point tracks, isolate its spatial arrangement with a matched randomization, and compare paired errors before any new training.
- Sources reviewed. Peer-reviewed [MPL, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36569) motivates explicit query-support matching. Here the pretrained prototype is retained, without learned prototype refinement. [Trokens, arXiv:2508.03695](https://arxiv.org/abs/2508.03695) preprint describes inter-trajectory relations. Use adjacent-frame displacement differences with fixed spatial bins instead of a tracker, learned tokens or long trajectories. No external results imply a gain here.
- Files runs/relative_patch_val.py, runs/relative_patch_scores.py, scripts/run_relative_patch_val.sh, config/ssv2_full/ViT_SSv2_full_RELATIVE_PATCH_VAL_GPU0.yaml. New output output/SSv2_Full_RELATIVE_PATCH_VAL_GPU0. Seed 18, frame seed 20261211 + clip index, shuffle seed 7301, episode offsets 2026, 12026, 22026 plus seed 18 and task index. For each offset and shot [1,5], 2000 five-way episodes, one query per class. Fixed shared draws, paired counts and class confusion per arm. GPU 0. No legacy training loop or selection in this probe. Standard full config retains both enable flags, 30k budget and 10k selection interval for provenance. Dedicated evaluation entry only.
- Decision. Require C above A/B/D on both shots in aggregate and consistent positive C-A across all offsets, check class concentration and paired corrections/regressions. No optimization on test IDs. If unsupported, stop before full training. A later training experiment requires its own base branch and fresh output.

Predeclared scoring. Hook the final ln_post for all 196 spatial tokens before CLS selection. Store 2x2 pooled appearance vectors and two motion descriptors per transition. B uses symmetric patch nearest-neighbor cosine over corresponding frames. C uses mutually weighted local correspondences (radius 3, temperature 0.05), relative velocity signed and absolute moments in eight directional sectors and two distances up to six patches, weighted by faster vs slower motion. D permutes displacement locations separately for each clip and transition. Match descriptors by corresponding transition and average per-shot scores. Each branch adds 0.10 times the dual logit spread after within-query standardization. No learned parameters. The old trajectory matcher smoothed propagated tracks over neighbors. Here pair direction and range are retained, with no propagation. Validation-only sampling uses rounded uniform repeated frame indices if a video is shorter than eight frames and rejects empty tensors. Counts logged. The private loader list has validation IDs only. Inputs checked disjoint from train/test. Command from repository root in d2st
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/relative_patch_val.py --cfg config/ssv2_full/ViT_SSv2_full_RELATIVE_PATCH_VAL_GPU0.yaml
```

### 2026-12-30 validation outcome, e675a4f

Completed on GPU 0 with one launch, exit 0 and 1926 clips. The validation-only short-clip fallback was applied as logged below. For each draw the native dual model and vectorized score agreed on the first episode. Every TSV was checked against the summary and validation label order. No training or final test performed.

Wed Dec 30 11:46:47 2026 encoded 1926 of 1926 short {1653: 6}

Correct predictions out of 10000 per row. A dual, B appearance, C relative, D shuffled. Fixes and regressions compare C to A.

| Shot | Offset | A | B | C | D | Fixes | Regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026 | 6755 | 6739 | 6737 | 6746 | 114 | 132 |
| 1 | 12026 | 6870 | 6871 | 6869 | 6873 | 111 | 112 |
| 1 | 22026 | 6829 | 6818 | 6794 | 6811 | 108 | 143 |
| 5 | 2026 | 8421 | 8423 | 8388 | 8370 | 92 | 125 |
| 5 | 12026 | 8370 | 8386 | 8351 | 8345 | 103 | 122 |
| 5 | 22026 | 8336 | 8321 | 8302 | 8296 | 88 | 122 |

1-shot A/B/C/D (%): 68.180 / 68.093 / 68.000 / 68.100. C fixes 333, regressions 387. Class-wise C minus A correct counts {0: -18, 1: 8, 2: -28, 3: 0, 4: -8, 5: -4, 6: 14, 7: -2, 8: 6, 9: -3, 10: -5, 11: -14}.
5-shot A/B/C/D (%): 83.757 / 83.767 / 83.470 / 83.370. C fixes 283, regressions 369. Class-wise C minus A correct counts {0: -35, 1: 19, 2: -62, 3: 2, 4: 10, 5: -10, 6: 25, 7: 2, 8: -13, 9: 5, 10: -14, 11: -15}.

Verdict negative. Fails the predeclared joint criterion. Stop before 30k training. Repeated episodes share clips. This pilot does not estimate generalization to test classes or the effect of a learned relation model.

## 2026-12-30 Layer and patch correspondence diagnostic

- Status unresolved. Exact base 4179edae8b906ef691e6b1dba82ad65fc815c99e verified for codex/patch-layer-audit. Records fb34e30 match the negative fe733b7 ledger. No joint training. The previous frozen relative-motion score failed vs dual on both shots. Earlier trajectory, soft-region and midpoint work and the code/configs/logs for fe733b7 were checked. This is an assay of the same matcher, not a new model.
- Question. Is adjacent-frame displacement from intermediate blocks more faithful than the final ln_post patch features? Use the frozen 019bfb2 dual checkpoint, selected via legacy test loader. Only val_few_shot.txt clips, exact ID and label checks and frame seed 20261211 + index as in fe733b7. Use one shared forward for layers 3/6/9/12 and final postnorm. Compare radius-3 mutual soft matches at temperature 0.05 against independent image-based correspondences. Report moving and static regions separately, with a stationary reference. Correspondence is not object identity or classification accuracy. Visualize selected transitions from a fixed subset. No label-dependent model or test-set tuning.
- Files runs/patch_layer_audit.py, runs/relative_patch_val.py and runs/relative_patch_scores.py (prior frozen validation utilities), scripts/patch_layer_audit.sh, config/ssv2_full/ViT_SSv2_full_PATCH_LAYER_AUDIT_GPU0.yaml. Unique output output/SSv2_Full_PATCH_LAYER_AUDIT_GPU0. GPU 0, seed 18. Budget 1926 validation clips x 7 transitions, zero training or classification episodes. Inherited full training/testing config kept for compatibility, dedicated entry only. No selecting a checkpoint or testing in this run. Images and feature caches stay local to the user.

Image reference: 16x16 zero-mean normalized luminance matches at stride 4 within three patches. Require std >0.04, similarity >=0.80, runner-up gap >=0.05 outside the immediate 3x3 candidates and return error <=4 px. Moving >=8 px and static =0 px. Report endpoint error in patches and hit rate within 8 px. Panels show strongest accepted movement in the first eligible clip per 120-index interval, independent of model errors. Results reflect textured regions with unambiguous local appearance, not ground-truth tracks. Run in d2st with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/patch_layer_audit.py --cfg config/ssv2_full/ViT_SSv2_full_PATCH_LAYER_AUDIT_GPU0.yaml

### 2026-12-30 outcome, frozen layer audit 5675f15

GPU 0 completed with exit 0. All 1926 validation clips, seven frame transitions each, seed 18. Short clips with repeated sampling: {'1653': 6}. All six estimators compared at identical accepted positions. No supervised training or test scores. Pixel errors are distances to the texture reference. One patch spans 16 px.

| Region | Layer | Windows | Mean error (pixels) | Within 8 px (%) | Clip-averaged error (pixels) |
| --- | --- | ---: | ---: | ---: | ---: |
| moving | L3 | 102652 | 12.506 | 49.57 | 14.156 |
| moving | L6 | 102652 | 12.612 | 46.98 | 14.344 |
| moving | L9 | 102652 | 15.182 | 35.30 | 16.473 |
| moving | L12 | 102652 | 16.254 | 28.63 | 17.407 |
| moving | post | 102652 | 16.337 | 29.92 | 17.486 |
| moving | zero | 102652 | 18.586 | 16.83 | 19.830 |
| static | L3 | 239895 | 0.006 | 99.99 | 0.045 |
| static | L6 | 239895 | 0.232 | 99.17 | 0.383 |
| static | L9 | 239895 | 1.791 | 94.77 | 2.419 |
| static | L12 | 239895 | 3.721 | 87.06 | 4.898 |
| static | post | 239895 | 2.787 | 90.76 | 3.934 |
| static | zero | 239895 | 0.000 | 100.00 | 0.000 |

For 1909 clips with accepted moving points, L3 beats post-normalized features on 1655 clips. Descriptive best of the three intermediate layers. Clip averaging gives each clip equal weight.

Status unresolved for action recognition. Image matches are proxies limited to textured, locally unambiguous patches. No annotated object identity, depth, or class-performance claim. The spatial matching screen remains negative. No 30k launch. Images remain on the server and in the local visualization folder.

## 2026-12-30 Joint layer-3 relation matching

- Status unresolved. New branch codex/l3-relation-joint verified at 4179edae8b906ef691e6b1dba82ad65fc815c99e. Records 748cfac. User authorized one joint training trial after the layer audit, despite negative fe733b7 frozen final-patch pilot.
- Problem. Simulated underneath vs behind and dropping onto vs next to or throwing/falling persist with global midpoint and tail fusion (1a4d3f7, 061991d). Frozen final features did poorly on relative motion. Layer 3 was closer to an image texture reference (12.51 vs 16.34 pixels on moving windows), which does not demonstrate object identity or class accuracy. Hypothesis: classification gradients through layer-3 mutual correspondence, a learned directional relation projection and scalar gate can make relative motion complementary to layer-12 global semantics.
- Fetched refs and reviewed history/configs, source, archived results and ledger. Prior cf84f40/08cdd55 used propagated smoothed tracks. e41f432 learned spatial regions, fe733b7 used fixed relative motion and a fixed final-layer score. Here the unpooled 14x14 layer-3 tokens receive gradients through adjacent-frame matches. Use signed and absolute relative flow over eight directional sectors and two radial ranges, learned encoding of transitions, ordered cosine matching averaged over shots and a sigmoid gate. Keep global TASK_MATCH and MULTI_VELOCITY unchanged. Evaluate branch-off and shuffled flow at the same weights without extra backbone passes. The trial tests the combination, not attribution to layer choice alone.
- Literature reviewed. [Trokens, arXiv:2508.03695](https://arxiv.org/abs/2508.03695) preprint motivates relative motion between trajectories. Here no external tracker or semantic point sampler. [MPL, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36569) peer-reviewed abstract motivates explicit query-support matching. We average learned transition similarities across shots without its prototype refiner. Neither result establishes a gain here.
- Files models/base/adapter.py, models/base/l3_relation.py, runs/train_net_few_shot.py, runs/test_net_few_shot.py, runs/state_diagnostics.py, tests/check_l3_relation.py, scripts/run_l3_relation.sh. Full config config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_L3_RELATION_GPU0.yaml. Fresh output output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_L3_RELATION_GPU0. GPU 0, tmux d2st, conda d2st. No warm start from the dual checkpoint. Original pretrained CLIP with baseline freezing policy, same decoder and losses.
- SSv2-Full seed 18, 8 frames, 5-way 1-shot train, one query per class, 30000 tasks, selection every 10000 tasks via legacy test_few_shot.txt (not independent validation). Best checkpoint then 10000 episodes per shot [1,5], episode seed 2026. Compare to dual 019bfb2 67.100 / 82.304 and first 2k directional error counts from 13f7612 after opportunity checks. Require no loss on either shot and improved relation errors without degrading dropping confusions. Same-checkpoint comparisons measure inference contribution only. Single seed exploratory.
- Run once from repository root using scripts/run_l3_relation.sh. Underlying command
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_L3_RELATION_GPU0.yaml
```

### 2026-12-31 joint training result — negative

Run source 447fa1d, command, output and config above. GPU 0 finished 2026-12-30 19:40 CST, exit 0. Single launch, 150 ordered train reports, 3 x 50 ordered selection reports, 2 x 50 ordered test reports, finite logged values. Both tests restored the selected checkpoint (index 2). The checkpoint also loaded strictly for the post hoc audit. Decoder error counts 44 in train.log and 69 in test.log were the same as dual. Pre-existing short-video handling and legacy test-list selection remain limitations. Single seed 18. The selection numbers are not independent validation.

| SSv2-Full % | selection 10k | 20k | 30k | test 1-shot | test 5-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| dual 019bfb2 | 61.164 | 66.256 | 67.202 | 67.100 | 82.304 |
| L3 joint | 61.168 | 66.016 | 66.862 | 66.750 | 81.790 |
| same L3 weights, relation off | | | | 66.702 | 81.794 |
| same L3 weights, shared shuffled positions | | | | 66.760 | 81.784 |

Changes vs dual -0.350 / -0.514 pp. Gate sigmoid at selection points 0.026291, 0.022175 and 0.021703. On 50000 queries per shot, activation vs off changed 363 / 157 predictions, corrected 145 / 61 and broke 121 / 63. Relative to shared shuffle, 174 / 64 changed with net -5 / +3 correct. Off retains joint-training effects, so these contrasts cannot identify a causal training effect. Each count and denominator checked against prediction rows for 552 directed pairs per shot per period.

| Test ID | dual 1 / 5 | L3 1 / 5 |
| --- | --- | --- |
| 3 drop onto | 53.478 / 71.449 | 48.841 / 67.971 |
| 12 pretend underneath | 33.255 / 48.051 | 32.879 / 48.567 |
| 10 pretend behind | 45.976 / 62.120 | 45.494 / 61.301 |
| 11 pretend into | 68.388 / 82.783 | 70.301 / 84.266 |
| 19 show empty | 45.186 / 63.619 | 47.412 / 65.119 |
| 17 remove to reveal behind | 77.313 / 89.922 | 73.564 / 87.683 |

All 10k episodes, directed error counts off → learned → shuffled (1 / 5 shots). Underneath to behind 97→96→97 / 111→111→111 of 372. Reverse 84→85→85 / 78→78→77. Drop onto to throw/fall 97→97→97 / 110→111→111 of 389. Onto to next-to 96→95→95 / 75→77→76 of 364. Of 1059 / 663 wrong drop-onto predictions, 1043 / 653 had the same wrong class in all three modes. On the first 2000 episodes, all pair opportunities match archived dual 13f7612. Dual to joint underneath to behind 19→17 / 21→22 of 70, reverse 15→17 / 18→13. Onto to throw/fall 19→23 / 18→22 of 73, onto to next-to 16→15 / 16→17 of 72. No consistent improvement.

Post hoc validation score and margin checks. Reuse val_few_shot.txt, the archived 748cfac sampler and batched dual score, with separate fixed frames (20261211 + index), 1926 validation clips including one short clip resampled as in the prior validation screen. Three sets of 2000 5-way tasks per shot (offsets 2026, 12026, 22026 plus seed 18). No parameter fit. Predictions and native logits agreed within tolerance on the first episode per set. For reproduction with the saved checkpoint present, from the repository root in d2st
```bash
out=output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_L3_RELATION_GPU0
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -u "$out/val_margin_audit.py" "$out"
```

- Raw validation top-1 (%), 1 / 5. Branch alone 23.440 / 27.900, before encoder residual 23.413 / 27.723, shared shuffle 22.937 / 25.980, independent per-clip shuffle 22.743 / 25.707, reversed support transitions 22.007 / 23.763. Off 68.787 / 83.957, full 68.807 / 83.960, with only base subtraction 68.773 / 83.963. Weighted branch within-query class score spread divided by off score spread (ratio of means) 1.495% / 0.646%. This excludes the subtraction of the common base term in fusion.
- Bottom 10% off top-two margins, conditional on true class among top two. Off 1153/2134 and 1378/2445, using relation alone for the same two choices 1118/2134 and 1294/2445. It corrected 531 / 539 but broke 566 / 623. These diagnostics do not support overriding the dual score on ambiguous queries. They are exploratory on repeated clips, not final test claims.
- Decision. Retire the current shared global relation histogram as a default addition. Before more full runs, test whether support-conditioned selection of moving regions and retaining which reference region they approach can resolve close decisions. The fixed sector aggregation loses patch identities and averages all seven transitions. This is a hypothesis only. [MPL, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36569) motivates conditioning correspondence on the support/query match. [Trokens, arXiv:2508.03695](https://arxiv.org/abs/2508.03695) preprint motivates selecting relevant points before measuring relations. Neither constitutes evidence of improvement here.

## 2026-12-31 L3 relation auxiliary episode classification (B)

- Status completed, mixed. Branch codex/l3-relation-aux-ce checked at 4179edae8b906ef691e6b1dba82ad65fc815c99e, records 2cdc6d4. Restore A source from 447fa1d after recording the plan. User authorized a full train and both tests. No warm-start, region selection, change to inference scores, new parameters, or learning-rate search.
- Failure mode. A (2cdc6d4) test 66.750 / 81.790 vs dual 019bfb2 67.100 / 82.304. Relation-only validation 23.440 / 27.900 on the archived 1926-video diagnostic, and final gate 0.021703. Relation gradients from the fused decision are scaled by that gate. Hypothesis: applying episode cross-entropy directly to the unscaled-by-gate relation scores can improve discrimination on confused actions and complement the dual path. It can also disturb shared adapters. This is an ablation of supervision.
- Audit. Checked server refs against a fresh client fetch of 2cdc6d4, git log --all, existing configs, code, outputs and ledger for relation/auxiliary supervision, including cf84f40, fe733b7, 748cfac, 447fa1d, hard-pair curriculum and class competition. The baseline 64-way global classification loss and an additional five-way relation objective differ in labels and parameters. [Deeply-Supervised Nets, AISTATS 2015](https://arxiv.org/abs/1409.5185) motivates companion supervision on intermediate representations. Here we use the existing support-conditioned score without a new classifier. [MPL, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36569) motivates compatibility of features and query-support matching. No prototype refiner here. Neither paper establishes the effect of this loss in D2ST.
- Single intervention. Fused episodic CE + 2 * global 64-way CE + 0.05 * relation episodic CE. Use local target_labels in sorted support-label order and the same scale 16 as A, before sigmoid gating. Fixed 0.05 is an exploratory coefficient chosen to provide a direct gradient without assigning the new task equal loss weight. The branch shares layers 1-3 with the main path. Existing accumulation and optimization kept. Track raw auxiliary CE, standalone branch accuracy and relation-only test predictions alongside learned/off/shuffled modes. These diagnostics do not select checkpoints.
- Files models/base/adapter.py, models/base/l3_relation.py, runs/train_net_few_shot.py, runs/test_net_few_shot.py, runs/state_diagnostics.py, scripts/run_l3_aux_ce.sh, tests/check_l3_relation.py, tests/check_l3_aux_ce.py. Full config config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_L3_AUX_CE_GPU0.yaml. Fresh output output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_L3_AUX_CE_GPU0.
- SSv2-Full, seed 18, 8 frames, 5-way 1-shot train with a single query per class, 30000 tasks, auto-resume off. Selection every 10000 tasks on fused scores via legacy test_few_shot.txt route, not independent validation. Test best checkpoint for [1,5] at 10000 episodes each, episode seed 2026. GPU 0 in tmux d2st with d2st conda. Compare both aggregate shot accuracies vs A and dual, off vs learned corrections/regressions, underneath/behind directions, onto to next-to and throwing/falling at common opportunity counts. Compare branch-only validation with A only on the same separate validation protocol. Do not infer improvement from auxiliary CE alone. Seed 18 exploratory.
- Launch once via scripts/run_l3_aux_ce.sh. Underlying command
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_L3_AUX_CE_GPU0.yaml
```

### B results, 2026-12-31

- Completed once on GPU 0 (08:57–14:55 CST, queue exit 0). Training source 61621ae. All 150 training, 150 selection and 100 formal test progress reports checked in order, with no duplicate start or nonfinite metric. Both tests loaded checkpoint_best.pyth from epoch index 2. Selection still uses the legacy test list. Formal test uses 10000 five-way episodes per shot, 50000 queries per shot, fixed episode seed 2026. The table reports top-1 in percent.

| Run | Selection 10k | 20k | 30k | Test 1-shot | Test 5-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual 019bfb2 | 61.164 | 66.256 | 67.202 | 67.100 | 82.304 |
| A 2cdc6d4 | 61.168 | 66.016 | 66.862 | 66.750 | 81.790 |
| B full | 60.008 | 66.526 | 67.542 | 67.500 | 82.188 |
| B relation off | — | — | — | 67.506 | 82.184 |
| B shared spatial shuffle | — | — | — | 67.490 | 82.184 |
| B relation only | — | — | — | 24.334 | 26.698 |

- **Mixed**. Relative to A, B gained 0.750 / 0.398 percentage points. Episode ids, truths and candidate lists align. B fixed 3925 / 2580 errors and broke 3550 / 2381 correct predictions. Relative to dual, B gained 0.400 and lost 0.116 points (+200 / -58 correct). Dual has aggregate class results here, so the latter differences are counts without paired inference. Only one training seed. No evidence yet of a reproducible trade-off.
- The final gate was 0.023936. Off to full changed 52 / 21 predictions, fixed 19 / 8 and broke 22 / 6. A off scored 66.702 / 81.794. Most of the gain over A remains with the branch disabled at inference. Changes to the shared representation during training are plausible. These controls do not establish spatial reasoning.

Post hoc class breakdown, raw correct counts. The last row includes the other 21 classes.

| True class | Queries per shot | Dual 1 / 5 | A 1 / 5 | B 1 / 5 |
| --- | ---: | ---: | ---: | ---: |
| 20 spill behind | 2137 | 1372 / 1746 | 1335 / 1726 | 1325 / 1654 |
| 10 pretend behind | 2075 | 954 / 1289 | 944 / 1272 | 912 / 1204 |
| 17 remove to reveal behind | 2054 | 1588 / 1847 | 1511 / 1801 | 1529 / 1768 |
| Remaining classes | 43734 | 29636 / 36270 | 29585 / 36096 | 29984 / 36468 |

- For these three classes combined B lost 148 / 256 correct predictions vs dual, and gained 348 / 198 elsewhere. B with relation disabled got 3770 / 4626 correct on the three classes vs full 3766 / 4626. Repeated queries include only 17, 23 and 88 distinct source clips available respectively. The grouping is exploratory and must not drive test-class-specific rules.
- Directed errors A → B over all episodes (1 / 5 shots) when the alternative was offered. Spill behind → pour out 163→170 / 106→143 of 367, reverse 61→69 / 24→29. Pretend behind → pretend into 91→96 / 70→92 of 363, reverse 39→67 / 24→32. Remove to reveal → pull left to right 34→48 / 12→26 of 368. In 5-shot the direct correct-to-this-error vs this-error-to-correct transitions were 54 vs 14, 21 vs 7 and 15 vs 2 respectively. Remaining changes include switches between wrong answers.
- Underneath → behind 96→95 / 111→112 of 372, reverse 85→86 / 78→75. Drop onto → next to 95→119 / 77→98 of 364, onto → throw and fall 97→101 / 111→101 of 389. The archived dual 13f7612 has a shorter comparison window. First 2000 episodes dual → B, 5-shot only, spill behind → pour out 19→34 of 72, pretend behind → pretend into 17→17 of 71, onto → next to 16→19 of 72.
- The 2-D relative motion bins pool across patch identities without explicitly tracking occlusion or which region is revealed. Loss of these cues is a hypothesis. Keep B as a candidate. Check paired training seeds against dual before changing fusion or supervision. Do not tune separate models by test shot.
- With pour out among the five candidates, correct spill-behind decisions A → B were 137→137 / 210→162 of 367. Without it they were 1198→1188 / 1516→1492 of 1770. This accounts for 48 of the 72 net 5-shot losses on that class vs A. The 5-shot counts were identical for B off. Other candidates also matter, e.g. even without pretend into, pretend behind lost 49 correct predictions (1069→1020 of 1712).
- Standalone B relation scores on the legacy selection list at 10k / 20k / 30k were 24.300 / 24.566 / 24.286%. They did not select the checkpoint.

### Separate B validation diagnostic

- Reused A's val_margin_audit.py from 2cdc6d4 in its archived output directory, with .cuda() and CUDA device literals changed to CPU and 8 Torch threads. Same val_few_shot.txt, 1926 distinct clips, frame seed 20261211 + index, and three sets of 2000 five-way episodes per shot with the same offsets as A. Loaded the best B weights strictly and checked native vs batched scores. No fitting or selection. CPU arithmetic may differ slightly from A's GPU run and the independent shuffle RNG differs.
- Raw 1 / 5 top-1 (%). B off 67.8467 / 83.1700, full 67.8400 / 83.1600, learned relation alone 22.7367 / 25.4833, before the learned residual 23.3833 / 27.5767, shared shuffle 22.3333 / 24.7300. A full 68.807 / 83.960 and relation alone 23.440 / 27.900 on this validation protocol. B trails A on both validation shots despite higher formal test scores. Weighted relation score spread relative to off was 0.262% / 0.128% for B, compared with 1.495% / 0.646% for A.
- On the bottom decile of off top-two margins with truth in the top two, off got 1099/2089 and 1347/2427 correct. Having the relation branch choose between those candidates gave 1078 and 1263 correct, fixing 487 / 572 and breaking 508 / 656 (net by 5-shot set -35, -29, -20). Actual fused B vs off across all 30000 queries fixed 13 / 4 and broke 15 / 7. The diagnostic gives no support for relying more heavily on this branch to break close ties.

## 2026-12-31 L3 training-only relation supervision vs matched controls

- Prepared, unresolved. Branch codex/l3-train-only created and verified at 4179edae8b906ef691e6b1dba82ad65fc815c99e. Records and B implementation from 93ad71a. The thesis tag and off-repo checkpoint remain the fallback. Preparation only, no scheduled training.
- Failure and hypothesis. In B, full test 67.500 / 82.188 vs off 67.506 / 82.184 and dual 67.100 / 82.304 under legacy test-list selection. On separate validation B trailed A. Inferring with the branch off cannot isolate the role of fusion during training. Test if retaining relation CE gradients in the shared early adapters while removing the entire gated residual throughout training preserves the 1-shot gain without hurting 5-shot. Do not change the MLP, weight schedule, sampling direction or add test-specific rules.
- Checked fresh refs, git log --all, configs, code, archived runs and ledger including c163ba2 (cross-attention gradient isolation), 748cfac (frozen patch matching), 2cdc6d4 (A), 93ad71a (B), 019bfb2 (dual). Deeply-Supervised Nets (AISTATS 2015, https://arxiv.org/abs/1409.5185) motivates companion objectives. MPL (CVPR 2026, https://cvpr.thecvf.com/virtual/2026/poster/36569) motivates compatibility between the matching and representation paths. Here early motion receives episodic targets without query-guided prototype refinement or extra inference scores. Trokens (preprint https://arxiv.org/abs/2508.03695) motivates relation features, no new point tracker here. These works do not establish gains in this setting.
- D dual, B original fused relation + 0.05 relation CE, C dual + 0.05 relation CE only. All use the original episodic loss plus 2 times global CE. D vs C isolates the training signal and B vs C isolates joint fusion. No auxiliary forward at evaluation for C. Record per-class predictions and directed errors for all groups. Measure main vs weighted auxiliary gradient norms and cosine on the shared block 3 adapter, plus relation score spread and correct-vs-strongest-other margin. No tuning on test classes.
- SSv2-Full, seed 18, 8 frames, 5-way 1-shot train, 1 query per class, 30000 episodes, accumulation 4, no resume. Selection at completed 10000/20000/30000 tasks on 10000 fixed 1-shot val_few_shot.txt episodes, highest top-1, earliest tie. Test best checkpoint on test_few_shot.txt, [1,5], 10000 episodes each. Episode offset 2026 plus seed 18. Legacy configs use the test route before the update. New configs use a held-out loader after the update and uniformly repeat short clips to 8 frames to avoid zero-width bins for 6-frame clips. Compare only the three matched reruns. Report both shot metrics separately, reserve claims of stability for paired seeds. No effects measured yet.

| Run | Complete config | Fresh output |
| --- | --- | --- |
| D | config/ssv2_full/ViT_SSv2_full_L3_D_DUAL_VAL18.yaml | output/SSv2_Full_L3_D_DUAL_VAL18 |
| B | config/ssv2_full/ViT_SSv2_full_L3_B_FUSED_VAL18.yaml | output/SSv2_Full_L3_B_FUSED_VAL18 |
| C | config/ssv2_full/ViT_SSv2_full_L3_C_TRAIN_ONLY_VAL18.yaml | output/SSv2_Full_L3_C_TRAIN_ONLY_VAL18 |

- Files models/base/{adapter,l3_relation}.py, datasets/base/{few_shot_dataset,base_dataset}.py, runs/{train_net_few_shot,test_net_few_shot,state_diagnostics}.py, tests/check_l3_train_only.py and scripts/run_l3_comparison.sh. Run one group per invocation in d2st on an idle GPU. The script must not queue runs during preparation.

Preparation checks (no training run). All three full configs parsed through Config and runs/run.py scheduled the train/1-shot/5-shot sequence in memory. All three use non-reentrant activation checkpointing to allow read-only gradient probes on block 3 Adapter.up (task 4 and every 200 tasks for B/C). Evaluation frame RNG is 20261211 + episode index, separate from class and clip sampling. Fixed the cached decoder fallback's undefined video index. All three use the same sampling and validation protocol. Earlier legacy metrics are historical context only.

- CPU checks passed in d2st, including disjoint video IDs (67013 train, 1926 val, 2857 test), repeatability for a sampled val and test episode and nonzero short clips from each split. A toy loop checked post-update selection and earliest tie handling. Random weights and synthetic episode features checked gradients, both shot paths, optimizer and diagnostic TSVs. No GPU memory or accuracy claim.
- From the repository root use bash scripts/run_l3_comparison.sh C --check for CPU preflight, or substitute D/B. Future GPU 0 invocation in a dedicated d2st window, one group at a time, is bash scripts/run_l3_comparison.sh C (D and B use the corresponding letter). Busy GPU or existing output causes immediate exit. Each invokes CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -u runs/run.py --cfg with the full path in the table. No queue started.

## 2026-12-31 — 3060 SSv2-Full frozen CLIP comparisons

Branch codex/3060-ssv2-frozen-comparisons. Verified base 4179edae8b906ef691e6b1dba82ad65fc815c99e, records 6bd18b17dfac5ead51b245129af272fdb3fdc593 carried by d3fa34e and 8d80e77. Existing learned frame selectors, dual and L3 matchers confound adaptation and distance. Compare ordered, unordered and mean matching with one fixed encoder and identical episodes. Hypothesis only, order may help for reversed actions. Checked fetched branches, configs, model code, logs and ledger including 5675f15 and 6bd18b1. No D2ST improvement or paper reproduction claimed.

| ID | Method | Full config | Output directory | Status |
|---|---|---|---|---|
| F01 | CLIP + squared Euclidean prototype | comparisons/ssv2.yaml | output/3060_ssv2_frozen_v1/proto | unresolved |
| F02 | CLIP + bidirectional OTAM | comparisons/ssv2.yaml | output/3060_ssv2_frozen_v1/otam | unresolved |
| F03 | CLIP + Bi-MHM | comparisons/ssv2.yaml | output/3060_ssv2_frozen_v1/bimhm | unresolved |

Files comparisons/{ssv2.yaml,extract.py,evaluate.py,run.sh}, docs/comparison_sources.md. Shared all-frame cache, no updates or training tasks, no selected checkpoint or legacy validation route. One held-out validation pass at 1 shot and final test at 1 and 5 shots, each 10000 episodes, 5 classes, one query/class. Seed 18 plus episode offset 2026 and frame seed 20261211 plus index per 6bd18b1. Repeated short clips. No zero replacements. Only within-suite comparisons. Full sources and implementation boundaries in docs/comparison_sources.md.

### 2026-12-31 — extraction interruption and fresh GPU 0 run

F01–F03 v1 unresolved. At f5c40cd, CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 python -u comparisons/extract.py comparisons/ssv2.yaml. Interrupted during validation feature extraction, last progress 900/1926. Driver reported GPU 1 at 96 C, fan 0%, software thermal slowdown active, maximum operating temperature 93 C. No complete cache, validation or test result. No resumption. Original log retained. Avoid GPU 1 pending cooling checks. A synthetic scorer test caught a missing return before evaluation, fixed and passed both shots.
F01–F03 v2, fresh output output/3060_ssv2_frozen_v2/{proto,otam,bimhm}, complete config comparisons/ssv2_gpu0.yaml, same protocol as above. Run bash comparisons/run.sh comparisons/ssv2_gpu0.yaml on GPU 0 with a temperature guard. Status unresolved.

### 2026-12-31 — GPU 0 duty cycle

F01–F03 v2 at 148bca7 interrupted at the 86 C guard after 400/1926 validation clips logged. No scores, unresolved. Logs and complete YAML preserved. F01–F03 v3 fresh run, same protocol, comparisons/ssv2_cooled.yaml, output/3060_ssv2_frozen_v3/{proto,otam,bimhm}. Pause GPU 0 workload at 79 C, continue at or below 72 C, abort at 86 C or sensor failure. Periodic feature shards, no v1/v2 reuse. Command bash comparisons/run.sh comparisons/ssv2_cooled.yaml. Status unresolved.

### 2026-12-31 — completed cache and separate CPU scoring

F01–F03 v3, ee1574f. Extraction complete, val 1926 clips / 91502 frames, test 2857 clips / 136385 frames. The 86 C automatic guard stopped GPU scoring before a validation score was written. No completed v3 test, unresolved. GPU processes for this run exited. Do not use the partial v3 predictions.
F01–F03 v4 CPU scoring from the two complete v3 caches only. Hashes in comparisons/ssv2_cpu.yaml. No training, checkpoint, score, partial trajectories or predictions reused. All methods in one new process, same episodic and frame protocol, FP32 matching on CPU. Script comparisons/score_cpu.sh, config comparisons/ssv2_cpu.yaml, output/3060_ssv2_frozen_v4_cpu/{proto,otam,bimhm}. Sampler matched 200 episodes per condition including labels and global frame indices against the reference sampler. Added comparisons/check_sampler.py, device selection to evaluate.py and cache verification. Status unresolved.

### 2026-12-31 — F01 / F02 / F03 completed and audited

Frozen SSv2-Full extraction ee1574f2a32fbe37b6e92f644360c17efe1a3ff6, final CPU scorer 8c014c8f9b6c0ebc4ff7f87fcb643910f6b2aa96. Exact command bash comparisons/score_cpu.sh comparisons/ssv2_cpu.yaml, cache from bash comparisons/run.sh comparisons/ssv2_cooled.yaml. Final outputs under output/3060_ssv2_frozen_v4_cpu. Separate validation and test lists, 10000 episodes per condition, no training or checkpoint selection. Correct counts out of 50000 per column with top-1 percent.

| Method / subdirectory | Val 1 | Test 1 | Test 5 | Status |
|---|---|---|---|---|
| F01 proto | 17081 (34.162) | 14563 (29.126) | 20987 (41.974) | complete, reference |
| F02 otam | 17360 (34.720) | 14922 (29.844) | 21341 (42.682) | complete |
| F03 bimhm | 17498 (34.996) | 14968 (29.936) | 21138 (42.276) | complete |

Verdict mixed. Both frame matchers outscored mean prototypes in this single run. Bi-MHM led OTAM by 46 correct answers at 1 shot and trailed by 203 at 5 shots. No claim about the full trained methods or stability. All six method logs ended COMPLETE. audit.log verifies every prediction count, class sampling, identical frame-index hashes across methods and disjoint split IDs. sampler.log checks 600 episodes against the archived loader. Each prediction TSV has 30000 data rows. No duplicate runs or non-finite scores in v4. V1–v3 interruptions retained separately. Consult docs/comparison_sources.md before quoting.
