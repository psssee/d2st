# D2ST Innovation History

Last full branch audit: 2026-12-07. Experiment ledger updated: 2026-12-10.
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

### 2026-12-10 - Class-conditioned temporal cross-attention matcher

| Field | Record |
| --- | --- |
| Status | Completed and evaluated on SSv2-Full; negative against the recorded reference |
| Failure mode | `TASK_MATCH` generates one query/episode temporal matching matrix shared by all candidate classes, while `MULTI_VELOCITY` adds ordered motion distances. A class-specific support-query relation may be missing when classes share similar global motion but differ in which frames correspond. |
| Hypothesis | A lightweight cross-attention branch that uses each class prototype's frame sequence as key/value for each query frame can produce class-conditioned frame evidence complementary to the shared task matcher and multi-velocity branch. It is initialized as a near-zero residual and does not alter the existing branches when disabled. |
| Prior work checked | Existing history covers shared task-aware matching, ordered multi-velocity matching, prototype calibration, class-conditional semantic motion, temporal alignment, support aggregation, relation matching, spatial patterns, motion token selection, visual prompts, and episode normalization. None implements a class-conditioned cross-attention residual over support prototype frames. |
| Literature basis | Cross-attention prototype matching is an established few-shot vision pattern. This implementation adapts that pattern to the existing D2ST frame-level episode representation rather than adding a second backbone or changing the dataset protocol. |
| Base / branch | Local `main_old` at `6dc146a`; `codex/main-old-class-conditioned-cross-attention` |
| Changed files | `models/base/adapter.py`, `runs/train_net_few_shot.py`, dedicated SSv2 YAML, this ledger |
| Config / output | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION.yaml`; `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CLASS_CONDITIONED_CROSS_ATTENTION` |
| Protocol | SSv2-Full, training seed 18, evaluation episode seed 2026, 5-way/1-shot training, 1 query/class, 30,000 tasks, validation every 10,000 tasks, `TRAIN.ENABLE: true`, `TEST.ENABLE: true`, 10,000 episodes each for 1-shot and 5-shot final testing. The training-time validation route read `test_few_shot.txt`, matching the reference protocol but preventing an independent held-out claim. |
| Result | Training validation was `61.894 / 65.340 / 66.492%` at 10k / 20k / 30k tasks. Final test was `66.440% / 81.036%` for 1-shot / 5-shot. Against the recorded reference `67.426% / 82.338%`, deltas were `-0.986 / -1.302` percentage points. The learned cross-attention fusion weight ended at `0.035901`, while its logit delta was `6.943669`, indicating a non-negligible branch that did not improve the episode classifier. |
| Run status / verdict | Completed with one training trajectory, one best checkpoint, two sequential shot-specific test passes, and no traceback, NaN, or out-of-memory error. `negative`. Do not spend another run tuning this exact branch before changing the matching formulation. |


### 2026-12-11 - Matched cross-attention training comparison

| Field | Record |
| --- | --- |
| Status | Completed and evaluated on SSv2-Full; positive against the matched control, but below the historical reference |
| Failure mode | The prior cross-attention checkpoint retained a 5-shot deficit with its residual disabled. In fixed-clip inference the original dual model scored 67.430 / 82.196, the candidate 66.604 / 81.182, and the candidate with its residual zeroed 66.328 / 80.896. Different training manifests and initialization draws confounded the earlier runs. |
| Hypothesis | Under identical starting weights and episodes, enabling the existing residual may change how the shared adapter and two matchers train. Compare both arms with the residual on as trained, then zero only the trained candidate residual on the same inputs to localize the difference. |
| Prior work checked | Reuses the class-conditioned cross-attention implementation from `d013186`. The fixed-clip diagnosis also measured a 5-shot loss from plain per-support mean/max in Bi-MHM. No new matcher or support aggregator is proposed. |
| Base / branch | Local `main_old` at `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad`; `codex/main-old-cross-attention-matched` |
| Changed files | `models/base/adapter.py`, `runs/train_net_few_shot.py`, `runs/test_net_few_shot.py`, `datasets/base/builder.py`, `datasets/base/few_shot_dataset.py`, `datasets/base/base_dataset.py`, two full SSv2 configs and this ledger |
| Configs | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CROSS_ATTENTION_MATCHED_CONTROL.yaml` and `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_CROSS_ATTENTION_MATCHED.yaml` |
| Output | `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CROSS_ATTENTION_MATCHED_CONTROL` and `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_CROSS_ATTENTION_MATCHED` |
| Protocol | SSv2-Full, model seed 18, training episode seed 1818, validation episode seed 2027, test episode seed 2026. 30,000 5-way/1-shot training tasks, validation every 10,000 tasks on `val_few_shot.txt`, final 1-shot/5-shot on `test_few_shot.txt`, 10,000 episodes per evaluation, no resume. Both arms use the same deterministic per-episode augmentation protocol and loader order. Legacy training still defaults to evaluating through the test route. |
| Result | Control validation was `60.652 / 67.708 / 67.960%` at 10k / 20k / 30k tasks. Cross-attention validation was `62.034 / 67.734 / 68.314%`. Control test was `66.140 / 81.148%` for 1-shot / 5-shot. Cross-attention test was `66.678 / 81.752%`, giving `+0.538 / +0.604` percentage points against the matched control. The cross-attention residual ablation inside the candidate checkpoint scored `66.390%` and `81.438%`, so the residual itself contributed `+0.288 / +0.314` points within the candidate model. It rescued 950 and 646 queries and broke 806 and 489 queries for 1-shot and 5-shot respectively. |
| Comparison | The only model/config intervention was enabling the existing cross-attention residual. Both arms used the same initialization hash, deterministic train/validation/test episodes, `val_few_shot.txt` for checkpoint selection, `test_few_shot.txt` for final testing, 30,000 training tasks, and 10,000 episodes per shot. The short-video interval sampler was fixed during this run to repeat the last frame when a video has fewer than 8 frames. |
| Historical comparison | Against the historical dual-module result `67.426 / 82.338%`, the matched control was `-1.286 / -1.190` points and the cross-attention arm was `-0.748 / -0.586` points. The matched comparison supports a positive contribution from cross-attention under this protocol, but does not establish a new best result over the historical run. |
| Run status / verdict | Completed with one clean training trajectory per arm, one best checkpoint per arm, sequential 1-shot and 5-shot tests, no traceback, no NaN, no decode error, and no missing checkpoint. `positive` against the matched control, `unresolved` for exceeding the historical reference. |
| Legacy protocol test | Existing final checkpoints were re-evaluated without retraining through the original test route. Both runs loaded `test_few_shot.txt`; `TRAIN.ENABLE=false`, `TEST.ENABLE=true`, and the fixed episode-transform opt-in was disabled. Control scored `66.052 / 81.198%` and cross-attention scored `66.506 / 81.516%` for 1-shot / 5-shot, giving `+0.454 / +0.318` points. These numbers are a test-only re-evaluation of the independently trained checkpoints, not a full legacy-protocol retraining with checkpoint selection on test episodes. |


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
