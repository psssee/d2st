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

## Current proposed direction: episode representation separation

**Question:** has a training-only episode-level intra/inter-class
information-maximization or supervised-contrastive/prototype-margin loss been
implemented for the `TASK_MATCH + MULTI_VELOCITY` classifier representation?

**Audit conclusion: no exact implementation found.** The repository search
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

### 2026-12-08 — Late decay of episode representation loss

| Field | Record |
| --- | --- |
| Status | Completed; negative for the primary comparison, with duplicate-run contamination noted |
| Hypothesis | The fixed 0.1 auxiliary weight may compete with episodic classification late in training. Preserve its early strength and progressively reduce its contribution after task 20,000. |
| Prior evidence | Fixed-weight run rose from 65.848% at 20k to 66.466% at 30k, while the reference rose from 66.508% to 67.386%. The candidate's late gain was 0.618 points versus 0.878 for the reference. Its 20k validation was already 0.660 points below reference, so the hypothesis specifically concerns late-stage catch-up, not explaining the entire gap. |
| Base / branch | Local `main_old` at `6dc146a`; `codex/main-old-episode-representation-decay` |
| Changed files | `models/base/adapter.py`, `runs/train_net_few_shot.py`, dedicated SSv2 config, implementation notes |
| Config | `config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_DECAY.yaml` |
| Output | `output/SSv2_Full_TASK_MATCH_MULTI_VELOCITY_EPISODE_REPRESENTATION_DECAY` |
| Prior work checked | Branches, configs, and commit history contain the fixed-weight objective, with no prior taper of its coefficient found. |
| Protocol | SSv2-Full, training seed 18, evaluation episode seed 2026, 5-way/1-shot training, 30,000 tasks, evaluation every 10,000 tasks, temperature 0.07. The auxiliary weight is 0.1 through task 20,000, 0.05 at task 25,000, and zero at task 30,000. `TEST.ENABLE` is false for the first run. |
| Evaluation timing | The legacy training loop uses `test_few_shot.txt` for checkpoint selection. It evaluates before processing the numbered task, so the 30k score precedes the final task at weight zero. |
| Diagnostics | Log the unweighted episode contrastive loss and effective weight every training log interval. |
| Training result | Two overlapping launches appended to the same `train.log`. The readable sequences were Run A `59.566 / 65.644 / 66.426%` and Run B `57.978 / 65.626 / 66.476%` at 10k / 20k / 30k. The fixed-weight reference was `60.142 / 65.848 / 66.466%`. The coefficient diagnostics confirm weights of 0.1, 0.05, and 0.0 at 20k, 25k, and 30k. |
| Final test | The server's test-only run on 2026-12-10 loaded the shared `checkpoint_best.pyth` and scored **66.560% / 81.552%** for 1-shot / 5-shot, with 10,000 episodes per shot and episode seed 2026. The raw `test.log` and test-only config are in commit `19aeb2c`. The shared output path limits checkpoint provenance. |
| Verdict | Negative against the dual-module reference (67.426% / 82.338%), with deltas of -0.866 / -0.786 percentage points. The overlapping launches limit conclusions about the taper's effect relative to the fixed-weight loss. |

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
