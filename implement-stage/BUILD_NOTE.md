# Build Note — TEAM-Inspired Pattern Adaptive Residual Gate

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | New branch and base commit recorded | `git merge-base --is-ancestor 7bf09bb HEAD` | MUST | ✅ |
| F1 | Bi-MHM preserved and Pattern Token residual becomes agreement-aware | `python -m py_compile models/base/adapter.py` | MUST | ✅ |
| F2 | Adaptive gate regularization connected to training | `python -m py_compile runs/train_net_few_shot.py` | MUST | ✅ |
| F3 | Focused matcher tests execute with gradients | `python -m pytest tests/test_team_pattern_matcher.py -q` | MUST | 🚧 |
| F4 | Dedicated full SSv2 training config | YAML protocol assertion | MUST | ✅ |

## Run record
- Branch base: `codex/team-pattern-residual-rework` at `7bf09bb`.
- The residual experiment is retained as the direct control for this adaptive-gate run.
- `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py tests/test_team_pattern_matcher.py` exited 0.
- YAML protocol assertions passed: TASK_MATCH, MULTI_VELOCITY and PATTERN_TOKEN_MATCH enabled; 30k train tasks; 10k eval interval; final TEST disabled; independent output directory.
- `git -c core.whitespace=cr-at-eol diff --check` exited 0.
- Focused pytest did not run locally because `pytest` and PyTorch are unavailable; server-side runtime tests remain required.
- The prior codebase's checkpoint-evaluation split (`test_few_shot.txt`) is intentionally unchanged for comparability; the `TEST_SET: val` field is not consumed by this training path.
- Two same-family assumption sweeps found an outdated control description and ambiguous gate-diagnostic semantics. The ledger was corrected and gate diagnostics are explicitly labeled as last-episode values; the review budget is exhausted, so final changes have deterministic checks only and the review remains provisional.
- `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py tests/test_team_pattern_matcher.py` exited 0.
- `yaml.safe_load` plus assertions for training enabled, 30k tasks, 10k validation interval, and final TEST disabled passed.
- `git -c core.whitespace=cr-at-eol diff --check` exited 0.
- Focused pytest did not run: the local Python environment has neither `pytest` nor `torch`.
- Protocol note: `runs/train_net_few_shot.py` builds checkpoint evaluation with `build_loader(cfg, "test")`; `datasets/base/few_shot_dataset.py` maps that to `test_few_shot.txt`, independent of `TEST_SET: val`. This is preserved for direct comparability, not relabeled as a clean validation split.
- Two same-family silent-assumption sweeps found missing ledger detail; the details were added. The sweep budget is exhausted, so those final edits have deterministic checks only and the review remains provisional.

## Deferred
- Full TEAM reproduction, multi-seed evaluation, and final TEST evaluation remain deferred until the first train/validation run shows recovery.

## Blockers
- Focused runtime tests remain required on the GPU server before starting the 30k experiment.
