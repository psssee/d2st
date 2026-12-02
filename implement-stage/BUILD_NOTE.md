# Build Note — TEAM-Inspired Pattern Residual Refactor

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | New branch and base commit recorded | `git merge-base --is-ancestor 62fc1c3 HEAD` | MUST | ✅ |
| F1 | Bi-MHM preserved and Pattern Token exposed as a gated residual | `python -m py_compile models/base/adapter.py` | MUST | ✅ |
| F2 | Anti-collapse auxiliary loss connected to training | `python -m py_compile runs/train_net_few_shot.py` | MUST | ✅ |
| F3 | Focused matcher tests execute with gradients | `python -m pytest tests/test_team_pattern_matcher.py -q` | MUST | 🚧 |
| F4 | Dedicated full SSv2 training config | YAML protocol assertion | MUST | ✅ |

## Run record
- Branch base: `codex/main-old-team-pattern-matching` at `62fc1c37cc866a8c2c47fe1bbefc4cc196377d2b`.
- The original replacement experiment is retained as the direct negative control.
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
