# Spec — TEAM-Inspired Pattern Adaptive Residual Gate

- Target: Preserve the existing Bi-MHM matcher as the base and use the TEAM-inspired pattern-token matcher as a confidence-aware residual, with an auxiliary anti-collapse objective.
- Inputs: Per-video frame-level CLIP CLS features shaped `(videos, frames, dim)` and support episode labels.
- Outputs: Class logits with the existing `(queries, ways)` contract; training-only pattern diversity/gate regularization and diagnostics; a dedicated SSv2 training config with the existing checkpoint-evaluation protocol.
- Success command: `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py tests/test_team_pattern_matcher.py` plus focused tests where PyTorch is available.
- Base commit: `7bf09bb` (`codex/team-pattern-residual-rework`).
- Scope cuts: No change to TASK_MATCH/MULTI_VELOCITY algorithms, episode sampling, validation/test semantics, or pretrained backbone; this is not a claim of exact TEAM reproduction.
