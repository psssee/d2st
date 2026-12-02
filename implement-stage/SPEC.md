# Spec — TEAM-Inspired Pattern Residual Refactor

- Target: Preserve the existing Bi-MHM matcher as the base and use the TEAM-inspired pattern-token matcher as a gated residual, with an auxiliary anti-collapse objective.
- Inputs: Per-video frame-level CLIP CLS features shaped `(videos, frames, dim)` and support episode labels.
- Outputs: Class logits with the existing `(queries, ways)` contract; training-only pattern diversity loss and diagnostics; a dedicated SSv2 train-and-validate config.
- Success command: `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py tests/test_team_pattern_matcher.py` plus focused tests where PyTorch is available.
- Base commit: `62fc1c37cc866a8c2c47fe1bbefc4cc196377d2b` (`codex/main-old-team-pattern-matching`).
- Scope cuts: No change to TASK_MATCH/MULTI_VELOCITY algorithms, episode sampling, validation/test semantics, or pretrained backbone; this is not a claim of exact TEAM reproduction.
