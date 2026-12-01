# Spec — TEAM-Inspired Pattern Matching

- Target: Replace the baseline Bi-MHM distance with a global pattern-token metric for the SSv2 few-shot experiment, while retaining TASK_MATCH and MULTI_VELOCITY.
- Inputs: Per-video frame-level CLIP CLS features shaped `(videos, frames, dim)` and support episode labels.
- Outputs: Class logits with the existing `(queries, ways)` contract; a dedicated training config and focused matcher tests.
- Success command: `python -m py_compile models/base/adapter.py tests/test_team_pattern_matcher.py` plus focused tests where PyTorch is available.
- Base commit: `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad` (`main_old`).
- Scope cuts: No new loss, no text encoder, no patch-token pathway, no changes to episode sampling or evaluation semantics, no claim of exact TEAM reproduction.
