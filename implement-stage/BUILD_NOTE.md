# Build Note — TEAM-Inspired Pattern Matching

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | Existing training entry point and baseline config identified | `git rev-parse --verify main_old` | MUST | ✅ |
| F1 | Pattern-token matcher with shape/gradient tests | `python -m pytest tests/test_team_pattern_matcher.py -q` | MUST | 🚧 |
| F2 | Opt-in base-matcher replacement integrated with existing fusion | `python -m py_compile models/base/adapter.py` | MUST | ✅ |
| F3 | Dedicated SSv2 train-and-validate config | `python -c "import yaml; yaml.safe_load(open('config/ssv2_full/ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY_TEAM_PATTERN.yaml'))"` | MUST | ✅ |

## Run record
- Branch base: `main_old` at `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad`.
- `py_compile` and YAML parsing passed.
- F1 is blocked locally because the Windows environment has neither `pytest` nor `torch`; the focused test file is included for the GPU environment.
- Config protocol check confirmed the training settings match `ViT_SSv2_full_TASK_MATCH_MULTI_VELOCITY.yaml`; final TEST is disabled and training validation remains enabled.

## Deferred
- Full TEAM reproduction and final test evaluation are outside this first training-only experiment.

## Blockers
- None yet.
