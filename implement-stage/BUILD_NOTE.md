# Build Note — Late Decay of Episode Representation Loss

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | Keep existing few-shot training entry point and output schema | `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py` | MUST | Syntax passed |
| F1 | Apply a bounded linear coefficient schedule by global iteration | Direct checks of schedule boundaries, disabled and constant weights, and invalid endpoints | MUST | Passed |
| F2 | Log raw auxiliary loss and effective coefficient | CPU PyTorch run of `train_epoch` with synthetic episodes and a toy model | MUST | Passed |
| F3 | Provide complete SSv2 config and dated ledger entry | Parsed YAML comparison against the fixed-weight experiment | MUST | Passed |

## Run record

- The synthetic run exercised the actual trainer function and contrastive loss. It checked coefficient logs, gradients with four-task accumulation, the zero endpoint, and the disabled loss path. Model and loader inputs were synthetic.
- No SSv2 training or final test was started during implementation.
- The intended server run is training with the existing validation every 10,000 tasks and `TEST.ENABLE: false`.

## Deferred

- User will run the experiment on the server and report the training log.
- Final test should be considered after inspecting training validation.

## Blockers

- The skill's reviewer routing helper was unavailable in the installed locations. The independent assumption sweep remains incomplete.
