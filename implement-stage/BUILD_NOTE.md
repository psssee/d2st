# Build Note — Episode Representation Separation

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | Preserve the existing training entry point and matcher outputs | `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py` | MUST | ✅ |
| F1 | Expose pooled support/query episode embeddings | Static review of `ViT_CLIP.forward` output and tensor/label ordering | MUST | ✅ |
| F2 | Add weighted supervised contrastive loss to training only | Static review of train loss path and unchanged `eval_epoch` | MUST | ✅ |
| F3 | Add dedicated complete SSv2-Full config and innovation record | Inspect config diff and history row | MUST | ✅ |

## Run record

- Training and final testing were not started, per the user's experiment workflow.
- `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py` — exit 0.
- Python YAML parse + expected-config-switch assertions — exit 0.
- Derived-config comparison against the two-module reference — exit 0; only the auxiliary loss settings, first-run test switch, and output directory differ.
- `git -c core.whitespace=cr-at-eol diff --check` — exit 0.
- Initial silent-assumption sweep: `gaps` (one semantic omission and one stale row); both recorded/corrected in the ledger. Reviewer `/root/silent_sweep`, Codex subagent; exact model identity unavailable in the tool envelope. `review_independence: same-family`; `acceptance_status: provisional`.
- Follow-up silent-assumption sweep: `clean`; no remaining undeclared or stale rows. Same reviewer/session and same-family; `acceptance_status: provisional`.

## Deferred

- Execute train-time validation using the new config: user will run this on the server.
- Run final test only after training metrics justify it.

## Blockers

- None currently.
