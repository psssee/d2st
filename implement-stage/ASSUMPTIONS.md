# Assumption Ledger — TEAM-Inspired Pattern Residual Refactor
<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Which branch should be the base for the refactor | Current `codex/main-old-team-pattern-matching`, preserving its negative-result log and implementation | interface | user |
| A-002 | Whether Pattern Token should replace or augment the original matcher | Keep Bi-MHM as the main logits and add `sigmoid(alpha) * (pattern_logits - base_logits.detach())`, with `alpha=-4` initially (`weight≈0.018`) | semantic | default |
| A-003 | How to address the observed pattern-token collapse | Add a unit-scale auxiliary loss: `0.05 * mean(off-diagonal query-cosine^2)` plus `0.05 * mean(off-diagonal attention-overlap^2)` averaged over support and query episodes | semantic | default |
| A-004 | First-run evaluation protocol | Preserve the repository's existing 30k training and 10k checkpoint-evaluation protocol, with final TEST disabled; the loader names this checkpoint split `test_few_shot.txt` even though the config labels `TEST_SET: val` | semantic | prior user protocol + code audit |

## Notes

- A-001 intentionally keeps the failed implementation available as the direct control. The original branch is not modified.
- A-002 makes the new experiment test a complementary residual rather than another replacement of the baseline decision function.
- A-004 is retained for comparability with prior runs. The loader does not consume `TEST_SET` and uses `test_few_shot.txt` for `build_loader(cfg, "test")`; do not describe this as a clean validation split without changing the protocol.
