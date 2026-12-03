# Assumption Ledger — TEAM-Inspired Pattern Adaptive Residual Gate
<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Which branch should be the base for the refactor | Current `codex/team-pattern-residual-rework`, preserving its completed residual-gate result as the direct control | interface | user |
| A-002 | Whether Pattern Token should replace or augment the original matcher | Keep Bi-MHM as the main logits and add a learned global gate times a detached-agreement per-query gate times `(pattern_logits - base_logits.detach())`; global `alpha=-4` initially (`weight≈0.018`) | semantic | default |
| A-003 | How to address the observed pattern-token collapse | Add a unit-scale auxiliary loss: `0.05 * mean(off-diagonal query-cosine^2)` plus `0.05 * mean(off-diagonal attention-overlap^2)` averaged over support and query episodes | semantic | default |
| A-004 | First-run evaluation protocol | Preserve the repository's existing 30k training and 10k checkpoint-evaluation protocol, with final TEST disabled; the loader names this checkpoint split `test_few_shot.txt` even though the config labels `TEST_SET: val` | semantic | prior user protocol + code audit |
| A-005 | How to make Pattern Token usage conditional | Compute centered-logit cosine agreement between Pattern Token and Bi-MHM per query; multiply the residual by `sigmoid(5 * (agreement - 0.5))` and a learned global gate | semantic | default |
| A-006 | How to prevent the adaptive gate from becoming unconditional | Add `0.001 * sigmoid(pattern_token_alpha)^2` to the auxiliary loss; retain `ALPHA_INIT=-4` and the same anti-collapse weights | semantic | default |
| A-007 | How to report adaptive gate diagnostics | Log the transformed gate means from the last forward episode as `*_last_episode`; do not present them as evaluation-wide averages | interface | default |

## Notes

- A-001 keeps the completed global-residual experiment available as the direct control. That branch is not modified.
- A-002 makes the new experiment test a complementary residual rather than another replacement of the baseline decision function.
- A-004 is retained for comparability with prior runs. The loader does not consume `TEST_SET` and uses `test_few_shot.txt` for `build_loader(cfg, "test")`; do not describe this as a clean validation split without changing the protocol.
- A-005 uses a detached agreement score for gating, so the gate selects when to trust the Pattern branch without creating a shortcut that optimizes the agreement statistic itself.
