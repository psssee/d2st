# Assumption Ledger — TEAM-Inspired Pattern Matching
<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Whether this is an extra branch or a replacement | Replace only base Bi-MHM logits; retain TASK_MATCH and MULTI_VELOCITY additive paths | semantic | user (prior direction approved) |
| A-002 | Which feature tokens feed the matcher | Final per-frame CLIP CLS features `(B,T,D)`; no patch tokens or second backbone | interface | default |
| A-003 | How to compare unordered learned patterns | Bidirectional nearest-token cosine distance, averaged over pattern tokens | semantic | default |
| A-004 | Whether to change optimization/evaluation protocol | Preserve training schedule and validation; disable final TEST for first training-only run | semantic | user |
| A-005 | Whether to implement all details from TEAM | Implement a clearly labeled TEAM-inspired adaptation with support-derived common-direction suppression, not claim reproduction | semantic | default |

## Notes

- A-001 makes the experiment a controlled matcher replacement rather than another independently gated residual branch.
- A-003 is a compact permutation-invariant set metric; it is paired with a support-derived common-direction suppression rather than TEAM's full adaptation procedure.
