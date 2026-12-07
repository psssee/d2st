# Assumption Ledger — Episode Representation Separation

<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Which feature representation receives the loss? | Mean-pool each video's existing final frame embeddings before matcher-specific processing; concatenate support and query embeddings within an episode. | semantic | default |
| A-002 | Which labels define positive/negative pairs? | Use episode-local `support_labels` and `target_labels`, which map videos to the 0..WAY-1 episode classes. | semantic | default |
| A-003 | Which objective and weighting? | Supervised contrastive loss at temperature 0.07, weighted by 0.1 and added to the existing episodic CE and class-level CE. | semantic | default |
| A-004 | Which runs should validate this addition? | Preserve the normal training-time validation protocol, but set `TEST.ENABLE: false` so the first server run trains without launching the separate final test. | semantic | user |
| A-005 | Which baseline revision? | Branch from local `main_old` (`6dc146a`) as specified by repository workflow; record that `origin/main_old` is two annotation files ahead. | interface | default |
| A-006 | Which similarity geometry is used by supervised contrastive loss? | L2-normalize pooled embeddings and use their cosine similarity as logits divided by the configured temperature. | semantic | sweep |

## Notes

- **A-001:** Applying the loss after matcher fusion would require changing inference logits and would confound a training-only representation regularizer. The chosen embedding is available before the episode matcher and does not alter its scores.
- **A-003:** The coefficient and temperature are initial experiment defaults, not literature-validated optima. They remain explicit config values for the user's experiment.
