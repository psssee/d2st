# Implementation Spec — Episode Representation Separation

- **Target:** Add an episode-level supervised contrastive training objective to the `TASK_MATCH + MULTI_VELOCITY` SSv2-Full model.
- **Inputs:** Existing support/query video tensors and their episode-local labels.
- **Outputs:** Existing matcher logits plus pooled support/query embeddings used only to calculate the auxiliary training loss.
- **Success command:** Static Python compilation of the changed Python files. Training and final testing are intentionally left to the user.
- **Base commit:** `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad` (`main_old`).
- **Scope cuts:** No change to matcher inference, datasets, split routing, optimizer schedule, training task count, or test protocol. No training or test run in this turn.
