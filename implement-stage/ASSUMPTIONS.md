# Assumption Ledger — Late Decay of Episode Representation Loss

<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Which part of the previous method should change? | Keep the episode contrastive loss and alter only its weight over training, isolating the hypothesis that persistent late pressure limits adaptation. | semantic | default |
| A-002 | When and how should its weight decay? | Keep weight 0.1 through one-based task 20,000, then linearly decay it to zero at task 30,000. | semantic | default |
| A-003 | What diagnostic is needed to interpret the schedule? | Record the raw unweighted contrastive loss and effective coefficient at the existing 200-task log interval. | interface | default |
| A-004 | What evaluation runs in the first experiment? | Evaluate every 10,000 training tasks with 10,000 evaluation episodes. Disable the separate final test (`TEST.ENABLE: false`). | semantic | user |
| A-005 | Which baseline revision should anchor this branch? | Local `main_old` at `6dc146a`, which is one cleanup commit ahead of `origin/main_old`; preserve the known branch baseline. | interface | default |

## Notes

- **A-002:** The linear taper tests whether reducing auxiliary supervision improves late accuracy. The existing 30k evaluation precedes the final task, which receives weight zero.
- The task counter starts at one for this fresh run (`AUTO_RESUME: false`). The schedule applies per episode, with four episodes accumulated per optimizer step.
