# Implementation Spec — Late Decay of Episode Representation Loss

- **Target:** Apply the existing episode supervised-contrastive objective at its prior weight during early training, then decay its contribution to zero during the final third.
- **Inputs:** Existing support/query video embeddings, episode-local labels, and global training iteration.
- **Outputs:** Existing D2ST logits, unchanged at inference; training loss also exposes the raw contrastive scalar and effective weight in iteration logs.
- **Success command:** `python -m py_compile models/base/adapter.py runs/train_net_few_shot.py` plus a small direct check of schedule values and YAML settings.
- **Base commit:** `6dc146acdfad90eba56a3d01cbc86cb5a71d9bad` (`main_old`).
- **Scope cuts:** Keep the loss formula, temperature, 30k training budget, optimizer schedule, train-time validation protocol, and matcher architecture fixed. Disable the separate test run in this first config. No training or test is launched here.
