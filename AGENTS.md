# Project workflow

Before proposing or implementing any new model innovation, read
`docs/innovation_history.md`. Search the branch and commit history for the
direction, record whether it is already implemented, and do not repeat a
negative experiment without an explicit reason.

For every new innovation:

1. Start a new branch from `main_old`; never modify `main_old` directly.
2. Add a row to `docs/innovation_history.md` before training, including the
   hypothesis, changed files, config, and output directory.
3. Keep the first run to training plus the normal training-time validation
   protocol requested by the user. Run final test only after the training result
   justifies it.
4. After results arrive, update the same row with the exact metrics, seed,
   protocol, and a positive/negative/uncertain verdict.
5. Keep failed directions in the ledger so future work does not rediscover them.

The ledger is a research record, not a claim that an unrun configuration works.
Use `d2st实验.md` outside the repository for the broader paper notes, while
this file is the branch-level source of truth for innovation deduplication.
