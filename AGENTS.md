# Project Experiment Harness

This file is the repository-level operating policy for the coding agent. It is
harness-like because it constrains branch selection, experiment setup, evidence
collection, and result reporting. It is not an executable runner. The actual
training harness remains `runs/run.py`, the configuration loader, and the
server-side process manager.

## Branch and base

- Read `docs/innovation_history.md` before proposing or implementing a model
  direction.
- Fetch refs before auditing prior work. Search code, configs, docs, output
  logs, and `git log --all` for the proposed direction.
- Start every innovation branch from local `main_old`. Verify the base with
  `git merge-base --is-ancestor main_old HEAD` and record the exact base commit.
- Use a new `codex/` branch for every direction. Never edit `main_old` directly.
- Keep the user's untracked notes and local credential files outside commits.

## Innovation record

Before editing model code, add a dated entry to `docs/innovation_history.md`.
The entry must state the failure mode, hypothesis, prior directions checked,
changed files, complete config path, output directory, seed, task budget, and
the expected comparison. A new branch name does not establish novelty.

After the run, update the same entry with raw validation and test metrics,
the exact protocol, run status, and one of `positive`, `negative`, `mixed`, or
`unresolved`. Preserve negative results. Never describe an unrun configuration
as effective.

## Configuration rules

- New experiment configs use `TRAIN.ENABLE: true` and `TEST.ENABLE: true`.
- Keep the full config in the repository. Do not replace it with a minimal
  wrapper when the experiment needs a reproducible protocol.
- Give every run a unique `OUTPUT_DIR`. Set `AUTO_RESUME: false` for a fresh
  comparison unless resuming is explicitly part of the experiment.
- Keep the seed, task count, validation cadence, episode seed, and shot list
  explicit in the config.
- The current training loop builds its validation loader through the legacy
  `test` route. Disclose this protocol in the innovation entry until the loader
  split is corrected.

## Server launch and logs

- Before launching, check `tmux ls`, running Python processes, and the target
  output directory. One configuration may have only one active training process.
- Never launch the same config twice into one output directory. A rerun gets a
  new output directory or a deliberately cleared log documented in the ledger.
- Keep training and testing in the same explicit run command when
  `TEST.ENABLE: true`. Do not infer test metrics from training validation.
- Inspect the log for duplicate `Start epoch`, interleaved iteration counters,
  missing checkpoints, NaN, and incomplete final epochs before interpreting it.

## Remote synchronization

- Commit source, config, documentation, and manageable text logs with explicit
  paths. Do not commit checkpoints or credentials.
- On the server, inspect `git status` before staging. Pull or rebase the remote
  branch before committing when it has advanced.
- Push the experiment branch after the result commit, then fetch and pull it
  locally before analysis.
- Report the branch, commit, output path, and exact pull and training commands.

## Verification and claims

- Before a server run, compile changed Python files and parse the complete YAML.
- Compare the candidate with the same baseline, seed, checkpoint policy, and
  episode protocol. Report raw numbers before deltas or interpretation.
- A final 1-shot/5-shot claim requires a completed `test.log` from the matching
  output directory. Training-time validation alone supports a validation claim.
- If logs contain repeated or concurrent runs, separate the trajectories and
  mark the experiment contaminated until a single-process rerun is available.
- Use `d2st实验.md` outside the repository for broader paper notes. This file
  and `docs/innovation_history.md` are the operational source of truth for the
  agent and experiment history.
