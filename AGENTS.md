# Experiment instructions

Read docs/innovation_history.md before proposing or implementing a direction.
It records prior branches, mechanisms, negative results, and the current active
experiment.

## Baseline and branch

- Every future improvement in D2ST-original-best-three-module must start
  on a fresh `codex/` branch at the three-module ablation commit
  `4179edae8b906ef691e6b1dba82ad65fc815c99e` (`4179eda`). This applies to
  plug-ins, loss functions, existing modules, sampling, fusion, training,
  evaluation and configuration experiments alike.
- This rule supersedes earlier branch guidance in the innovation history.
  Use archived results for comparison. Record the exact base and new
  branch in the experiment entry before editing experiment code.
- The base predates both instruction and history files. Save the latest
  versions in a local commit before switching. Record that commit as
  `records`, verify the new HEAD equals the exact base, then carry forward
  only these two files and commit them on the new branch.

  ```bash
  records=$(git rev-parse HEAD)
  base=4179edae8b906ef691e6b1dba82ad65fc815c99e
  git switch -c "codex/${experiment:?set experiment name}" "$base" || exit 1
  test "$(git rev-parse HEAD)" = "$base" || exit 1
  git restore --source="$records" --staged --worktree -- AGENTS.md docs/innovation_history.md
  git commit -m "Carry forward experiment instructions and history" -- AGENTS.md docs/innovation_history.md
  ```

- Preserve existing untracked notes, ablation files, outputs, and logs.

## Experimental consistency

- Keep the baseline training configuration, dataset files, frame sampling,
  transforms, seed, episode protocol, and evaluation path unchanged unless the
  experiment explicitly studies one of them.
- Use the matching archived experiment as the comparison and record it in the ledger.
- New candidate configs must preserve the full baseline settings, enable both
  training and testing, use a unique output directory, and set AUTO_RESUME:
  false.
- Record exact config path, output directory, seed, task budget, validation
  cadence, test episode seed and shot list before a run.
- The current training loop uses its legacy test loader for checkpoint
  selection. Describe reported metrics according to that existing protocol.

## Result handling

- Never overwrite existing experiment outputs or logs.
- Before launching, inspect tmux ls, active Python training processes, and the
  target output directory.
- Compile changed Python files and parse the complete YAML before training.
- Update docs/innovation_history.md with raw validation/test metrics,
  protocol, run status, and a positive, negative, mixed, or unresolved verdict.
- Keep results and claims limited to completed matching logs.


## Shared comparison-results directory

Comparison code lives in /mnt/data/yanyi2025/lrc/code/D2ST-comparisons.
Every comparison result, run config, log, prediction table and provenance
record goes under /mnt/data/yanyi2025/lrc/code/comparison_results/, outside
this and all model-specific directories. See comparisons/README.md and the
shared comparison_results/README.md. New runs use a unique dated subdirectory
and are rejected if the destination already exists.
