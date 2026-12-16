# Contributing

`main` is the team's stable version: everyone clones it, and it always passes the checks below.

## Making a change
1. Create a short branch for one task, named after what it does (for example `reconstruction-erosion`).
2. Open a pull request against `main`. Describe what changes and why, with numbers when the change
   touches models or evaluation.
3. One teammate who did not write the change reviews it. Imade merges.

## What must pass
- `ruff check .` and `ruff format --check .`
- `pytest`, including `tests/test_submitted_system.py`, which checks bit for bit that the
  submitted detector is unchanged. Run it locally, with the data in place: CI does not have the
  data and skips it.
- For changes to models or evaluation: a scores table on `public_val`, `d2b` and `release_test`
  from `tipmonitor score`, with the threshold set from the 40 public clean scans.

## What is frozen
The submitted checkpoints and their hashes, the threshold in `configs/submission.yaml`, the
submitted `predictions.csv`, and the set `d3`, which was opened once. Changing any of them needs a
proposal on Discord, ten minutes for objections, and a line in the team logbook.

## Comparing a new model
Run it through the organizers' unmodified `blind_submit.py` or harness, set its threshold with
`calibrate_threshold` on the 40 public clean scans, select on `d2b`, and report on `public_val`,
`d2b` and `release_test` with a paired bootstrap. Never train on any of these sets.
