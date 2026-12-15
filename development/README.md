# Development

[Project](../) · [Matched-schedule suite](matched-schedule/) · [Fast16](../04-Fast16/)

This folder holds experiments in progress. It is not part of the published comparison. Results enter the model folders and the [experiment index](../05-All-Experiments/) only after review.

- [Matched-schedule suite](matched-schedule/): the MiniPLE baseline, Original MTP and Accelerated MTP on the Fast16 schedule, with the course stopping rule.
- `runner/`: the suite runner and the Vast.ai launcher, adapted from the Fast16 development repository.
  - `run_suite.py` runs a plan on one GPU.
  - `vast.py` rents an RTX 3090, runs the plan, downloads the outputs and destroys the instance.
  - `install_eval_harness.py` installs the pinned zero-shot harness.

Run the CPU tests from the repository root:

```bash
python -m unittest discover -s development/matched-schedule/tests -v
```
