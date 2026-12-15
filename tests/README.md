# Correctness tests

Run from the repository root with Python 3.12, PyTorch 2.8 and NumPy.

```bash
python -m unittest discover -s tests -v
```

The tests use small tensors and temporary files. They run offline without training data or released checkpoints. All six test files include CPU checks. The CUDA checks run on supported hardware, and the checkpoint write test requires POSIX filesystem support.

<details>
<summary>Set up a CPU environment on Linux or WSL</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy
```

</details>

## Coverage

| File | What it checks |
|---|---|
| [test_baseline.py](test_baseline.py) | Causal attention and next-token cross-entropy over full and sampled vocabularies |
| [test_mtp.py](test_mtp.py) | Future targets, document boundaries, losses and gradients in both MTP implementations |
| [test_acceleration.py](test_acceleration.py) | FP16 overflow handling, gradient precision and transitions between training objectives |
| [test_schedule.py](test_schedule.py) | The 72% learning rates, both cooldown horizons, optimizer recovery and interrupted saves |
| [test_mtp72.py](test_mtp72.py) | Standalone schedules, data boundaries, backward passes with weight updates blocked, restart accounting and checkpoint recovery |
| [test_resources.py](test_resources.py) | Checkpoint selection, manifest consistency, SHA-256 verification and file protection |

To run one group, use `python -m unittest tests.test_mtp -v`. To verify archived results and source hashes, run `python resources/verify.py` as described in the [reproduction guide](../resources/).
