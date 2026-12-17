# Reference baseline checkpoint

[Download reference-baseline-miniple-18310.pt](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) · [Release notes](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Integrity manifest](manifest.json)

This full training state contains learned weights, optimizer state and recovery metadata. It was saved at the end of the schedule, update 18,310. The run saved it as `final_l3_mix.pt`. Sign in with an account that can read this repository. For a manual download, put the original file in this directory without renaming it.

From the repository root, use GitHub CLI to retrieve the file and verify its size and SHA-256 digest. If you have already downloaded the file, start with the verify command.

```bash
python resources/model_release.py fetch reference-baseline
python resources/model_release.py verify reference-baseline
python resources/model_release.py generate reference-baseline --prompt "The history of science" --tokens 16
```

Only load trusted full checkpoints. Their serialization includes Python objects.

[Scoring instructions](../../../resources/README.md) · [Run record](../)
