# Fast16 checkpoint

[Download fast16-17750.pt](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/fast16-17750.pt) · [Release notes](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Integrity manifest](manifest.json)

This full training state contains learned weights, optimizer state, the FP16 gradient scaler and recovery metadata. It was saved immediately after the qualifying validation at update 17,750. Sign in with an account that can read this repository. For a manual download, put the original file in this directory without renaming it.

From the repository root, use GitHub CLI to retrieve the file and verify its size and SHA-256 digest. If you have already downloaded the file, start with the verify command.

```bash
python resources/model_release.py fetch fast16
python resources/model_release.py verify fast16
python resources/model_release.py generate fast16 --prompt "The history of science" --tokens 16
```

Only load trusted full checkpoints. Their serialization includes Python objects.

[Scoring instructions](../../resources/README.md) · [Run record](../)
