# Reference original MTP checkpoint

[Download reference-original-mtp-18000.pt](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) · [Release notes](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Integrity manifest](manifest.json)

This full training state contains learned weights, optimizer state and recovery metadata. It was saved immediately after the qualifying validation at update 18,000. The run saved it as `target.pt`. Sign in with an account that can read this repository. For a manual download, put the original file in this directory without renaming it.

From the repository root, use GitHub CLI to retrieve the file and verify its size and SHA-256 digest. If you have already downloaded the file, start with the verify command.

```bash
python resources/model_release.py fetch reference-original
python resources/model_release.py verify reference-original
python resources/model_release.py generate reference-original --prompt "The history of science" --tokens 16
```

Only load trusted full checkpoints. Their serialization includes Python objects.

[Scoring instructions](../../../resources/README.md) · [Run record](../)
