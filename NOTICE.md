# Sources and scope


Bumble-C builds on the [MiniPLE challenge](https://github.com/spindro/miniple-challenge) and its [v1.0.2 distribution](https://github.com/spindro/miniple-challenge/tree/v1.0.2). The supplied reference results and frozen validation inputs come from that project. Fast16 builds on its v1.1.0 release, whose metadata and reference records are kept in `04-Fast16/configs/upstream/`. The checkpoints attached here were trained in the experiments described in this repository. 

Bumble-C is joint work by [@marildoC](https://github.com/marildoC), [@CiottoloMaggico](https://github.com/CiottoloMaggico), and [@AlessioCavedal](https://github.com/AlessioCavedal). The release includes the versions used for these runs. Each run records the experimental source revision and separate source digests for the published tree. IDs in the manifests refer to the development repository.

The shared-negative objective credits [modded-nanoGPT PR 360](https://github.com/KellerJordan/modded-nanogpt/pull/360) in the source, and temporary shared-head multi-token prediction builds on [modded-nanoGPT PR 178](https://github.com/KellerJordan/modded-nanogpt/pull/178). Tokenization follows the [pinned nanochat tokenizer](https://huggingface.co/crellis/d18-9tpp-hf-sft). Training uses [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) and [Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3) with the revisions in [the corpus description](reference/manifests/corpus.json).

Evaluation uses [EleutherAI’s language model evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520). Each benchmark result identifies the dataset revisions, metrics, sample counts and standard errors. Training shards and benchmark questions are excluded.

The README uses locally stored [Shields.io badges](https://shields.io/badges/static-badge) with [Simple Icons](https://simpleicons.org/) marks for the software environment.

The upstream checkout supplied no project-wide license file. No new blanket license is granted here. Existing source attributions and applicable third-party terms remain in place.
