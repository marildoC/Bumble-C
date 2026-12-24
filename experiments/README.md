# All Experiments (Master Index & 13 Exploratory Runs)


[Project](../README.md) · [Report](../REPORT.md) · [Download results.csv](results.csv) · [Reproduction guide](../REPRODUCTION.md)

This directory holds all **13 exploratory runs** (`01`–`13`) and the master CSV (`results.csv`) indexing all **17 recorded runs** across Bumble-C. The four official **Track C reference runs** live at the repository root (`../01-Baseline-MiniPLE/` through `../04-Fast16/`).

**Status.** Only the four root reference runs are Track C results. Every directory inside `experiments/` is an **exploratory development run, not a Track C result**: they used code with the earlier course target (`3.0081611946225166`), 300–310 W power limits, mostly ~6-hour shortened schedules (the reproduced baseline, width-384, and stride-4 runs used the full token budget), and in several cases shared parent checkpoints. None saved a first-crossing checkpoint under the current rule, and none reached `3.008244`.

## Master comparison table (all 17 runs)

Row 1 is the local 300 W baseline control; the remaining 16 runs are sorted by validation CE (lowest first).

| Run | Folder | Val CE ↓ | Wall time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| MiniPLE baseline (300 W) | [`01-Baseline-MiniPLE-CE3.009509-11h29m/`](01-Baseline-MiniPLE-CE3.009509-11h29m/) | 3.009509 | 11:29:14 | 18,310 | 3.00B | 32.50 | 64.20 | 53.83 | 26.45 |
| Reference accelerated MTP `Track C` ‡ | [`../03-Accelerated-MTP/`](../03-Accelerated-MTP/) | **3.002041** | 7:39:53 | 17,500 | 2.87B | 33.30 | **65.23** | 53.75 | 26.28 |
| Fast16 `Track C` ‡ | [`../04-Fast16/`](../04-Fast16/) | 3.002137 | 7:17:06 | 17,750 | 2.91B | **33.64** | 63.98 | 53.87 | 25.34 |
| Reference original MTP `Track C` ‡ | [`../02-Original-MTP/`](../02-Original-MTP/) | 3.003684 | 10:33:21 | 18,000 | 2.95B | 33.11 | 64.91 | **54.04** | 25.26 |
| Reference baseline `Track C` | [`../01-Baseline-MiniPLE/`](../01-Baseline-MiniPLE/) | 3.009984 | 10:41:04 | 18,310 | 3.00B | 33.19 | 64.04 | 53.75 | 25.26 |
| Accelerated MTP · 72% | [`02-Accelerated-MTP-72pct-CE3.016630-5h44m/`](02-Accelerated-MTP-72pct-CE3.016630-5h44m/) | 3.016630 | **5:44:26** | 12,250 | 2.01B | 32.58 | 64.47 | 52.95 | 25.51 |
| Accelerated MTP · 12k | [`03-Accelerated-MTP-12k-CE3.045745-5h32m/`](03-Accelerated-MTP-12k-CE3.045745-5h32m/) | 3.045745 | 5:32:10 | 12,000 | 1.97B | 31.80 | 64.25 | 52.10 | 24.40 |
| Complementary MTP | [`04-Complementary-MTP-CE3.083027-5h54m/`](04-Complementary-MTP-CE3.083027-5h54m/) | 3.083027 | 5:54:38 | 9,250 | 1.52B | 31.31 | 62.40 | 51.52 | **26.54** |
| Original MTP (9.25k) | [`05-Original-MTP-CE3.084107-5h46m/`](05-Original-MTP-CE3.084107-5h46m/) | 3.084107 | 5:46:48 | 9,250 | 1.52B | 31.41 | 63.22 | 52.44 | 25.34 |
| Width 384 · exchange | [`06-Width384-Context-Exchange-CE3.088946-7h13m/`](06-Width384-Context-Exchange-CE3.088946-7h13m/) | 3.088946 | 7:13:18 | 18,309 | 3.00B | 31.40 | 63.49 | 52.15 | 25.09 |
| Width 384 · n-grams | [`07-Width384-Ngram-CE3.090507-7h01m/`](07-Width384-Ngram-CE3.090507-7h01m/) | 3.090507 | 7:01:42 | 18,309 | 3.00B | 31.53 | 63.66 | 52.44 | 25.85 |
| Matched dense control | [`08-Matched-Dense-Control-CE3.093945-5h58m/`](08-Matched-Dense-Control-CE3.093945-5h58m/) | 3.093945 | 5:58:26 | 9,250 | 1.52B | 31.27 | 63.28 | 51.35 | 24.49 |
| Short dense | [`09-Short-Dense-CE3.101557-5h38m/`](09-Short-Dense-CE3.101557-5h38m/) | 3.101557 | 5:38:31 | 8,750 | 1.43B | 30.75 | 63.11 | 50.88 | 25.26 |
| Early full vocabulary | [`10-Early-Full-Vocabulary-CE3.101658-5h50m/`](10-Early-Full-Vocabulary-CE3.101658-5h50m/) | 3.101658 | 5:50:02 | 8,750 | 1.43B | 30.67 | 63.17 | 50.80 | 25.09 |
| Middle stride 4 | [`11-Middle-Stride4-CE3.149637-7h28m/`](11-Middle-Stride4-CE3.149637-7h28m/) | 3.149637 | 7:28:49 | 18,310 | 3.00B | 30.38 | 61.86 | 50.67 | 24.23 |
| Multirate copy † | [`12-Multirate-Copy-CE3.223471-4h47m/`](12-Multirate-Copy-CE3.223471-4h47m/) | 3.223471 | 4:47:33 | 14,000 | 2.29B | 30.70 | 61.75 | 47.52 | 24.15 |
| Conditional values † | [`13-Conditional-Values-CE3.306966-4h07m/`](13-Conditional-Values-CE3.306966-4h07m/) | 3.306966 | 4:07:00 | 6,500 | 1.06B | 30.20 | 62.19 | 48.44 | 26.11 |

**Legend:** `Track C` = official 350 W reference runs (`01`–`03` sequentially on one RTX 3090; `04-Fast16` on a second RTX 3090). **‡** Stopped early at first validation `≤ 3.008244` (`03` −810 updates, `04` −560, `02` −310). **†** Stopped early by training controller. Zero-shot scores are `%` (`acc_norm` for HellaSwag/ARC-C, `acc` for PIQA/ARC-E); bold marks the best score per column. Exact token counts are in [results.csv](results.csv) (width-384 totals include one failed initial batch of 163,840 tokens / 400 s).

## Summaries of the 13 exploratory runs

Every folder contains `configs/` (`changes.patch`, `source.json`, `training.json`, `execution.json`, `lineage.json`) and `results/` (`summary.json`, `validation.csv`, `training.jsonl`, `benchmarks.json`, `learning.png`). Weights for exploratory runs are outside the 4-model reference release.

1. **[`01-Baseline-MiniPLE-CE3.009509-11h29m`](01-Baseline-MiniPLE-CE3.009509-11h29m/)** (`ee247630da`, 300 W, 146.5M params) — *What it tests:* Unchanged MiniPLE baseline reproduced from scratch on our reconstructed 3.00B-token corpus (Muon `0.0008`, AdamW `0.0006`, linear cooldown from update 12,817). *Takeaway:* Finished at `3.009509 CE` in `11:29:14` (`+0.001348 CE` vs. upstream v1.0.2 `3.008161`; `−0.000475 CE` vs. our 350 W reference baseline), serving as the local 300 W control for exploratory runs.
2. **[`02-Accelerated-MTP-72pct-CE3.016630-5h44m`](02-Accelerated-MTP-72pct-CE3.016630-5h44m/)** (`55c0438047`, 310 W, 146.5M params; inherits [double](prefixes/double/) 1–4,250 → [continuation](prefixes/continuation/) 4,251–6,000) — *What it tests:* Principal 6-hour-budget recipe combining temporary MTP, NorMuon, range-scaled FP16 execution, doubled peak rates through update 6,000, a `0.72×` mid-run rate drop (`0.001152` / `0.000864`), a time-budget extension of 250 updates at 9,250, and a 2,750-update full-vocab `1−√u` cooldown. *Takeaway:* Reached `3.016630 CE` in `5:44:26` (`−0.029115 CE` over run `03`, confirmed `−0.029025 CE` on the passage panel), finishing within `0.007121 CE` of the 300 W baseline in half the wall time and 33% fewer tokens.
3. **[`03-Accelerated-MTP-12k-CE3.045745-5h32m`](03-Accelerated-MTP-12k-CE3.045745-5h32m/)** (`b99174e67f`, 310 W, 146.5M params) — *What it tests:* First range-scaled FP16 MTP run at baseline peak rates (NorMuon `0.0008`, AdamW `0.0006`), 9,250 sampled updates + 2,750 full-vocab `1−√u` cooldown. *Takeaway:* Completed 2,750 more updates than run `05` in 14m 38s less time (`−0.038362 CE`), demonstrating that FP16 throughput buys substantial extra optimization; run `02` gained another `0.029115 CE` with doubled rates + 72% stage + 250 updates.
4. **[`04-Complementary-MTP-CE3.083027-5h54m`](04-Complementary-MTP-CE3.083027-5h54m/)** (`1a74cfa992`, 310 W, 146.5M params) — *What it tests:* Alternative early auxiliary objective combining feed-forward outputs into signed immediate/later views (50% native, 25% each auxiliary, fading by update 3,000) on the same 9,250-update NorMuon schedule as run `05`. *Takeaway:* Edged out run `05` on validation by `0.001080 CE`, but an independent passage panel reversed the order by `0.001665 CE` while adding 7m 50s overhead — no consistent advantage.
5. **[`05-Original-MTP-CE3.084107-5h46m`](05-Original-MTP-CE3.084107-5h46m/)** (`0f486f8302`, 310 W, 146.5M params) — *What it tests:* Principal short-horizon (9,250-update) study of temporary 3-token shared-head MTP (`4:2:1`, fading to next-token by update 3,000) with NorMuon and a 2,750-update full-vocab `1−√u` cooldown. *Takeaway:* Beat the matched NorMuon single-token control (`08`) by `0.009838 CE` at identical horizon and token count, leading at all 26 validations from update 3,000 onward.
6. **[`06-Width384-Context-Exchange-CE3.088946-7h13m`](06-Width384-Context-Exchange-CE3.088946-7h13m/)** (`0c03659829`, 300 W, 147.0M params; forks run `07` at update 9,155) — *What it tests:* Inserts six zero-initialized projections in blocks 6, 10, and 14 of the narrowed width-384 model so active (384) and bypassed (256) channels can exchange information. *Takeaway:* Recovered only `0.001562 CE` over run `07` at +11m 36s cost (including cold restart) while all four zero-shot scores dropped.
7. **[`07-Width384-Ngram-CE3.090507-7h01m`](07-Width384-Ngram-CE3.090507-7h01m/)** (`8972fcc2a8`, 300 W, 146.4M params) — *What it tests:* Narrows middle blocks 3–16 to 384 active / 256 bypassed channels (4 query heads, MLP width 1,536) with hashed bigram/trigram embeddings to run the full 3.00B-token schedule in ~7 hours. *Takeaway:* Finished 3.00B tokens in 7h 02m but ended `0.080999 CE` worse than the 300 W dense baseline — run `05` beat it using half as many tokens.
8. **[`08-Matched-Dense-Control-CE3.093945-5h58m`](08-Matched-Dense-Control-CE3.093945-5h58m/)** (`0f486f8302`, 310 W, 146.5M params; inherits [NorMuon prefix](prefixes/normuon/) 1–6,000) — *What it tests:* Exact single-token NorMuon control for run `05` on the 9,250-update schedule (6,500 sampled + 2,750 full-vocab cooldown). *Takeaway:* Adding 500 sampled updates over run `09` gained `0.007612 CE`, and temporary MTP in run `05` added a further isolated `0.009838 CE` gain at equal tokens.
9. **[`09-Short-Dense-CE3.101557-5h38m`](09-Short-Dense-CE3.101557-5h38m/)** (`1925343563`, 310 W, 146.5M params; inherits [NorMuon prefix](prefixes/normuon/) 1–6,000) — *What it tests:* Shortened 8,750-update L2-only dense baseline with NorMuon (6,000 sampled updates at 10,240 candidates + 2,750 full-vocab `1−√u` cooldown). *Takeaway:* Established the short single-token reference; switching to full vocabulary earlier (`10`) had negligible benefit, while adding 500 sampled updates (`08`) improved CE by `0.007612`.
10. **[`10-Early-Full-Vocabulary-CE3.101658-5h50m`](10-Early-Full-Vocabulary-CE3.101658-5h50m/)** (`5068f0cc5c`, 310 W, 146.5M params; inherits [NorMuon prefix](prefixes/normuon/) 1–3,000) — *What it tests:* Switches from 10,240 candidates to all 32,768 tokens 3,000 updates earlier than run `09` on the same 8,750-update L2-only schedule. *Takeaway:* Added 11m 31s wall time with essentially zero quality impact (`+0.000101 CE`), validating sampled softmax through the middle phase.
11. **[`11-Middle-Stride4-CE3.149637-7h28m`](11-Middle-Stride4-CE3.149637-7h28m/)** (`21f30cce15`, 300 W, 146.5M params) — *What it tests:* Training-only stride-4 token compute sharing across middle blocks (11,900 compressed + 6,410 dense updates, all dense from 12,500 onward) keeping the deployed dense model unchanged. *Takeaway:* Cut wall time by 34.9% at 3.00B tokens, but still left a `+0.140128 CE` gap to the baseline.
12. **[`12-Multirate-Copy-CE3.223471-4h47m`](12-Multirate-Copy-CE3.223471-4h47m/)** (`9037f7d37c`, 300 W, 137.3M params) — *What it tests:* Hierarchical multirate decoder (4 single-token, 4 pair, 10 group-of-4 blocks) with a context pointer/copy mechanism and grouped vocabulary head. *Takeaway:* Helped repeated tokens but lagged badly on first-appearance rare tokens — trailing the dense baseline (`3.132970`) by `0.090501 CE` at update 14,000, where the controller stopped it early.
13. **[`13-Conditional-Values-CE3.306966-4h07m`](13-Conditional-Values-CE3.306966-4h07m/)** (`6df146a941`, 310 W, 146.5M params; forks run `05` at update 3,000) — *What it tests:* Training-only auxiliary reader (updates 3,001–6,000, 1 in 8 positions) predicting the next token from an intervening token and two historical attention value slots in the last four blocks. *Takeaway:* The reader learned its auxiliary task, but next-token CE was `0.002915` worse than run `05` at update 6,500 (`3.304052`), and the controller stopped it before cooldown.

## Key pairwise comparisons

- **Same GPU, same schedule (Track C):** [`../03-Accelerated-MTP/`](../03-Accelerated-MTP/), [`../02-Original-MTP/`](../02-Original-MTP/), and [`../01-Baseline-MiniPLE/`](../01-Baseline-MiniPLE/) isolate the recipe on one RTX 3090 — both MTP runs reach the target while the baseline misses it.
- **MTP objective:** [`05-Original-MTP`](05-Original-MTP-CE3.084107-5h46m/) vs. [`08-Matched-Dense-Control`](08-Matched-Dense-Control-CE3.093945-5h58m/) isolates MTP with NorMuon on both sides (`−0.009838 CE`). [`../02-Original-MTP/`](../02-Original-MTP/) vs. [`../01-Baseline-MiniPLE/`](../01-Baseline-MiniPLE/) tests MTP + NorMuon at identical throughput on the full 3B horizon.
- **Two fast Track C recipes:** [`../04-Fast16/`](../04-Fast16/) vs. [`../03-Accelerated-MTP/`](../03-Accelerated-MTP/) (same schedule, peak LRs, and 350 W limit; different physical GPUs).
- **6h-budget schedule tuning:** [`02-Accelerated-MTP-72pct`](02-Accelerated-MTP-72pct-CE3.016630-5h44m/) vs. [`03-Accelerated-MTP-12k`](03-Accelerated-MTP-12k-CE3.045745-5h32m/) (`−0.029115 CE` from doubled peak rates, 72% stage, and +250 updates).
- **Vocabulary scoring cost:** [`09-Short-Dense`](09-Short-Dense-CE3.101557-5h38m/) vs. [`10-Early-Full-Vocabulary`](10-Early-Full-Vocabulary-CE3.101658-5h50m/) (+11m 31s for `+0.000101 CE`).
- **Narrow middle blocks:** [`06-Width384-Context-Exchange`](06-Width384-Context-Exchange-CE3.088946-7h13m/) vs. [`07-Width384-Ngram`](07-Width384-Ngram-CE3.090507-7h01m/) (forked at update 9,155).

## Reconstructing exploratory code (`configs/changes.patch`)

To avoid duplicating hundreds of identical Python files across the 13 exploratory runs and 3 shared prefixes ([`experiments/prefixes/`](prefixes/)), each stores a single unified diff (`configs/changes.patch`) relative to [`01-Baseline-MiniPLE/src/`](../01-Baseline-MiniPLE/src/) instead of a full `src/` copy, in line with the course's *"changed source or a clean patch"* deliverable rule. The four official Track C runs (`01`–`04`) keep complete, untouched `src/` directories.

Each `configs/changes.patch` captures every added, modified, or deleted file for that snapshot, and `python3 scripts/verify.py` verifies lossless reconstruction of all 16 patches against every SHA-256 digest in `configs/source.json`.

To reconstruct any exploratory run's (or prefix's) exact original `src/` into a new directory and verify every digest, run from the repository root (standard library only):

```bash
python3 scripts/reconstruct.py experiments/05-Original-MTP-CE3.084107-5h46m /tmp/05-Original-MTP
```

The output directory receives `src/` (patched and checked against `configs/source.json`) and a copy of `configs/`, so it can be passed to `scripts/prepare_layout.py` like a reference-run folder (e.g. `python3 scripts/prepare_layout.py /tmp/05-Original-MTP --receipts NEW_RUN_DIR` to stage the archived `preflight.json` and `gate-reference.json`). Do not reconstruct into `experiments/` itself: `scripts/verify.py` rejects a `src/` there.

Equivalent manual steps with standard tools. Start from the **committed** baseline tree (`git archive`), not from a working copy: after running tests, `prepare_layout.py` or `install.sh`, `01-Baseline-MiniPLE/src/` also contains `__pycache__/`, `.venv/` and staged validation files that are not part of the snapshot.

```bash
run="experiments/05-Original-MTP-CE3.084107-5h46m"
tmp="$(mktemp -d)" && mkdir "$tmp/src"
git archive HEAD:01-Baseline-MiniPLE/src | tar -x -C "$tmp/src"
patch -p1 -d "$tmp/src" < "$run/configs/changes.patch"   # or: (cd "$tmp/src" && git apply "$OLDPWD/$run/configs/changes.patch")
python3 -c '
import hashlib, json, sys
from pathlib import Path
src, manifest = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["published_files"]
assert {str(p.relative_to(src)) for p in src.rglob("*") if p.is_file()} == set(manifest)
for rel, sha in manifest.items():
    assert hashlib.sha256((src / rel).read_bytes()).hexdigest() == sha, rel
print(f"Verified {len(manifest)} reconstructed files in {src}")
' "$tmp/src" "$run/configs/source.json"
```
