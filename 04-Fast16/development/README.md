# Fast16 development records

[Fast16](../) · [Experiment ledger](LEDGER.md) · [Changelog](CHANGELOG.md)

The [ledger](LEDGER.md) lists every attempted run of the development repository that produced Fast16, including failed launches, profiling runs, numerical diagnostics and short pilots. The 3B training run is row 87 and the RTX 3090 evaluation suite is row 88. The [changelog](CHANGELOG.md) records the code changes behind each row.

- Commit identifiers, file paths and `runs/` directories refer to the development repository. The published source snapshot is revision `71b8f19` ([source integrity](../configs/source.json)).
- Each GPU UUID is replaced by a stable label such as `GPU #9`. The same physical GPU keeps the same label, so comparisons between runs on the same or different GPUs remain readable. Rented instance and offer IDs are removed.
- Development timings on Modal A10 and A10G GPUs are not RTX 3090 results. Rows record GPU-hours as `TBD` where they were not measured. The total compute across all attempts is therefore not summed.
- Short pilots isolate the two parts of the 3B recipe at short horizons. Row 81 compares FP16 execution with the BF16 control over 1,500 updates. Rows 84 and 86 vary the learning rates, up to a 4,000-update confirmation.
