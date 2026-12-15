"""Track C Step 2b: opt-in LR cooldown bounds (``--lr-decay-start-step/-end-step``).

The reference LR is warmup -> stable -> linear decay to zero, with the decay
starting at the data-mixture cooldown boundary (``stage1_steps``, update 12,817)
and ending at the last update (``total_steps``, 18,310). These options move only
the two ends of the linear LR decay:

- the data order, the source-mixture boundaries (``mix_start_steps`` 9,155 and
  ``stage1_steps`` 12,817), the sampled-softmax width schedule, the token cap
  and the 250-update validation grid stay exactly the reference's;
- the run stops after the update at which the LR reaches zero (training on with
  a zero LR would only spend time), so that update must be a scheduled
  validation (a multiple of the validation interval).

Uses: a shorter cooldown for a full run (start unchanged, earlier end), and a
short-horizon "mini cooldown" for screening arms (e.g. start 1,000, end 1,500).
Unset options give the reference bounds, so ``wsd_lr`` gets its usual arguments.
"""

from __future__ import annotations


def lr_decay_bounds(
    stage1_steps: int,
    total_steps: int,
    warmup_steps: int,
    eval_interval: int,
    start: int | None = None,
    end: int | None = None,
) -> tuple[int, int]:
    """(first decay update, update at which the LR reaches zero), both 0-based ends.

    Returns ``(stage1_steps, total_steps)`` when both options are unset.
    """
    decay_start = stage1_steps if start is None else int(start)
    decay_end = total_steps if end is None else int(end)
    if not warmup_steps <= decay_start < decay_end <= total_steps:
        raise ValueError(
            "LR decay bounds must satisfy warmup_steps <= --lr-decay-start-step < "
            f"--lr-decay-end-step <= total_steps; got {warmup_steps} <= {decay_start} "
            f"< {decay_end} <= {total_steps}"
        )
    shortened = end is not None and decay_end < total_steps
    if shortened and (eval_interval <= 0 or decay_end % eval_interval != 0):
        raise ValueError(
            "--lr-decay-end-step must be a multiple of --eval-interval, so the run "
            "ends on a scheduled validation"
        )
    return decay_start, decay_end


def stops_at_lr_end(completed_updates: int, decay_end: int, total_steps: int) -> bool:
    """True after the update at which a shortened decay reaches zero."""
    return decay_end < total_steps and completed_updates >= decay_end


def check_resume_lr_schedule(checkpoint_args: dict, args) -> None:
    """A resumed run must keep the LR decay bounds (absent in old checkpoints)."""
    for name in ("lr_decay_start_step", "lr_decay_end_step"):
        previous = checkpoint_args.get(name)
        current = getattr(args, name)
        if previous != current:
            raise ValueError(
                f"Resume {name} mismatch: checkpoint={previous}, current={current}. "
                "Keep the LR decay bounds unchanged when resuming."
            )
