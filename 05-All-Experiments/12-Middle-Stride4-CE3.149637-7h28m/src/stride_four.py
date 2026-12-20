"""Frozen stride-four experiment schedule and step-250 spending decision."""
from itertools import accumulate

VERSION = "middle-stride4-v1"
REFERENCE_SAVE = 41354.028180821
REFERENCE_VALIDATION_250 = 828.533621773
ALLOWANCE = 630.
PHASES = ((2, 11249, 32), (11250, 12249, 8), (12250, 12499, 2))


def compressed(update):
    for first, last, period in PHASES:
        if first <= update <= last:
            pair = (update - first) // 2 + 1
            return pair % period != 0
    return False


# Indexed by completed logical updates, independent of process restarts.
COUNT = tuple(accumulate((int(compressed(u)) for u in range(1, 18311)), initial=0))


def acceptance(rows, elapsed):
    savings = []
    for first, last, expected, control in ((101, 170, 60, 2.128404087309415),
                                          (171, 250, 70, 2.125724347551087)):
        windows = [r for r in rows if r['event'] == 'train' and
                   first <= r['step'] - r['averaged_steps'] + 1 <= r['step'] <= last
                   and r['compressed_updates'] == r['averaged_steps']]
        count = sum(r['averaged_steps'] for r in windows)
        if count != expected:
            return dict(passed=False, reason="incomplete matched timing windows")
        savings.append(control - sum(r['training_seconds'] for r in windows) / count)
    estimate = elapsed + REFERENCE_SAVE - REFERENCE_VALIDATION_250 - (COUNT[-1]-COUNT[250])*min(savings)
    return dict(passed=estimate + ALLOWANCE <= REFERENCE_SAVE / 1.5, elapsed=elapsed,
                paired_savings=savings, projected_seconds=estimate, allowance=ALLOWANCE,
                projected_with_allowance=estimate+ALLOWANCE, deadline=REFERENCE_SAVE/1.5)
