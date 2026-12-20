"""Track C Step 2b: opt-in architecture overrides and the parameter band.

``--n-layers``, ``--d-ff``, ``--ple-dim`` and ``--attention-pattern`` change the
corresponding ``MiniPLEConfig`` fields of a fresh run; unset options keep the
reference model. The checkpoint stores the full config, so evaluation,
inference and resume rebuild the same model. On resume the options must be
unset or equal to the checkpoint's values.

Track C limits the total unique parameters to 146,496,016 +/- 10%.
"""

from __future__ import annotations

PARAMETER_BAND = (131_846_415, 161_145_617)
OVERRIDES = ("n_layers", "d_ff", "ple_dim", "attention_pattern")


def requested_overrides(args) -> dict:
    """The architecture options set on the command line (None = unset)."""
    return {
        name: getattr(args, name)
        for name in OVERRIDES
        if getattr(args, name, None) is not None
    }


def apply_overrides(cfg, overrides: dict):
    """Set the requested fields on a fresh config and validate it."""
    needs_pattern = "n_layers" in overrides and "attention_pattern" not in overrides
    if needs_pattern and overrides["n_layers"] != cfg.n_layers:
        raise ValueError("--n-layers needs an --attention-pattern of that length")
    for name, value in overrides.items():
        setattr(cfg, name, value)
    cfg.validate()
    return cfg


def check_resume_overrides(cfg, overrides: dict) -> None:
    """On resume, the options may only repeat the checkpoint's architecture."""
    for name, value in overrides.items():
        if getattr(cfg, name) != value:
            raise ValueError(
                f"Resume {name} mismatch: checkpoint={getattr(cfg, name)}, "
                f"current={value}. The architecture cannot change on resume."
            )


def check_parameter_band(count: int, band: tuple[int, int] = PARAMETER_BAND) -> None:
    """Raise unless ``band[0] <= count <= band[1]`` (Track C size rule)."""
    low, high = band
    if not low <= count <= high:
        raise ValueError(
            f"{count:,} parameters are outside the Track C band {low:,}-{high:,}"
        )
