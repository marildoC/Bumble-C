"""Settings for Modal runs: .env parsing, run settings and image pins.

Kept free of the ``modal`` import so it can be unit-tested anywhere. The image
pins mirror ``scripts/install.sh`` and ``requirements.txt``; a test keeps them
identical so the Modal environment matches the reference installation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

SECRET_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "VAST_API_KEY")
VAST_KEYS = (
    "VAST_MAX_PRICE_USD_HR",
    "VAST_DISK_GB",
    "VAST_MIN_CUDA",
    "VAST_IMAGE",
    "VAST_SSH_KEY_PATH",
)
DEFAULTS = {
    "MODAL_APP_NAME": "miniple-trackc",
    "MODAL_GPU": "A10",
    "MODAL_CPU": "8",
    "MODAL_MEMORY_MB": "32768",
    "MODAL_TIMEOUT_MINUTES": "90",
    "MODAL_DATA_VOLUME": "miniple-data",
    "MODAL_RUNS_VOLUME": "miniple-runs",
    "MODAL_DATA_DIR": "ultrafineweb_3b",
}
# scripts/profile.sh variables forwarded to the container. COMPILE_CACHE is not
# forwarded: Modal runs always use a cold cache inside the fresh container.
PROFILE_KEYS = (
    "PROFILE_MODE",
    "MAX_STEPS",
    "FORCE_CANDIDATES",
    "EVAL_INTERVAL",
    "SAVE_INTERVAL",
    "PROFILE_SKIP_STEPS",
    "TRACE_START",
    "TRACE_STEPS",
    "EXTRA_ARGS",
    "TORCH_LOGS",
)
KNOWN_KEYS = (*SECRET_KEYS, *DEFAULTS, *PROFILE_KEYS, *VAST_KEYS)
# Non-secret settings travel to the container through this variable.
SETTINGS_ENV = "MINIPLE_MODAL_SETTINGS"

# Mirrors scripts/install.sh (checked by tests/test_modal_config.py).
PYTHON_VERSION = "3.12"
TORCH_VERSION = "2.8.0"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
BUILD_PACKAGES = ("packaging", "ninja", "psutil", "einops==0.8.2")
LIGER_VERSION = "0.8.4"
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
# Mirrors requirements.txt (checked by tests/test_modal_config.py).
REQUIREMENTS = (
    "torch>=2.5",
    "numpy>=1.26",
    "tokenizers>=0.20",
    "datasets==5.0.1",
    "tqdm>=4.66",
    "huggingface_hub>=0.24",
    "matplotlib>=3.8",
)

# Never uploaded into the image: secrets, environments, git, outputs, data,
# checkpoints and the (large, unused) presentation.
IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".ruff_cache",
    "runs",
    "data",
    "presentation",
}
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")


def parse_env_text(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines (``#`` comments, optional ``export`` and quotes).

    Inline comments are not supported: everything after ``=`` is the value.
    """
    values = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f".env line {number} is not KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_settings(env_file: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Settings with precedence: process env > .env file > container env > defaults.

    Only known keys are kept, so unrelated variables never leak into a run.
    """
    settings = dict(DEFAULTS)
    if SETTINGS_ENV in environ:
        settings.update(json.loads(environ[SETTINGS_ENV]))
    if env_file.is_file():
        settings.update(parse_env_text(env_file.read_text()))
    settings.update({key: environ[key] for key in KNOWN_KEYS if key in environ})
    return {key: value for key, value in settings.items() if key in KNOWN_KEYS}


def public_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """Settings without credentials (safe for the image, logs and run records)."""
    return {key: value for key, value in settings.items() if key not in SECRET_KEYS}


def container_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """The non-secret MODAL_* settings the container needs to import the app."""
    return {key: settings[key] for key in DEFAULTS}


def profile_environment(settings: Mapping[str, str]) -> dict[str, str]:
    """The scripts/profile.sh variables to set in the container (non-empty only)."""
    return {key: settings[key] for key in PROFILE_KEYS if settings.get(key, "") != ""}


def validate_run_name(name: str) -> str:
    """A single safe path component, used for runs/<name> locally and remotely."""
    if not RUN_NAME.fullmatch(name):
        raise ValueError(f"invalid run name {name!r}: use letters, digits, _ . -")
    return name


def make_upload_filter(source_files: set[str] | None):
    """Upload filter: only source files (``git ls-files``) that is_ignored keeps.

    Untracked scratch files (logs written by ``tee``, notes, outputs) are then
    never uploaded, so a file that grows during the upload cannot break the
    image build. ``None`` (no git available) falls back to is_ignored alone.
    """
    if source_files is None:
        return is_ignored
    directories = {str(parent) for f in source_files for parent in Path(f).parents}

    def ignore(path: Path) -> bool:
        relative = str(Path(path))
        if is_ignored(Path(path)):
            return True
        return relative not in source_files and relative not in directories

    return ignore


def is_ignored(path: Path) -> bool:
    """True for files that must not be uploaded into the Modal image."""
    parts = Path(path).parts
    name = parts[-1] if parts else ""
    return (
        any(part in IGNORED_DIRS for part in parts)
        or name.startswith(".env")
        or name.endswith((".pt", ".pth", ".tmp"))
    )
