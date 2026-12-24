"""Load one archived source tree at a time without changing the snapshots."""

from contextlib import contextmanager
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "01-Baseline-MiniPLE"
ORIGINAL = "02-Original-MTP"
ACCELERATED = "03-Accelerated-MTP"


@contextmanager
def snapshot(folder):
    # Each archived script imports siblings by bare names such as "model".
    # A path change alone would reuse the first snapshot's cached modules.
    src = ROOT / folder / "src"
    names = {path.stem for path in src.glob("*.py")}
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    threads = torch.get_num_threads()
    sys.path.insert(0, str(src))
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        sys.path.remove(str(src))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        torch.set_num_threads(threads)


def tiny_decoder(model_type):
    from model import MiniPLEConfig

    cfg = MiniPLEConfig(
        vocab_size=32, max_seq_len=8, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, ple_dim=4,
        attention_pattern="GL", local_window=3, attn_backend="sdpa",
        loss_backend="chunked", ce_chunk_size=5,
    )
    torch.manual_seed(51)
    model = model_type(cfg)
    # The zero-initialized projections would hide broken attention masks.
    with torch.no_grad():
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(std=0.02)
            block.mlp.fc2.weight.normal_(std=0.02)
    return model
