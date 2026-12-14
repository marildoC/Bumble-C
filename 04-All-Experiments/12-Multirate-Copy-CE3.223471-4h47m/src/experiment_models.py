"""Restore the architecture named by a trusted checkpoint."""
from model import MiniPLE, MiniPLEConfig


def checkpoint_config(config):
    if config.get("architecture_version") == 3:
        from multirate import MultirateConfig
        cfg = MultirateConfig(**config)
        cfg.validate()
        return cfg
    return MiniPLEConfig.from_checkpoint(config)


def build_model(config, tokenizer=None):
    if config.architecture_version == 3:
        from multirate import MultirateLM
        return MultirateLM(config, tokenizer)
    return MiniPLE(config)
