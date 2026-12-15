"""One-based update numbers in the CLI and reports, zero-based steps in the trainer."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "02-Accelerated-MTP"
SRC = MODEL / "src"
RECIPE = json.loads((MODEL / "configs/training.json").read_text(encoding="utf-8"))
BASE = RECIPE["schedule_at_launch"]
TOKENS = BASE["tokens_per_step"]
CAP = BASE["total_steps"]
GRID = RECIPE["arguments"]["eval_interval"]
TARGET = 3.0082439556717873
RATE_CHANGE = 6000
MULTIPLIER = BASE["lr_multiplier"]

# Original checkpoint bytes, before the schedule was committed at the 9,250 save.
PARENTS = {
    "348b7d0377b314a8003e707239455d9d7cf12d0df5ff69e731649217ebdd0e0a": 4250,
    "40bc102de0820c20f98fdd2ce3e8fdc8d221aba5b7eefb94cd40d6c9760188e8": 6000,
    "2aecd2b655171d66a99903e2856c64eb39ddc5bf9276ee2466d685fee76c1d2b": 9250,
}


@dataclass(frozen=True)
class Plan:
    updates: int = 12250
    cooldown: int = 2750
    seed: int = 1337

    def __post_init__(self):
        if not (2 <= self.cooldown and RATE_CHANGE < self.switch and self.updates <= CAP):
            raise ValueError(f"Require 6000 < updates - cooldown, cooldown >= 2 and updates <= {CAP}")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must fit an unsigned 32-bit integer")

    @property
    def switch(self):
        return self.updates - self.cooldown

    def multiplier(self, step):
        return 1.0 if step < RATE_CHANGE else MULTIPLIER

    def candidates(self, step):
        from sampled_softmax import pr360_candidate_count

        return pr360_candidate_count(step, CAP, 32768, full_start_step=self.switch)

    def schedule(self):
        from sampled_softmax import schedule_transitions

        return dict(tokens_per_step=TOKENS, optimization_steps=self.updates,
                    warmup_steps=BASE["warmup_steps"], cooldown_start=self.switch,
                    full_head_start=self.switch, cooldown_shape="1-sqrt(progress)",
                    multiplier_after_6000=MULTIPLIER, mix_start_steps=BASE["mix_start_steps"],
                    stage1_steps=BASE["stage1_steps"], sampled_softmax="pr360",
                    vocabulary_transitions=schedule_transitions(CAP, 32768, full_start_step=self.switch))

    def describe(self):
        changes = self.schedule()["vocabulary_transitions"]
        return dict(**asdict(self), predicted_tokens=self.updates * TOKENS,
                    warmup_updates=BASE["warmup_steps"], reduced_rate_from=RATE_CHANGE + 1,
                    cooldown_from=self.switch + 1,
                    vocabulary_by_first_update={i + 1: width or 32768 for i, width in changes},
                    validation_interval=GRID, target_ce=TARGET)

    def validate_parent(self, update):
        if self.seed != 1337 or update > self.switch:
            raise ValueError("A historical parent requires seed 1337 and a cooldown after the parent")


def settings(plan, data, out):
    """Reuse the recorded training constants without replaying the old launch arguments."""
    from argparse import Namespace

    args = dict(RECIPE["arguments"])
    for key in ("branch_from", "resume", "joint_study", "stop_after_update", "dense_endpoint"):
        args.pop(key)
    args.update(seed=plan.seed, data_dir=str(data), out_dir=str(out),
                dense_endpoint=plan.updates, save_interval=GRID)
    return Namespace(**args)
