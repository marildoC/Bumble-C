"""Run the archived FP16 decoder with a configurable schedule, without legacy launch receipts."""
import math
from pathlib import Path
import random

import numpy as np
import torch

import future_supervision as fs
from future_run import FutureRun
from model import MiniPLEConfig
from range_execution import RangeScaledTrainingModel, decoder_math, make_scaler
from sampled_softmax import CandidateBuilder
import train as core

from .recipe import BASE, RECIPE, TOKENS
from .state import validate_state


class Health(FutureRun):
    """Reuse the original clip counter, validation hooks and numerical stop thresholds."""

    def __init__(self, meter, previous):
        self.meter = meter
        self.joint = True  # Begin monitoring consecutive clips after the 62-step warmup.
        self.consecutive_clips = previous.get("consecutive_clips", 0)
        self.peak_clips = previous.get("peak_clips", 0)
        self.gate_warnings = previous.get("gate_warnings", 0)

    def state(self):
        return dict(consecutive_clips=self.consecutive_clips, peak_clips=self.peak_clips,
                    gate_warnings=self.gate_warnings)


def loaders(args, device):
    def stream(name, offset):
        return core.MemmapTokenLoader(Path(args.data_dir) / name, args.micro_batch,
                                      args.seq_len, device, args.seed + offset)

    stage1 = stream("stage1_l2.bin", 10)
    l2 = stream("decay_l2.bin", 20)
    mixed = core.DecayMixtureLoader(l2, stream("decay_l3_qa.bin", 30),
                                   stream("decay_l3_style.bin", 40))
    return stage1, mixed, l2, stream("val_l2.bin", 50), CandidateBuilder(32768)


def active_stream(streams, step):
    stage1, mixed = streams[:2]
    if step < BASE["mix_start_steps"]:
        return stage1
    # Corpus boundaries are independent of the selected learning-rate horizon.
    mixed.set_pattern(mixed.stable_pattern if step < BASE["stage1_steps"] else mixed.cooldown_pattern)
    return mixed


def require_cuda():
    import model
    import range_execution

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Select one native BF16 CUDA device with CUDA_VISIBLE_DEVICES")
    if not (model._FLASH_ATTN_AVAILABLE and model._LIGER_AVAILABLE and range_execution.triton):
        raise RuntimeError("Install FlashAttention, Liger and Triton using the archived install script")


class Engine:
    def __init__(self, args, device, state=None):
        self.args = args
        self.device = device
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.streams = loaders(args, device)
        self.raw = fs.FutureSupervisionModel(MiniPLEConfig.from_checkpoint(RECIPE["model"])).to(device)
        self.optimizer = core.make_optimizer(self.raw, args, device)
        self.scaler = make_scaler(device.type, torch.bfloat16, "fp16")
        self.done = 0
        if state is not None:
            validate_state(state)
            self.raw.load_state_dict(state["model"], strict=True)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            core.restore_loader_states(state["loader_states"], *self.streams)
            self.done = state["step"] + 1
            torch.set_rng_state(state["torch_rng"])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng"])

    def compile(self):
        self.raw.train()
        self.runner = RangeScaledTrainingModel(self.raw, self.args.compile_mode, "fp16")

    def update(self, plan):
        step, args = self.done, self.args
        stream = active_stream(self.streams, step)
        requested = plan.candidates(step)
        weights = fs.future_weights(step + 1)
        lr = core.scheduled_learning_rate(
            self.optimizer, args.lr, step, plan.updates, plan.switch, BASE["warmup_steps"],
            True, plan.multiplier(step)
        )
        self.optimizer.record_diagnostics = (step + 1) % args.log_interval == 0
        objective = torch.zeros((), device=self.device)
        widths = []
        tokens = 0
        with decoder_math():
            self.runner.prepare_update(full=not requested)
            for _ in range(args.grad_accum):
                if requested:
                    loss, width, _, count, _ = fs.sampled_batch(
                        self.runner, stream, self.streams[-1], requested,
                        self.device, torch.bfloat16, weights
                    )
                else:
                    x, y = stream.next_batch()
                    with core.autocast_context(self.device, torch.bfloat16):
                        loss = self.runner(x, y)
                    width, count = 32768, x.numel()
                widths.append(width)
                tokens += count
                loss = loss / args.grad_accum
                objective.add_(loss.detach().float())
                self.scaler.scale(loss).backward()

        value = float(objective)
        if tokens != TOKENS or not math.isfinite(value):
            raise FloatingPointError(f"Invalid microbatch count or loss at update {step + 1}")
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.raw.parameters(), args.grad_clip,
                                             foreach=True, error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(self.device)
        self.done += 1
        return dict(loss=value, grad_norm=float(norm), adamw_lr=lr,
                    normuon_lr=self.optimizer.param_groups[0]["lr"],
                    candidate_min=min(widths), candidate_max=max(widths))

    def validate(self, monitor):
        with monitor.health_probe(self.raw):
            ce = core.evaluate(self.raw, self.streams[3], self.args.eval_sequences,
                               self.device, torch.bfloat16)
        values = monitor.health
        if not all(map(math.isfinite, (ce, values["projection_rms"], values["feature_share"],
                                       values["max_row_ratio"], *values["late_gate_ratios"]))):
            raise FloatingPointError(f"Nonfinite validation at update {self.done}")
        return ce

    def save(self, path, plan, counters):
        core.save_checkpoint(path, self.raw, self.optimizer, self.done - 1,
                             core.all_loader_states(*self.streams), self.args, plan.schedule(),
                             self.scaler, counters)
