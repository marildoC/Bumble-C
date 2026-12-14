"""Price the complete conditional update on real ordered microbatches. Timed states are disposable."""
import time
START = time.perf_counter()

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shared-graph", action="store_true",
                        help="Measure the single decoder graph and per-update cue reuse")
    args = parser.parse_args()
    base, out = args.project, args.out
    with tempfile.TemporaryDirectory(prefix="miniple-value-cost-") as cache:
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=cache+"/inductor", TRITON_CACHE_DIR=cache+"/triton",
                          CUDA_CACHE_PATH=cache+"/cuda", TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
                          TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0")
        import numpy as np
        import torch
        import conditional_values as cv
        import track_c as tc
        from model import MiniPLE, MiniPLEConfig
        from sampled_softmax import CandidateBuilder
        from scripts.run_future_supervision import gpu_idle
        from train import MemmapTokenLoader, autocast_context, compile_training_model, make_optimizer
        from validation_reference import sha256_file

        gpu_idle()
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
        dtype = torch.bfloat16
        parent = base/"runs/track_c_temporary_multitoken/milestone_3000.pt"
        if sha256_file(parent) != cv.PARENT_SHA:
            raise ValueError("Wrong cost checkpoint")
        ck = torch.load(parent, map_location="cpu", weights_only=False, mmap=True)
        raw = MiniPLE(MiniPLEConfig.from_checkpoint(ck["model_config"])).to(device)
        raw.load_state_dict(ck["model"])
        opt = make_optimizer(raw, SimpleNamespace(**ck["args"]), device)
        opt.load_state_dict(ck["optimizer"])
        loader = MemmapTokenLoader(base/"data/ultrafineweb_3b/stage1_l2.bin", 20, 2048, device, 1347)
        builder = CandidateBuilder(32768)
        loader.load_state_dict(ck["loader_states"]["stage1"])
        builder.load_state_dict(ck["loader_states"]["sampled_softmax"])
        if (ck["track_c"]["run_id"] != cv.PARENT_RUN or ck["step"] != 2999 or loader.pos != 491520000
                or builder.sweep_offset != 16991 or raw.num_parameters() != 146496016):
            raise ValueError("Parent state does not match the archived trajectory")
        del ck
        ordinary_model = compile_training_model(raw, "max-autotune-no-cudagraphs")
        model = cv.ValueTrainingForward(raw, "max-autotune-no-cudagraphs") if args.shared_graph else ordinary_model
        samples = []
        projections = {}
        setup = time.perf_counter() - START
        journal = (out/"cost-exposures.tsv").open("x",buffering=1)

        def measure(update, denominator, sweep):
            loader.reset((update-1)*163840)
            builder.load_state_dict(sweep)
            n_event = n_cues = 0
            widths = []
            def issue(n, counts):
                journal.write(f"issue\t{update}\t{denominator}\t{n}\t{counts[0]}\t{counts[1]}\n")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            hard_sum = torch.zeros((),device=device)
            composite = torch.zeros_like(hard_sum)
            cue_cache = cv.UpdateCueCache(update,32768) if args.shared_graph and denominator > 0 else None
            for micro in range(4):
                if denominator < 0:
                    x,y=loader.next_batch()
                    issue(x.numel(),(0,0))
                    with autocast_context(device,dtype):
                        loss=(model if denominator == -1 else ordinary_model)(x,y)
                    hard,width,counts=loss.detach(),32768,(0,0)
                else:
                    loss, width, counts, n, hard = cv.sampled_value_batch(
                        model,raw,loader,builder,10240,device,dtype,denominator,update,micro,
                        float(denominator != 0),issue,cue_cache)
                hard_sum.add_(hard/4)
                composite.add_(loss.detach()/4)
                (loss/4).backward()
                widths.append(width)
                n_event += counts[0]
                n_cues += counts[1]
            norm = torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,foreach=True,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            wall = time.perf_counter()-start
            journal.write(f"done\t{update}\t{denominator}\n")
            row=dict(update=update,denominator=denominator,seconds=wall,ordinary=163840,
                     conditional=n_event,unique_cue_forwards=n_cues,widths=widths,hard=float(hard_sum),
                     composite=float(composite),grad_norm=float(norm),
                     peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            samples.append(row)
            print(json.dumps(row),flush=True)
            tc.write_json(out/"cost-progress.json",samples)
            return builder.state_dict()

        initial = builder.state_dict()
        offsets = (3001,3002,3351,3901,4451,5001,5551,5951)
        full_windows = dict(zip(offsets,(6501,6502,6801,7251,7701,8151,8601,9051)))
        sweeps = {}
        next_sweep = initial
        for i, u in enumerate(offsets):
            sweeps[u] = next_sweep
            for den in ((8,0) if i%2==0 else (0,8)):
                next_sweep = measure(u,den,sweeps[u])
            if args.shared_graph:
                # All exact-head windows use pure L2, within the actual cooldown.
                for den in ((-1,-2) if i%2==0 else (-2,-1)):
                    measure(full_windows[u],den,sweeps[u])
        def summarize(den):
            times = {(r["update"],r["denominator"]):r["seconds"] for r in samples}
            warm = offsets[2:]
            sch = [times[u,den]-times[u,0] for u in warm]
            med = {x:statistics.median(times[u,x] for u in warm) for x in (0,den)}
            # Capturing the whole native K/V graph is coverage-independent.
            # Both fresh graphs are additional to the 3,000 checkpoint inclusive prefix.
            cold = max(0,times[offsets[0],8]-statistics.median(times[u,8] for u in warm))
            cold += max(0,times[offsets[0],0]-med[0])
            premium = max(0,statistics.mean(sch),statistics.median(sch))
            forecast = cv.INCUMBENT_SECONDS + setup + cold + 3000*premium + 10.
            return dict(steady_ordinary=med[0],steady_conditional=med[den],paired=sch,
                        premium=premium,additional_cold=cold,forecast=forecast)
        if args.shared_graph:
            baseline=json.loads((out.parent/"preflight.json").read_text())
            archived=tc.events(base/"runs/track_c_temporary_multitoken")
            full_switch=next(r["training_seconds"] for r in archived if r["event"]=="train" and r["step"]==6510)
            first_hard=next(r["hard"] for r in samples if r["update"]==3001 and r["denominator"]==8)
            if abs(first_hard-baseline["rows"][0]["hard"])>3e-5:
                raise ValueError("Shared graph changed the matched pre-update ordinary objective")
            def summarize(den):
                times={(r["update"],r["denominator"]):r["seconds"] for r in samples}
                warm=offsets[2:]
                steady=lambda k:statistics.median(times[full_windows[u] if k<0 else u,k] for u in warm)
                # The ordinary comparator's warmed native sampled graph was measured
                # in the preceding pricing run. Use the faster of its two medians.
                reference=min(v["steady_ordinary"] for v in baseline["projections"].values())
                treated=[times[u,den]-reference for u in warm]
                wash=[times[u,0]-reference for u in warm]
                exact=[times[full_windows[u],-1]-times[full_windows[u],-2] for u in warm]
                premium=lambda xs:max(0.,statistics.mean(xs),statistics.median(xs))
                cold=sum(max(0.,times[full_windows[offsets[0]] if k<0 else offsets[0],k]-steady(k)) for k in (8,0,-1))
                # Verified 10-update native full transition. Reserve 2.70 s per
                # ordinary update before crediting its removable compilation time.
                old_transition=max(0.,full_switch-10*max(2.70,steady(-2)))
                forecast=(cv.INCUMBENT_SECONDS+setup+cold-old_transition+3000*premium(treated)
                          +500*premium(wash)+2750*premium(exact)+10.)
                return dict(steady_ordinary=steady(0),steady_conditional=steady(den),steady_full=steady(-1),
                            native_full=steady(-2),native_sampled_reference=reference,paired=treated,
                            exact_differences=exact,premium=premium(treated),additional_cold=cold,
                            credited_archived_transition=old_transition,forecast=forecast)
        projections[8] = summarize(8)
        den = 8 if projections[8]["forecast"] <= cv.LIMIT_SECONDS else None
        if den is None:
            for u in offsets[1:]:
                # Fresh paired ordinary observation avoids drift across the two measurement windows.
                for mode in ((16,0) if offsets.index(u)%2 else (0,16)):
                    measure(u,mode,sweeps[u])
            projections[16] = summarize(16)
            if projections[16]["forecast"] <= cv.LIMIT_SECONDS:
                den = 16
        summary=dict(selected_denominator=den,projections=projections,setup_seconds=setup,
                     inclusive_limit=cv.LIMIT_SECONDS,incumbent_seconds=cv.INCUMBENT_SECONDS,
                     parent_sha256=cv.PARENT_SHA,source_sha256=sha256_file(ROOT/"conditional_values.py"),
                     model_sha256=sha256_file(ROOT/"model.py"),parameters=raw.num_parameters(),
                     revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                     gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,power.limit,driver_version",
                                                  "--format=csv,noheader"],text=True).strip(),
                     research_exposures=sum(r["ordinary"] for r in samples),
                     auxiliary_events=sum(r["conditional"] for r in samples),
                     unique_cue_forwards=sum(r["unique_cue_forwards"] for r in samples),
                     elapsed_seconds=time.perf_counter()-START,rows=samples,
                     shared_decoder_graph=args.shared_graph, cue_reuse="update" if args.shared_graph else "microbatch")
        tc.write_json(out/"preflight.json",summary)
        print("Feasibility",den,json.dumps(projections),flush=True)
if __name__=="__main__":
    main()

