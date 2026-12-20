"""On the assigned card, inspect the real fork and both schedules. No backward or optimizer step."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cooldown as cd
import track_c as tc
from scripts.joint_rates import commit, read, require
from scripts.run_future_supervision import GPU, gpu_idle
from validation_reference import sha256_file


def exact_tensors(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        require(torch.equal(a.cpu(),b.cpu()) and a.dtype == b.dtype, "Tensor changed")
        return 1
    if isinstance(a, dict):
        require(a.keys()==b.keys(), "Different state keys")
        return sum(exact_tensors(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        require(len(a)==len(b),"Different state length")
        return sum(exact_tensors(x,y) for x,y in zip(a,b))
    require(a==b,"Different scalar state")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    out = parser.parse_args().out
    gpu_idle()
    require(os.environ["CUDA_VISIBLE_DEVICES"] == GPU, "Unexpected device allocation")
    proposal = read(out/"experiment.json")
    require(proposal["revision"] == commit() and not (out/"run_id").exists(),"Wrong checkout or active study")
    cd.check_capacity(out)
    with tempfile.TemporaryFile(dir=out/"weights") as tmp:
        # Allocate, then release only our own temporary reservation.
        allocation = 8*1_410_000_000
        os.posix_fallocate(tmp.fileno(),0,allocation)
    data = Path(proposal["data"])
    fork = Path(proposal["command"][-1])
    require(sha256_file(fork)==cd.SHA,"Wrong checkpoint")
    import torch
    import train
    import future_supervision as fs
    from range_execution import make_scaler
    from sampled_softmax import CandidateBuilder, pr360_candidate_count
    start = time.monotonic()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    ck = torch.load(fork,weights_only=False,map_location="cpu",mmap=True)
    prior = read(out/"preflight.json")
    cd.check_parent(ck,cd.SHA,prior["acceleration"]["sources"])
    cfg = train.MiniPLEConfig.from_checkpoint(ck["model_config"])
    model = fs.FutureSupervisionModel(cfg).to(device)
    model.load_state_dict(ck["model"],strict=True)
    args = SimpleNamespace(**ck["args"])
    opt = train.make_optimizer(model,args,device)
    opt.load_state_dict(ck["optimizer"])
    scaler = make_scaler("cuda",torch.bfloat16,"fp16")
    scaler.load_state_dict(ck["scaler"])
    require(scaler.state_dict()==ck["scaler"],"Scaler mismatch")
    torch.cuda.set_rng_state_all(ck["cuda_rng"])
    torch.set_rng_state(ck["torch_rng"])
    require(exact_tensors(torch.cuda.get_rng_state_all(),ck["cuda_rng"]) == 1 and
            torch.equal(torch.get_rng_state(),ck["torch_rng"]), "RNG mismatch")
    loaders = [train.MemmapTokenLoader(data/name,20,2048,device,1337+i*10)
               for i,name in enumerate((*tc.STREAMS,"val_l2.bin"),1)]
    l2,late,qa,style,val = loaders
    mix = train.DecayMixtureLoader(late,qa,style)
    builder = CandidateBuilder(32768)
    train.restore_loader_states(ck["loader_states"],l2,mix,late,val,builder)
    require(l2.pos==983040000 and builder.state_dict()["sweep_offset"]==28170,"Position error")
    model.eval()
    ce = train.evaluate(model,val,128,device,torch.bfloat16)
    require(ce==cd.CE, "Frozen CE mismatch")
    checkpoints = {}
    max_error = 0.
    for elapsed,k in ((15245.,9250),(15244.,9500)):
        plan = {}
        h,first = cd.configure(plan,cd.choose(elapsed,1.57,4.6,True))
        require((first,h)==(k,k+2750),"Wrong boundary")
        rates = {}
        for u in range(6001,h+1):
            lr = train.scheduled_learning_rate(opt,args.lr,u-1,h,k,62,True,plan["lr_multiplier"])
            step = 1. if u<=k else 1.-math.sqrt((u-k-1)/2749)
            actual = [opt.param_groups[0]["lr"],opt.adamw.param_groups[0]["lr"]]
            max_error = max(max_error,abs(actual[0]-.001152*step),abs(actual[1]-.000864*step))
            width = pr360_candidate_count(u-1,18310,32768,full_start_step=first) or 32768
            require(lr==actual[1] and width==(10240 if u<=k else 32768),"Wrong AdamW group or vocabulary")
            if u in (6001,6250,9155,9156,k,k+1,k+2,h-1,h):
                rates[u]=dict(lrs=actual,width=width)
        require(max_error<1.e-15 and actual==[0.,0.],"Rate error")
        checkpoints[h]=rates
    # Return the in-memory groups to exactly the saved rate before the tensor comparison.
    train.apply_learning_rate(opt,args.lr,1.)
    weights = exact_tensors(ck["model"],model.state_dict())
    current = opt.state_dict()
    count = exact_tensors(ck["optimizer"]["state"], current["state"])
    count += exact_tensors(ck["optimizer"]["adamw"]["state"], current["adamw"]["state"])
    require(weights==239 and count==608 and model.num_parameters()==146496016, "Incomplete state")
    result = dict(revision=commit(),preflight=sha256_file(out/"preflight.json"),parent=cd.SHA,
                  gpu=torch.cuda.get_device_name(),ce=ce,targets=262144,model_tensors=weights,
                  optimizer_tensors=count,parameters=model.num_parameters(),backward_scale=scaler.get_scale(),
                  next_l2_position=l2.pos,sampler=builder.state_dict(),checkpoint_capacity_test=allocation,
                  schedule_rows=12250,max_abs_error=max_error,boundaries=checkpoints,
                  training_updates=0,elapsed_seconds=time.monotonic()-start)
    tc.write_json(out/"hardware.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
