"""Measure production-shape updates, real scored validation and durable saves on SM86."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import track_c as tc
import train
from multirate import MultirateConfig, MultirateLM, PARAMETERS
from multirate_budget import GPU, TRAIN, projection
from multirate_copy_kernel import copy_loss

SHAPE = (20,2048)
STAGES = {"L2":("stage1_l2",), "mix75":("decay_l2","decay_l2","decay_l2","decay_l3_qa",
          "decay_l2","decay_l2","decay_l2","decay_l3_style"),
          "mix50":("decay_l2","decay_l2","decay_l3_qa","decay_l3_style")}


def gpu(command):
    return subprocess.check_output(command,text=True).strip()


def elapsed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return time.perf_counter()-start, result


def synthetic_batches(m, data, rng):
    """Preserve each sampled microbatch's exact dispatch sizes and repetition pattern.
    A fresh random ID bijection within each bank is used per synthetic update.
    """
    sources = {s:np.memmap(data/(s+".bin"),dtype="<u2",mode="r") for src in STAGES.values() for s in src}
    bank = m.bank_ids.cpu().numpy()
    need = math.prod(SHAPE)
    batches, stats = {}, {}
    H,K = m.cfg.shortlist,m.tail_size
    for stage, pattern in STAGES.items():
        batches[stage],stats[stage] = [],[]
        for step in range(6):
            perm = np.concatenate([rng.permutation(bank[:H]), *(
                rng.permutation(bank[i:i+K]) for i in range(H,len(bank),K))])
            lookup = perm[m.cpu_map].astype(np.uint16)
            group_counts = np.zeros(m.cfg.groups+1,dtype=np.int64)
            update = []
            for micro in range(4):
                src = sources[pattern[(4*step+micro)%len(pattern)]]
                start = int(rng.integers(0, len(src)-need-1))
                raw = src[start:start+need+1]
                ids = lookup[raw]
                codes = np.maximum(0,(m.cpu_map[ids[1:]]-H)//K+1)
                group_counts += np.bincount(codes,minlength=len(group_counts))
                update.append(ids)
            batches[stage].append(update)
            stats[stage].append(group_counts.tolist())
    return batches,stats


def gradients():
    torch.manual_seed(47)
    b,t,d = 2,73,64
    q,k = [torch.randn((b,t,d),device="cuda",dtype=torch.bfloat16,requires_grad=True) for _ in range(2)]
    g = torch.randn((b,t),device="cuda",requires_grad=True)
    gen = (-4+torch.randn_like(g)).detach().requires_grad_()
    x = torch.randint(0,11,(b,t),device="cuda")
    y = torch.cat((x[:,1:],torch.full_like(x[:,:1],31)),dim=1)
    # Force repeated matches, a match at j=t and no-match rows including the final token.
    y[:,2] = x[:,2]
    upstream = torch.randn_like(g)
    u = q.float()@k.float().transpose(1,2)/math.sqrt(d)+g[:,:,None]
    u = u.masked_fill(torch.ones(t,t,dtype=torch.bool,device="cuda").triu(1),-torch.inf)
    hit = u.masked_fill(x[:,None,:]!=y[:,:,None],-torch.inf)
    reference = torch.nn.functional.softplus(u.logsumexp(-1))-torch.cat((gen[:,:,None],hit),-1).logsumexp(-1)
    fused = copy_loss(q,k,g,gen,x,y)
    grads = [torch.autograd.grad(z,(q,k,g,gen),upstream) for z in (reference,fused)]
    err = [((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-8)).item() for a,b in zip(*grads)]
    loss_error = (reference-fused).abs().max().item()
    if loss_error > .001 or max(err)>.02 or not all(math.isfinite(x) for x in [*err,loss_error]):
        raise ValueError(f"GPU copy oracle mismatch: {loss_error}, {err}")
    return {"max_loss_error":loss_error,"relative_gradient_errors":err}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("data",type=Path)
    args = parser.parse_args()
    out,data = args.out,args.data
    identity = gpu(["nvidia-smi","--query-gpu=uuid,power.limit,driver_version","--format=csv,noheader,nounits"]).split(", ")
    if identity != [GPU,"300.00","595.99.02"] or torch.cuda.get_device_capability() != (8,6):
        raise ValueError(f"Hardware mismatch: {identity}")
    versions = {p:importlib.metadata.version(p) for p in ("torch","flash-attn","triton","liger-kernel")}
    if list(versions.values()) != ["2.8.0+cu128","2.8.3.post1","3.4.0","0.8.4"]:
        raise ValueError(f"Software mismatch: {versions}")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1337)
    oracle = gradients()
    print("copy oracle",oracle,flush=True)
    setup_start = time.perf_counter()
    cfg = MultirateConfig(attn_backend="flash")
    model = MultirateLM(cfg,data/"tokenizer.json").cuda()
    if model.num_parameters()!=PARAMETERS:
        raise ValueError("Parameter count mismatch")
    params = argparse.Namespace(lr=.0006,muon_lr=.0008,weight_decay=.1,beta1=.9,beta2=.95,
                                muon_momentum=.95,muon_ns_steps=5,compile=True)
    opt = train.make_optimizer(model,params,torch.device("cuda"))
    train.compile_training_model(model,"max-autotune-no-cudagraphs")
    batches,distribution = synthetic_batches(model,data,np.random.default_rng(1337))
    setup = time.perf_counter()-setup_start

    def update(chunks):
        last = None
        for chunk in chunks:
            cpu = np.array(chunk,dtype=np.int64,copy=True)
            data_gpu = torch.from_numpy(cpu).pin_memory().to("cuda",non_blocking=True)
            x,y = data_gpu[:-1].reshape(SHAPE),data_gpu[1:].reshape(SHAPE)
            packed = model.pack_targets(cpu[1:],x.device)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                last = model(x,y,packed=packed)/4
            last.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return last.detach()

    cold,_ = elapsed(lambda:update(batches["L2"][0]))
    print("first compiled update seconds",cold,flush=True)
    # Two unmeasured warmups, followed by interleaved source-matched updates.
    for index in (1,2):
        update(batches["L2"][index])
    times = {key:[] for key in STAGES}
    for index in range(6):
        for key in STAGES:
            opt.record_diagnostics = index==0
            dt,_ = elapsed(lambda:update(batches[key][index]))
            times[key].append(dt)
        print("representative round",index+1,{k:round(s[-1],4) for k,s in times.items()},flush=True)
    peak_rep = torch.cuda.max_memory_reserved()
    rng = np.random.default_rng(48)
    stress = {}
    for name,length in (("single_group",model.tail_size),("all_groups",cfg.vocab_size-cfg.shortlist)):
        ids = model.bank_ids.cpu().numpy()
        chunks = [ids[cfg.shortlist+rng.integers(length,size=math.prod(SHAPE)+1)].astype(np.uint16)
                  for _ in range(4)]
        torch.cuda.reset_peak_memory_stats()
        dt,_ = elapsed(lambda:update(chunks))
        stress[name] = dict(seconds=dt,reserved=torch.cuda.max_memory_reserved(),allocated=torch.cuda.max_memory_allocated())
    print("tail memory stress",stress,flush=True)
    loader = train.MemmapTokenLoader(data/"val_l2.bin",20,2048,torch.device("cuda"),1387)
    checks = [elapsed(lambda:train.evaluate(model,loader,128,torch.device("cuda"),torch.bfloat16)) for _ in range(2)]
    print("complete frozen evaluations",checks,flush=True)
    if not math.isfinite(checks[0][1]) or abs(checks[0][1]-checks[1][1])>1e-5:
        raise ValueError("Unstable full validation")
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
        x,y = loader.next_batch(batch_size=2)
        f = model.features(x)
        gen = model.generator_target(f[0],y,model.pack_targets(y.cpu().numpy(),y.device))
        selected = copy_loss(f[1],f[2],f[3],gen,x,y).mean()
        oracle_ce = model.eval()(x,y)
        model.train()
        mixture_error = abs((selected-oracle_ce).item())
        if not math.isfinite(mixture_error) or mixture_error>.001:
            raise ValueError(f"Selected/dense mixture CE mismatch {mixture_error}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        target = Path(tmp)
        (target/"segments"/"timing").mkdir(parents=True)
        scaler = torch.amp.GradScaler("cuda",enabled=False)
        objective = lambda path: train.save_checkpoint(path,model,opt,0,{"val":loader.state_dict()},
                                                        params,{"tokens_per_step":163840},scaler)
        save,_ = elapsed(lambda:tc.publish_checkpoint(target,["target.pt"],objective,"timing"))
        saved_bytes = (target/"target.pt").stat().st_size
    rates = {k:statistics.median(v) for k,v in times.items()}
    steady = (rates["L2"]*9155+rates["mix75"]*3662+rates["mix50"]*3183)/16000
    val = max(c[0] for c in checks)
    cold_extra = setup+max(0,cold-rates["L2"])+20 # cover interpreter and process setup
    estimate = projection(steady,cold_extra,val,save)
    peak = max(peak_rep,torch.cuda.max_memory_reserved(),*(s["reserved"] for s in stress.values()))
    headroom = torch.cuda.get_device_properties(0).total_memory-peak
    report = dict(revision=gpu(["git","rev-parse","HEAD"]),gpu_uuid=GPU,packages=versions,
        corpus=json.loads((data/tc.MANIFEST).read_text()),curves_sha256=hashlib.sha256((out/"funding-curves.json").read_bytes()).hexdigest(),
        oracle=oracle,mean_mixture_error=mixture_error,parameters=PARAMETERS,active=model.active_inventory(),
        source_histograms=distribution,representative_seconds=times,phase_medians=rates,steady_s=steady,
        setup_s=setup,cold_update_s=cold,cold_extra_s=cold_extra,representative_peak_reserved=peak_rep,
        stress=stress,validation_s=val,validation_trials=checks,checkpoint_s=save,checkpoint_bytes=saved_bytes,
        headroom_bytes=headroom,projected_16000_s=estimate,passed=estimate<=TRAIN and headroom>=2**30)
    tc.write_json(out/"feasibility.json",report)
    print("funding decision",report["passed"],"projected seconds",estimate,"headroom GiB",headroom/2**30,flush=True)


if __name__=="__main__":
    main()
