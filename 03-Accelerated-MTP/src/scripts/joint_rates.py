"""Prepare, execute or score the bounded joint-rate study on the assigned RTX 3090."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joint_study as js
import track_c as tc
from scripts.run_future_supervision import GPU, gpu_idle, published_result, recovery_state
from validation_reference import sha256_file

PANEL_SHA = "639f4b60cb3c390bab46eb276a87a166e4c5fa6d50558ca1825c18aaaa698d79"
OLD_LOG = "f67795d70d36f455b13ab28a637ceb51087c406622fd6d6da3718f1372925aca"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def commit():
    return subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()


def lock(arm, prior):
    require(sha256_file(prior/"preflight.json")==js.PARENT_LOCK, "Wrong accelerator evidence")
    receipt = read(prior/"preflight.json")
    sources = {f:sha256_file(ROOT/f) for f in tc.training_sources(True,True) | {"joint_study.py"}}
    old = receipt["acceleration"]["sources"]
    require(old.keys()==sources.keys()-{"joint_study.py"} and
            all(old[k]==sources[k] for k in old.keys()-{"train.py","track_c.py","future_run.py"}),
            "Unexpected change in model, kernels, objectives or optimizer")
    for field,name in (("measurement","fp16"),("precision","precision"),("reference","parent")):
        require(receipt[field+"_sha256"] == sha256_file(ROOT/"experiments/mtp_continuous_3090"/(name+".jsonl")),
                "Incorrect parent verification record")
    receipt["acceleration"].update(sources=sources, recipe=js.recipe(arm))
    rates = receipt["steady_seconds"]
    tail = (js.END-js.START)*rates["exact"]
    warm = 2999*rates["mtp"] + (js.START-2999)*rates["ordinary"] if arm=="double" else 0
    forecast = (0 if warm else js.PARENT_SECONDS) + 1.02*(warm+tail) + 250 + (22 if warm else 5)*5
    require(forecast <= js.LIMIT[arm], "Insufficient time")
    receipt.update(horizon=js.END, joint_study=js.contract(arm), forecast_seconds=forecast)
    return receipt


def plan(arm, project, prior):
    command = ["bash","scripts/train.sh","--track-c","--normuon","--future-supervision","candidate",
               "--range-scaled-mlp","--accelerator","fp16","--joint-study",arm,"--dense-endpoint",str(js.END)]
    if arm == "control":
        command += ["--branch-from",str(prior/"milestone_4250.pt")]
    return dict(track="C research", revision=commit(), original=js.PARENT_REV, command=command,
                joint_study=js.contract(arm), data=str(project/"data/ultrafineweb_3b"),
                logical_targets=js.END*163840, seed=1337, evaluation="frozen ordinary CE and 256 paired passages",
                comparison="Same 1250-update 1-sqrt full-head cooldown, first full update 4251",
                evidence=js.PARENT_LOCK, panel=PANEL_SHA, panel_split="confirm", thresholds=[.005,.015,.030])


def rehearse(out, data, arm, proposal):
    """Parse the real launcher without CUDA. Exercise the actual control fork and same-arm locks."""
    import torch
    import train
    from future_run import FutureRun
    from scripts.check_prepared_acceleration import capture_cli
    sources = read(out/"preflight.json")["acceleration"]["sources"]
    meta = read(data/"metadata.json")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for f in ("metadata.json","baselines/validation/val_l2.bin","baselines/validation/tokenizer.json"):
            (root/f).parent.mkdir(exist_ok=True,parents=True)
            (root/f).touch()
        (root/"scripts").mkdir()
        shutil.copyfile(ROOT/"scripts/train.sh",root/"scripts/train.sh")
        (root/"capture").write_text('#!/bin/bash\nif [[ "$2" == launch ]]; then printf "%s\\0" "$@" > "$OUT_DIR/argv"; fi\n')
        (root/"nvidia-smi").write_text('#!/bin/bash\nif [[ "$3" == --query-gpu=uuid ]]; then echo test-only; fi\n')
        for f in ("capture","nvidia-smi"):
            (root/f).chmod(0o700)
        tmp = root/"prepared"
        tmp.mkdir()
        for f in ("preflight.json","gate-reference.json"):
            shutil.copyfile(out/f,tmp/f)
        fork = Path(proposal["command"][-1]) if arm in js.PARENT_HASHES else None
        for recovery in (False,True):
            cmd = proposal["command"]
            if recovery and fork:
                cmd = cmd[:-2]
            args = capture_cli(dict(command=cmd),root,recovery,None if recovery else fork)
            meter = SimpleNamespace(out=tmp, segment=str(recovery), sources=sources,
                                    corpus=read(data/tc.MANIFEST),run_id="rehearsal")
            (tmp/"segments"/meter.segment).mkdir(parents=True)
            study = FutureRun(args,meter,data,meta)
            study.journal.close()
            contract = js.contract(arm)
            require((study.cooldown, study.horizon) == (contract["cooldown_after"], contract["endpoint"]),
                    "Incorrect finish")
            if recovery:
                study.restore(saved)
                require(study.state()==saved, "Gate or exposure state lost")
            else:
                if fork:
                    meter._restore_state = tc.RunMeter._restore_state.__get__(meter)
                    ck = tc.RunMeter.load_checkpoint(meter,args,fork)
                    study.restore(ck["track_c"]["future_supervision"])
                    model = train.MiniPLE(train.MiniPLEConfig.from_checkpoint(ck["model_config"]))
                    model.load_state_dict(ck["model"],strict=True,assign=True)
                    opt = train.make_optimizer(model,args,torch.device("cpu"))
                    opt.load_state_dict(ck["optimizer"])
                    require(ck["scaler"]["scale"]==65536 and "cuda_rng" in ck,"Incomplete CUDA continuation")
                saved = study.state()


def prepare(project, prior, suite):
    from scripts.track_c_launch import check_manifest
    gpu_idle()
    data = project/"data/ultrafineweb_3b"
    check_manifest(data)
    require(sha256_file(data/tc.MANIFEST)==js.CORPUS, "Corpus differs")
    require(sha256_file(prior/"gate-reference.json")==tc.MTP_GATE_SHA and
            sha256_file(prior/"metrics.jsonl")==OLD_LOG, "Wrong gate or parent metrics")
    require(sha256_file(project/"runs/track_c_passage_readout/geometry-panels.json")==PANEL_SHA, "Wrong panel")
    require((prior/"run_id").read_text().strip()==js.PARENT_RUN,"Wrong experiment")
    saved = next(e for e in tc.events(prior) if e["event"]=="checkpoint" and e["step"]==js.START)
    require(saved["seconds"]==js.PARENT_SECONDS and "milestone_4250.pt" in saved["roles"], "Bad parent clock")
    suite.mkdir(parents=True, exist_ok=False)
    for arm in js.ARMS:
        out = suite/arm
        out.mkdir()
        if arm=="control":
            (out/"rolling").symlink_to(tempfile.mkdtemp(prefix="miniple-control-",dir="/dev/shm"))
        js.check_capacity(out,arm)
        proposal = plan(arm,project,prior)
        tc.write_json(out/"preflight.json",lock(arm,prior))
        tc.write_json(out/"experiment.json",proposal)
        shutil.copyfile(prior/"gate-reference.json",out/"gate-reference.json")
        rehearse(out,data,arm,proposal)
        print("Verified",arm,"and resume",flush=True)
    tc.write_json(suite/"ready.json",dict(revision=commit(),parent=js.PARENT_SHA, time=time.time()))

def verify_arm(arm,project,prior,suite):
    out = suite/arm
    proposed = plan(arm,project,prior)
    require(read(out/"experiment.json")==proposed and read(out/"preflight.json")==lock(arm,prior)
            and sha256_file(out/"gate-reference.json")==tc.MTP_GATE_SHA,"Changed study plan")
    return proposed


def execute(arm,project,prior,suite,recover):
    out = suite/arm
    proposed = verify_arm(arm,project,prior,suite)
    result = published_result(out)
    if result is None:
        if arm=="control" and not (out/"rolling").is_dir():
            # A host restart loses tmpfs, but never changes the authenticated prefix.
            scratch = out/"rolling"
            require(scratch.is_symlink() and scratch.readlink().parent==Path("/dev/shm") and
                    scratch.readlink().name.startswith("miniple-control-"),"Invalid rolling recovery location")
            scratch.readlink().mkdir(mode=0o700)
        cmd = proposed["command"].copy()
        if (out/"run_id").exists():
            require(recover, "Interrupted arm requires explicit recovery")
            if arm=="control":
                cmd = cmd[:-2]
            cmd += ["--resume",str(recovery_state(out))]
        gpu_idle()
        env = dict(os.environ,PYTHON=sys.executable,GPU_ID="0",DATA_DIR=proposed["data"],OUT_DIR=str(out),
                   OMP_NUM_THREADS="4",TORCHINDUCTOR_COMPILE_THREADS="4",PYTHONDONTWRITEBYTECODE="1")
        print("Starting",arm,cmd,flush=True)
        with (out/"launch.log").open("a") as log:
            subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        result = published_result(out)
    require(result is not None, "Missing terminal evidence")
    print(arm,result,flush=True)
    require(result["reason"]=="planned_endpoint" and result["step"]==js.END and result["eligible"]
            and result["consumed_tokens"]==js.END*163840
            and result["logical_auxiliary_events"]==list(js.AUX),
            "Stopped early or encountered replay. No automatic progression.")
    return result


def audit(out,arm):
    import torch
    result = read(out/"outcome.json")
    rows = tc.surviving(tc.events(out))
    v = [e for e in rows if e["event"]=="validation"]
    first = 0 if arm=="double" else js.START
    require([e["step"] for e in v]==list(range(first+250,js.END+1,250)) and
            all(e["eligible"] and e["full_vocabulary"] and math.isfinite(e["loss"]) for e in v),
            "Invalid validation history")
    if arm=="control":
        require(rows[0]["parent"]["sha256"]==js.PARENT_SHA,"Incorrect inherited prefix")
    else:
        require(rows[0]["parent"] is None and (out/"milestone_4250.pt").is_file(),"Missing scratch fork")
    for e in (e for e in rows if e["event"]=="train"):
        u = e["step"]
        factor = min(u/62,1) if u<=js.START else 1-math.sqrt((u-js.START-1)/(js.END-js.START-1))
        require(all(math.isclose(e[k],factor*js.recipe(arm)[k]) for k in ("lr","muon_lr")) and
                e["backward_scale"]==65536 and e["candidate_min"]==e["candidate_max"]==
                (10240 if u<=js.START else 32768), "Unexpected LR, vocabulary or loss scale")
    path = out/result["checkpoint"]
    require(sha256_file(path)==result["sha256"],"Endpoint digest mismatch")
    ck = torch.load(path,weights_only=False,map_location="cpu",mmap=True)
    s = ck["track_c"]
    require(s["run_id"]==(out/"run_id").read_text().strip() and ck["step"]+1==js.END and
            ck["args"]["joint_study"]==arm and ck["schedule"]["cooldown_start"]==js.START and
            ck["loader_states"]["stage1"]["pos"]==js.END*163840 and
            ck["loader_states"]["sampled_softmax"]["sweep_offset"]==229 and
            s["future_supervision"]["preflight_sha256"]==sha256_file(out/"preflight.json") and
            all(g["lr"]==0 for g in ck["optimizer"]["param_groups"]),"Invalid finish")
    def check(v):
        if isinstance(v,dict):
            for item in v.values():
                check(item)
        elif torch.is_tensor(v):
            require(bool(torch.isfinite(v).all()),"Nonfinite saved tensor")
    check(ck["model"])
    check(ck["optimizer"])
    return path


def score(project,suite):
    import numpy as np
    import torch
    from model import MiniPLE,MiniPLEConfig
    import torch.nn.functional as F
    from validation_reference import VALIDATION_SHA256
    gpu_idle()
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    start = time.monotonic()
    panel = project/"runs/track_c_passage_readout/geometry-panels.json"
    data = project/"data/ultrafineweb_3b"
    require(sha256_file(panel)==PANEL_SHA and sha256_file(data/"val_l2.bin")==VALIDATION_SHA256,
            "Incorrect paired examples")
    split = read(panel)["splits"]["confirm"]
    offsets, docs = split["offsets"], sum(split["documents"],[])
    require(len(set(offsets))==len(offsets)==256 and min(offsets)>=128*2048 and len(docs)==len(set(docs))
            and split["source"]=="val_l2.bin","Invalid panel exclusion")
    val = np.memmap(data/"val_l2.bin",mode="r",dtype="<u2")
    scores, endpoints = {}, {}
    # Do both standalone CUDA evaluations before allocating a persistent CUDA context.
    for arm in js.ARMS:
        out = suite/arm
        path = audit(out,arm)
        subprocess.run([sys.executable,"scripts/evaluate_loss.py","--checkpoint",str(path),"--batch-size","20",
                        "--out",str(out/"validation.json"),"--device","cuda","--dtype","bf16"],check=True,cwd=ROOT)
        ev, record = read(out/"validation.json"),read(out/"outcome.json")
        require(ev["checkpoint_sha256"]==record["sha256"] and abs(ev["loss"]-record["ce"])<1.e-5,
                "Frozen validation does not reproduce")
        endpoints[arm]=record
    with torch.inference_mode():
        for arm in js.ARMS:
            out=suite/arm
            path=out/endpoints[arm]["checkpoint"]
            ck=torch.load(path,weights_only=False,map_location="cpu",mmap=True)
            model=MiniPLE(MiniPLEConfig.from_checkpoint(ck["model_config"]))
            model.load_state_dict(ck["model"],strict=True)
            del ck
            model.cuda().eval()
            losses=[]
            for i in range(0,len(offsets),20):
                block = np.stack([val[o:o+2049] for o in offsets[i:i+20]]).astype(np.int64)
                tokens = torch.as_tensor(block,device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    h = model._decoder(tokens[:,:-1].contiguous()).flatten(0,1)
                w=model.token_embedding.weight.bfloat16()
                labels=tokens[:,1:].flatten()
                ce = torch.cat([F.cross_entropy(F.linear(x.bfloat16(),w).float(), y, reduction="none")
                                for x,y in zip(h.split(1024),labels.split(1024))])
                losses.extend(ce.double().reshape(-1,2048).mean(1).cpu().tolist())
            del model
            scores[arm]=np.asarray(losses)
            tc.write_json(out/"passages.json",dict(panel_sha256=PANEL_SHA,offsets=offsets,losses=losses,
                          loss=float(scores[arm].mean()),sha256=endpoints[arm]["sha256"]))
    delta=scores["control"]-scores["double"]
    gain=endpoints["control"]["ce"]-endpoints["double"]["ce"]
    boot=np.random.default_rng(1337).multinomial(256,np.full(256,1/256),size=8192)@delta/256
    lo,hi=np.quantile(boot,[.025,.975]).tolist()
    report=dict(endpoints=endpoints, frozen_ce_gain=gain, passage_ce_gain=float(delta.mean()),
                passage_interval=[lo,hi], wins=int((delta>0).sum()), passage_count=len(delta),
                decision=js.decision(gain,float(delta.mean()),lo),score_seconds=time.monotonic()-start,
                comparison="Positive gains favor doubled peaks. Interval resamples rows, one seed only.")
    tc.write_json(suite/"result.json",report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","recover","score"))
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--suite",type=Path,required=True)
    args=parser.parse_args()
    project,prior,suite=map(Path.resolve,(args.project,args.prior,args.suite))
    require(not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT),"Clean checkout required")
    if args.action=="prepare":
        prepare(project,prior,suite)
        return
    require(read(suite/"ready.json")["revision"]==commit(),"Changed release")
    with (suite/"study.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action in ("run","recover"):
            for arm in js.ARMS:
                execute(arm,project,prior,suite,args.action=="recover")
        for arm in js.ARMS:
            verify_arm(arm,project,prior,suite)
        score(project,suite)


if __name__=="__main__":
    main()
