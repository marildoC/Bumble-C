"""Endpoint CE and posterior responsibilities from the same trained weights."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_models import build_model, checkpoint_config
from train import MemmapTokenLoader
from validation_reference import sha256_file, verify_validation_reference
from track_c import write_json


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","data","out"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    val = a.data/"val_l2.bin"
    verify_validation_reference(val)
    state = torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    m = build_model(checkpoint_config(state["model_config"]),a.data/"tokenizer.json")
    m.load_state_dict(state["model"],strict=True)
    del state
    m.cuda().eval()
    loader = MemmapTokenLoader(val,8,2048,torch.device("cuda"),1387)
    sums = torch.zeros(8,4,device="cuda",dtype=torch.float64)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(16):
            x,y = loader.next_batch()
            f = m.features(x)
            gen = m.generator_target(f[0],y,m.pack_targets(y.cpu().numpy(),y.device))
            for s in range(0,2048,128):
                h = s+128
                pos = torch.arange(s,h,device="cuda")
                with torch.autocast("cuda",enabled=False):
                    u = f[1][:,s:h].float() @ f[2].float().transpose(1,2)/m.cfg.copy_dim**.5
                u += f[3][:,s:h,None]
                visible = torch.arange(2048,device="cuda") <= pos[:,None]
                u.masked_fill_(~visible,-torch.inf)
                match = (x[:,None,:]==y[:,s:h,None]) & visible
                hit = u.masked_fill(~match,-torch.inf).logsumexp(-1)
                logn = torch.logaddexp(gen[:,s:h],hit)
                ce = torch.nn.functional.softplus(u.logsumexp(-1))-logn
                posterior = (hit-logn).exp()
                groups = 4*match.any(-1).long()+pos%4
                vals = torch.stack((torch.ones_like(ce),ce,-gen[:,s:h],posterior),dim=-1)
                sums.index_add_(0,groups.flatten(),vals.reshape(-1,4).double())
    rows = []
    for i,(n,ce,gen,r) in enumerate(sums.cpu().tolist()):
        rows.append(dict(present=bool(i//4),phase=i%4,targets=int(n),mixture_ce=ce/n,
                         generator_only_ce=gen/n,posterior_copy=r/n))
    write_json(a.out,dict(checkpoint_sha256=sha256_file(a.checkpoint),bins=rows))


if __name__=="__main__":
    main()
