"""Reproduce the native frozen score and pair document-disjoint rows after the endpoint save."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import future_supervision as fs
import track_c as tc
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, autocast_context, evaluate
from validation_reference import sha256_file, verify_validation_reference


@torch.no_grad()
def main(project,out):
    result = json.loads((out/"outcome.json").read_text())
    checkpoint = out/result["checkpoint"]
    if sha256_file(checkpoint) != result["sha256"]:
        raise ValueError("Published endpoint hash changed")
    archive_path = project/"runs/track_c_temporary_multitoken/report/passage-scores.json"
    if sha256_file(archive_path) != "cbcf1d0c82c211d9f6a10330fc243ac71eb2fb427c1998acdeb14cf2729e6aca":
        raise ValueError("Incumbent passage scores changed")
    archive = json.loads(archive_path.read_text())
    panel_path = project/"runs/track_c_passage_readout/geometry-panels.json"
    if sha256_file(panel_path) != fs.PANEL_SHA:
        raise ValueError("Passage selection differs")
    offsets = json.loads(panel_path.read_text())["splits"]["confirm"]["offsets"]
    if offsets != archive["offsets"] or archive["columns"][0] != "next_sum":
        raise ValueError("Incompatible paired row scores")
    val = project/"data/ultrafineweb_3b/val_l2.bin"
    verify_validation_reference(val,5000001)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    state = torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend, cfg.loss_backend = "flash","liger"
    native = MiniPLE(cfg).eval()
    native.load_state_dict(state["model"], strict=True)
    native.to(device)
    if (state["track_c"]["run_id"] != (out/"run_id").read_text().strip()
            or state["step"]+1 != result["step"] or native.num_parameters() != 146496016):
        raise ValueError("Endpoint lineage mismatch")
    del state
    frozen = evaluate(native,MemmapTokenLoader(val,20,2048,device,1387),128,device,dtype)
    if abs(frozen-result["ce"]) > 2e-5:
        raise ValueError(f"Native endpoint reload differs: {frozen} versus {result['ce']}")
    stream = np.memmap(val,mode="r",dtype="<u2")
    rows = []
    weight = native.token_embedding.weight.to(dtype)
    for i in range(0,len(offsets),20):
        tokens = np.stack([stream[o:o+2049] for o in offsets[i:i+20]]).astype(np.int64)
        ids = torch.from_numpy(tokens).to(device)
        with autocast_context(device,dtype):
            h = native._decoder(ids[:,:-1].contiguous()).reshape(-1,cfg.d_model)
        # Match the archived word projection, geometry and reduction exactly.
        targets = ids[:,1:].reshape(-1,1)
        nll = []
        for j in range(0,len(h),1024):
            part = slice(j,j+1024)
            z = torch.nn.functional.linear(h[part].to(dtype),weight).float()
            nll.append(z.logsumexp(1) - z.gather(1,targets[part]).flatten())
        rows.extend(torch.cat(nll).view(len(ids),2048).double().mean(1).tolist())
    incumbent = np.array(archive["states"]["multi_9250"]["sums"])[:,0]/2048
    gain = incumbent - np.asarray(rows)
    rng = np.random.default_rng(1337)
    interval = np.quantile(gain[rng.integers(0,len(gain),(10000,len(gain)))].mean(1),[.025,.975])
    tc.write_json(out/"endpoint-confirmation.json",dict(sha256=result["sha256"],step=result["step"],
                  frozen_ce=frozen,panel_sha256=fs.PANEL_SHA,split="confirm",offsets=offsets,row_ce=rows,
                  incumbent_mean_ce=float(incumbent.mean()),candidate_mean_ce=float(np.mean(rows)),
                  paired_gain=float(gain.mean()),paired_row_interval=interval.tolist(),
                  comparison="archived 9250 incumbent",study_targets=128*2048+len(rows)*2048))


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
