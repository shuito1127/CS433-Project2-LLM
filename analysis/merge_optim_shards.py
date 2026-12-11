"""
Merge the per-rank optimizer shards of a multi-GPU checkpoint into one world_size=1 shard, so that SFT can warm-start
the optimizer on a single GPU (MuonAdamW shards its state: AdamW large params by rows, Muon groups by chunks of params).

    python -m analysis.merge_optim_shards --model-tag safety_mix106030_d14 --step 4821 --world-size 4 \
        --out-tag safety_mix106030_d14_1gpu

Writes base_checkpoints/<out-tag>/ with symlinks to the model and meta files and a merged optim_<step>_rank0.pt.
The merged state is loaded into a freshly built single-rank optimizer and every tensor shape is checked.
"""
import argparse
import os

import torch

from nanochat.common import get_base_dir
from nanochat.checkpoint_manager import build_model

parser = argparse.ArgumentParser()
parser.add_argument("--model-tag", required=True)
parser.add_argument("--step", type=int, required=True)
parser.add_argument("--world-size", type=int, required=True)
parser.add_argument("--out-tag", required=True)
args = parser.parse_args()

src = os.path.join(get_base_dir(), "base_checkpoints", args.model_tag)
dst = os.path.join(get_base_dir(), "base_checkpoints", args.out_tag)
shards = [torch.load(os.path.join(src, f"optim_{args.step:06d}_rank{r}.pt"), map_location="cpu")
          for r in range(args.world_size)]

# Fresh single-rank optimizer with the same parameter groups (LRs do not matter: chat_sft resets them)
model, _, _ = build_model(src, args.step, torch.device("cpu"), phase="train")
optimizer = model.setup_optimizer(unembedding_lr=0.004, embedding_lr=0.3, matrix_lr=0.02, weight_decay=0.0)
live_params = [p for g in optimizer.param_groups for p in g["params"]]

merged_state = {}
for gi, group in enumerate(shards[0]["param_groups"]):
    kind = optimizer.param_groups[gi]["kind"]
    idxs = group["params"]
    for i in idxs:
        if i not in shards[0]["state"]:
            continue
        p = live_params[i]
        out = {}
        for key, t0 in shards[0]["state"][i].items():
            ts = [s["state"][i][key] for s in shards]
            if not torch.is_tensor(t0) or t0.dim() == 0:
                out[key] = t0                                    # step counter: identical on every rank
            elif kind == "muon":
                out[key] = torch.cat(ts, 0)[:len(idxs)].clone()  # rank r owns params [r*chunk, (r+1)*chunk), padded
            elif t0.shape == p.shape:
                assert all(torch.equal(t0, t) for t in ts[1:]), f"small AdamW param {i} {key}: ranks differ"
                out[key] = t0                                    # small params: all_reduce, full state on every rank
            else:
                assert t0.shape[0] * args.world_size == p.shape[0], f"param {i} {key}: {t0.shape} vs {p.shape}"
                out[key] = torch.cat(ts, 0)                      # large params: rank r owns rows r*n/W..(r+1)*n/W
        merged_state[i] = out

merged = {"state": merged_state, "param_groups": shards[0]["param_groups"]}
optimizer.load_state_dict(merged)

# Check the shapes the world_size=1 code paths expect
n_checked = 0
for group in optimizer.param_groups:
    params = group["params"]
    if group["kind"] == "muon":
        st = optimizer.state[params[0]]
        for key in ("momentum_buffer", "second_momentum_buffer"):
            if key in st:
                assert st[key].shape[0] == len(params), (key, st[key].shape, len(params))
                n_checked += 1
    else:
        for p in params:
            st = optimizer.state[p]
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st:
                    assert st[key].shape == p.shape, (key, st[key].shape, p.shape)
                    n_checked += 1
print(f"merged {args.world_size} shards: {len(merged_state)} param states, {n_checked} tensors shape-checked OK")

os.makedirs(dst, exist_ok=True)
for name in (f"model_{args.step:06d}.pt", f"meta_{args.step:06d}.json"):
    link = os.path.join(dst, name)
    if not os.path.lexists(link):
        os.symlink(os.path.join(src, name), link)
torch.save(merged, os.path.join(dst, f"optim_{args.step:06d}_rank0.pt"))
print(f"wrote {dst}")
