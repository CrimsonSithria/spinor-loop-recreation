"""Train + evaluate one arm. Recipe from paper Sec. 10.2: 16,384 steps x B=16 x T=4096 bytes = 1.0 GiB,
seed 42, WSD lr (5% warmup, 75% plateau at 1.5e-3, 20% (1-sqrt(q)) quench to 0.05x), wd 0.01, clip 1.0.

python train.py --arm e0 --data /vol/data --out /vol/runs/e0 [--steps 16384]
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

import model as Mdl
from mp2s import MP2S

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True)
p.add_argument("--data", default="/vol/data")
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=16384)
p.add_argument("--B", type=int, default=16)
p.add_argument("--T", type=int, default=4096)
p.add_argument("--lr", type=float, default=1.5e-3)
p.add_argument("--eval_only", action="store_true")
p.add_argument("--quick_eval", action="store_true", help="small eval for smoke tests")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(42); random.seed(42); np.random.seed(42)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

cfg = Mdl.arm_cfg(args.arm)
net = Mdl.LoopLM(cfg).to(dev)
nparam = Mdl.count_params(net)
print(f"arm {args.arm} cfg {cfg} params {nparam:,}", flush=True)

train = np.memmap(f"{args.data}/train.bin", dtype=np.uint8, mode="r")
nwin = len(train) // args.T
order = np.random.RandomState(42).permutation(nwin)

# ---- optimizer split
slin = [(n, m) for n, m in net.named_modules() if isinstance(m, Mdl.SLinear)]
slin_ids = {id(m.weight) for _, m in slin}
mp = None
if cfg["opt"] == "mp2s":
    mp = MP2S(slin, lr=args.lr)
    rest = [q for q in net.parameters() if id(q) not in slin_ids]
else:
    rest = list(net.parameters())
decay = [q for q in rest if q.dim() >= 2]
nodecay = [q for q in rest if q.dim() < 2]
adam = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}],
                         lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)


def lr_at(s, S):
    w, plateau_end = int(0.05 * S), int(0.80 * S)
    if s < w:
        return args.lr * (s + 1) / w
    if s < plateau_end:
        return args.lr
    q = (s - plateau_end) / max(1, S - plateau_end)
    return args.lr * (0.05 + 0.95 * (1 - math.sqrt(q)))


ck = f"{args.out}/ckpt.pt"
start = 0
log = []
if os.path.exists(ck):
    sd = torch.load(ck, map_location=dev, weights_only=False)
    net.load_state_dict(sd["model"]); adam.load_state_dict(sd["adam"])
    if mp is not None:
        mp.state, mp.t = sd["mp"], sd["mp_t"]
    start, log = sd["step"], sd["log"]
    random.setstate(sd["py_rng"])
    print("resumed at", start, flush=True)


def save(step):
    sd = dict(model=net.state_dict(), adam=adam.state_dict(), step=step, log=log, py_rng=random.getstate(),
              mp=mp.state if mp else None, mp_t=mp.t if mp else 0)
    torch.save(sd, ck + ".tmp"); os.replace(ck + ".tmp", ck)


@torch.no_grad()
def bpc(arr, T, R, nbytes=1 << 20, bsz_bytes=1 << 16):
    net.eval()
    n = max(1, nbytes // T)
    starts = np.linspace(0, len(arr) - T - 1, n).astype(np.int64)
    tot, cnt = 0.0, 0
    bs = max(1, bsz_bytes // T)
    for i in range(0, n, bs):
        x = torch.from_numpy(np.stack([arr[s:s + T] for s in starts[i:i + bs]]).astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = net(x, R=R)
        tot += F.cross_entropy(lo.float().reshape(-1, 256), x.reshape(-1), reduction="sum").item()
        cnt += x.numel()
    net.train()
    return tot / cnt / math.log(2)


@torch.no_grad()
def rank_health(arr, T=4096, R=3, n=8):
    net.eval()
    starts = np.linspace(0, len(arr) - T - 1, n).astype(np.int64)
    x = torch.from_numpy(np.stack([arr[s:s + T] for s in starts]).astype(np.int64)).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = net(x, R=R, return_state=True)
    X = h.reshape(-1, h.shape[-1]).double()
    C = X.T @ X / X.shape[0]
    ev = torch.linalg.eigvalsh(C).clamp_min(0)
    pr = ev / ev.sum()
    reff = math.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum().item())
    net.train()
    return dict(reff=reff, reff_over_D=reff / X.shape[1], E1_pct=100 * ev.max().item() / ev.sum().item())


val = np.memmap(f"{args.data}/val.bin", dtype=np.uint8, mode="r")
prim = np.memmap(f"{args.data}/primary.bin", dtype=np.uint8, mode="r")
longd = np.memmap(f"{args.data}/long.bin", dtype=np.uint8, mode="r")

S = args.steps
rng = random.Random(1234)
t0 = time.time(); bytes_seen = 0
if not args.eval_only:
    for step in range(start, S):
        idx = order[(step * args.B + np.arange(args.B)) % nwin]
        x = torch.from_numpy(np.stack([train[i * args.T:(i + 1) * args.T] for i in idx]).astype(np.int64)).to(dev, non_blocking=True)
        lr = lr_at(step, S)
        for g in adam.param_groups:
            g["lr"] = lr
        Mdl.STATS["on"] = mp is not None
        td = (random.randint(0, 5), 2) if cfg["huginn"] else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = net(x, train_depth=td)
            loss = F.cross_entropy(lo.float().reshape(-1, 256), x.reshape(-1))
        loss.backward()
        Mdl.STATS["on"] = False
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item()
        sg = min(1.0, 1.0 / (gn + 1e-12))
        if not math.isfinite(gn):
            print("non-finite grad at", step, flush=True)
            raise SystemExit(3)
        adam.step()
        if mp is not None:
            mp.step(lr, sg)
        adam.zero_grad(set_to_none=True)
        if mp is not None:
            for w in mp.params():
                w.grad = None
        bytes_seen += x.numel()
        if (step + 1) % 128 == 0 or step == start:
            el = time.time() - t0
            rec = dict(step=step + 1, loss_bpc=loss.item() / math.log(2), gnorm=gn, lr=lr, kBps=bytes_seen / el / 1e3)
            log.append(rec)
            print(json.dumps(rec), flush=True)
        if (step + 1) % 4096 == 0 and step + 1 < S:
            v = bpc(val, 4096, 3, nbytes=1 << 19)
            log.append(dict(step=step + 1, val_bpc=v)); print("VAL", step + 1, v, flush=True)
            save(step + 1)
    save(S)
    train_secs = time.time() - t0
else:
    train_secs = None

# ---- final evaluation (paper's protocol: 1 MiB strided non-overlapping windows at every length)
qe = args.quick_eval
nb = (1 << 17) if qe else (1 << 20)
res = dict(arm=args.arm, params=nparam, cfg=cfg, steps=S, train_secs=train_secs)
res["val_4k"] = bpc(val, 4096, 3, nbytes=nb)
lens = [4096, 16384, 65536] if qe else [4096, 8192, 16384, 32768, 65536]
for name, arr in (("primary", prim), ("long", longd)):
    res[name] = {str(L): bpc(arr, L, 3, nbytes=max(nb, L)) for L in lens}
    print(name, res[name], flush=True)
Rs = [1, 2, 3, 4, 6] if qe else [1, 2, 3, 4, 5, 6, 8, 12]
res["primary_4k_by_R"] = {str(R): bpc(prim, 4096, R, nbytes=nb) for R in Rs}
print("by R", res["primary_4k_by_R"], flush=True)
if cfg["huginn"]:
    res["primary_R6"] = {str(L): bpc(prim, L, 6, nbytes=max(nb, L)) for L in lens}
    res["long_R6"] = {str(L): bpc(longd, L, 6, nbytes=max(nb, L)) for L in lens}
res["rank"] = rank_health(prim)
res["log"] = log
json.dump(res, open(f"{args.out}/result.json", "w"), indent=1)
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
