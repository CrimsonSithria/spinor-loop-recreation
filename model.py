"""Small looped byte-level model for the "Spinor Loop Transformer" replication (paper Sec. 10.2).

Shared by every arm (as specified in the paper):
  bytes -> 128-d embedding -> depthwise causal conv (k=5) -> 4-byte patches -> W_in (512->384)
  -> 1 untied prelude block -> 3-block weight-tied core looped R times -> 1 untied coda block
  -> shift right one patch (learned start state) -> W_unpatch (384->4x128)
  -> causal intra-patch byte feedback -> 256-way byte head.
  D=384, 6 heads x 64, ~9.8M parameters.

Switches (one factor each, so effects can be separated):
  pos    = "rope"   : E0 control attention (QK-RMSNorm, RoPE theta=10k on all heads, flash SDPA)
           "damped" : paper's Abelian damped-rotary attention (E4 eta=0): unit-sphere q/k (Eq. 5.7),
                      learnable inverse temperature beta_h = sqrt(dh)*softplus, octave rotary ladders,
                      last two heads NoPE, ALiBi-style learned decay -Gamma_h*(i-j) (Eq. 5.8 first term)
  ffn    = "swiglu" (d_ff 1088) | "bilinear" (paper Eq. 6.6: W_lin x + W2((Wg x)*(W1 x))/2, d_ff 960)
  sphere = False : E0 pre/post "sandwich" RMSNorm residual stream
           True  : norm-free residual on the sphere: x <- sqrt(D)*unit(x + alpha*update). This is the
                   small-step limit the paper itself reduces its Mobius integrator to (Theorem 1);
                   the full Spin+(D,1) Mobius boost is NOT implemented (see README).
  huginn : paper Sec. 7.3 rule (iv): r_pre ~ U{0..5} detached core loops, then 2 BPTT loops.
  anchor : add lambda*anchor at each core-cycle entry (paper's Zeeman anchoring; post-prelude state).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 256
    _flex = torch.compile(flex_attention, dynamic=False)
except Exception:  # pragma: no cover
    flex_attention = None

STATS = {"on": False}  # MP-2S second-moment collection switch


class SLinear(nn.Linear):
    """nn.Linear that can accumulate X^T X (inputs) and G^T G (output grads) for MP-2S (paper Eq. 8.1)."""

    def __init__(self, i, o):
        super().__init__(i, o, bias=False)
        self.reset_stats()

    def reset_stats(self):
        self.cin = None
        self.lout = None
        self.vis = 0

    def forward(self, x):
        y = F.linear(x, self.weight)
        if STATS["on"] and torch.is_grad_enabled() and y.requires_grad:
            xf = x.detach().reshape(-1, x.shape[-1]).float()
            c = xf.T @ xf / xf.shape[0]
            self.cin = c if self.cin is None else self.cin + c
            self.vis += 1

            def hook(g, self=self):
                gf = g.reshape(-1, g.shape[-1]).float()
                l = gf.T @ gf * gf.shape[0]  # (N_tok^2/N_site) scaling up to a constant; trace-normalised later
                self.lout = l if self.lout is None else self.lout + l

            y.register_hook(hook)
        return y


def rmsnorm(x, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return rmsnorm(x) * self.w


def unit(x, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).sum(-1, keepdim=True) + eps).to(x.dtype)


def rope_tables(L, freqs, device):
    """freqs: (H, dh/2) angular frequencies. Returns cos, sin of shape (1, H, L, dh/2)."""
    t = torch.arange(L, device=device, dtype=torch.float32)
    ang = t[None, :, None] * freqs[:, None, :].to(device)
    return ang.cos()[None], ang.sin()[None]


def apply_rope(x, cos, sin):
    # interleaved planes (2r, 2r+1), as in the paper's code note
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), -1).flatten(-2).to(x.dtype)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, H = c["D"], c["H"]
        self.H, self.dh, self.pos = H, D // H, c["pos"]
        self.wq, self.wk, self.wv, self.wo = (SLinear(D, D) for _ in range(4))
        if self.pos == "rope":
            self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        else:
            # beta_h = sqrt(dh)*softplus(raw); raw=0.5413 -> softplus=1 (UNSTATED init)
            self.beta_raw = nn.Parameter(torch.full((H,), 0.5413))
            # Gamma_h = softplus(raw); init log-spaced ALiBi-like slopes 2^-1..2^-9 per patch (UNSTATED init)
            g = torch.tensor([2.0 ** (-1 - 8 * h / (H - 1)) for h in range(H)])
            self.gamma_raw = nn.Parameter(torch.log(torch.expm1(g)))
            self.register_buffer("gd", torch.zeros(H), persistent=False)  # detached Gamma for flex path
            mod = self  # look the buffer up at call time (it is replaced by .to(device))

            def decay(score, b, h, qi, ki):  # -Gamma_h * lag (Abelian eta=0 decay, Eq. 5.8 first term)
                return score - mod.gd[h] * (qi - ki).to(torch.float32)

            self._decay = decay

    def freqs(self):
        r = torch.arange(self.dh // 2, dtype=torch.float32)
        base = 10000.0 ** (-2 * r / self.dh)
        if self.pos == "rope":
            return base[None].repeat(self.H, 1)
        # doublets share ladders: heads (0,1) base, (2,3) base/4, (4,5) NoPE (Sec. 5.2)
        return torch.stack([base, base, base / 4, base / 4, base * 0, base * 0])

    def forward(self, x, rope, bmask):
        B, L, D = x.shape
        q = self.wq(x).view(B, L, self.H, self.dh).transpose(1, 2)
        k = self.wk(x).view(B, L, self.H, self.dh).transpose(1, 2)
        v = self.wv(x).view(B, L, self.H, self.dh).transpose(1, 2)
        cos, sin = rope
        if self.pos == "rope":
            q, k = apply_rope(self.qn(q), cos, sin), apply_rope(self.kn(k), cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            beta = math.sqrt(self.dh) * F.softplus(self.beta_raw)
            q = apply_rope(unit(q), cos, sin) * beta.view(1, -1, 1, 1).to(q.dtype)
            k = apply_rope(unit(k), cos, sin)
            gam = F.softplus(self.gamma_raw.float())
            if torch.is_grad_enabled():
                # training: dense bias -Gamma_h*(i-j) through SDPA (flex with a learnable captured
                # tensor is ~200x slower in torch 2.9); L=1024 patches so the bias is small
                i = torch.arange(L, device=x.device)
                lag = (i[:, None] - i[None, :]).float()
                bias = (-gam[:, None, None] * lag).masked_fill(lag < 0, float("-inf")).to(q.dtype)[None]
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
            else:
                # eval (any length): same maths in flex attention, fp32 scores, no L x L tensor
                self.gd.copy_(gam.detach())
                o = _flex(q, k, v, score_mod=self._decay, block_mask=bmask, scale=1.0)
        return self.wo(o.transpose(1, 2).reshape(B, L, D))


class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        D = c["D"]
        self.kind = c["ffn"]
        dff = 1088 if self.kind == "swiglu" else 960
        self.wg, self.w1, self.w2 = SLinear(D, dff), SLinear(D, dff), SLinear(dff, D)
        if self.kind == "bilinear":
            self.wlin = SLinear(D, D)

    def forward(self, x):
        if self.kind == "swiglu":
            return self.w2(F.silu(self.wg(x)) * self.w1(x))
        # x already has RMS 1 (= kappa*s with kappa=sqrt(D) in the paper's notation)
        return self.wlin(x) + 0.5 * self.w2(self.wg(x) * self.w1(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sphere = c["sphere"]
        self.attn, self.ffn = Attn(c), FFN(c)
        self.sqD = math.sqrt(c["D"])
        if self.sphere:
            # learnable step sizes (UNSTATED; stands in for the Mobius step / rapidity ceiling)
            self.a_attn = nn.Parameter(torch.tensor(0.3))
            self.a_ffn = nn.Parameter(torch.tensor(0.3))
        else:
            D = c["D"]
            self.n1, self.n2, self.n3, self.n4 = RMSNorm(D), RMSNorm(D), RMSNorm(D), RMSNorm(D)

    def forward(self, x, rope, bmask):
        if self.sphere:
            x = self.sqD * unit(x + self.a_attn * self.attn(x, rope, bmask))
            x = self.sqD * unit(x + self.a_ffn * self.ffn(x))
        else:  # pre/post sandwich RMSNorm
            x = x + self.n2(self.attn(self.n1(x), rope, bmask))
            x = x + self.n4(self.ffn(self.n3(x)))
        return x


ARMS = {
    # name: (pos, ffn, sphere, huginn, anchor, optimizer)
    "e0":          ("rope",   "swiglu",   False, False, False, "adamw"),
    "e0_mp2s":     ("rope",   "swiglu",   False, False, False, "mp2s"),
    "e0_damp":     ("damped", "swiglu",   False, False, False, "adamw"),
    "e0_huginn":   ("rope",   "swiglu",   False, True,  True,  "adamw"),
    "e0_all":      ("damped", "swiglu",   False, True,  True,  "mp2s"),
    "sph":         ("damped", "bilinear", True,  False, True,  "mp2s"),   # ~E2
    "sph_huginn":  ("damped", "bilinear", True,  True,  True,  "mp2s"),   # ~E2_huginn
}


def arm_cfg(name):
    pos, ffn, sphere, huginn, anchor, opt = ARMS[name]
    return dict(D=384, H=6, db=128, pos=pos, ffn=ffn, sphere=sphere, huginn=huginn, anchor=anchor, opt=opt, R=3)


class LoopLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        D, db = c["D"], c["db"]
        self.sqD = math.sqrt(D)
        self.emb = nn.Embedding(256, db)
        self.conv_w = nn.Parameter(torch.zeros(db, 5).normal_(0, 0.2).index_fill_(1, torch.tensor([4]), 1.0))
        self.conv_b = nn.Parameter(torch.zeros(db))
        self.w_in = SLinear(4 * db, D)
        self.pre = Block(c)
        self.core = nn.ModuleList(Block(c) for _ in range(3))
        self.coda = Block(c)
        self.lam = nn.Parameter(torch.tensor(0.1)) if c["anchor"] else None  # tied across cycles
        self.final = None if c["sphere"] else RMSNorm(D)
        self.bos = nn.Parameter(torch.randn(D) * 0.02)
        self.w_unpatch = SLinear(D, 4 * db)
        self.intra = nn.Parameter(torch.zeros(6, db, db))  # W_intra^(k,j), j<k
        self.head = nn.Linear(db, 256, bias=False)
        self.apply(self._init)
        self._rope_cache, self._mask_cache = {}, {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 1 / math.sqrt(m.in_features))
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 1.0)

    def aux(self, L, device):
        key = (L, str(device))
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_tables(L, self.pre.attn.freqs(), device)
            if self.c["pos"] == "damped":
                causal = lambda b, h, q, k: q >= k
                self._mask_cache[key] = create_block_mask(causal, None, None, L, L, device=device)
            else:
                self._mask_cache[key] = None
        return self._rope_cache[key], self._mask_cache[key]

    def blocks_core(self, x, rope, bm, anchor):
        if anchor is not None:
            x = x + self.lam * anchor
            if self.c["sphere"]:
                x = self.sqD * unit(x)
        for b in self.core:
            x = b(x, rope, bm)
        return x

    def forward(self, xb, R=None, train_depth=None, return_state=False):
        """xb: (B, T) uint8/long bytes. Returns per-byte logits (B, T, 256)."""
        B, T = xb.shape
        M = T // 4
        e = self.emb(xb.long())  # (B,T,db)
        ep = F.pad(e.transpose(1, 2), (4, 0))
        ec = F.conv1d(ep, self.conv_w.unsqueeze(1), self.conv_b, groups=e.shape[-1]).transpose(1, 2)
        u = ec.reshape(B, M, -1)
        x = self.w_in(u)
        x = self.sqD * unit(x) if self.c["sphere"] else x
        rope, bm = self.aux(M, x.device)
        stem = x
        x = self.pre(x, rope, bm)
        anchor = (x if self.c["huginn"] else stem) if self.c["anchor"] else None
        if train_depth is not None:  # Huginn: (r_pre detached, r_bptt with grad)
            r_pre, r_bptt = train_depth
            if r_pre:
                with torch.no_grad():
                    xd = x
                    for _ in range(r_pre):
                        xd = self.blocks_core(xd, rope, bm, anchor.detach() if anchor is not None else None)
                x = xd.detach()
            for _ in range(r_bptt):
                x = self.blocks_core(x, rope, bm, anchor)
        else:
            for _ in range(R or self.c["R"]):
                x = self.blocks_core(x, rope, bm, anchor)
        x = self.coda(x, rope, bm)
        top = x if self.final is None else self.final(x)
        if return_state:
            return top
        prev = torch.cat([self.bos.view(1, 1, -1).expand(B, 1, -1).to(top.dtype), top[:, :-1]], 1)
        h = self.w_unpatch(prev).view(B, M, 4, -1)
        ep4 = e.view(B, M, 4, -1)
        W = self.intra.to(h.dtype)
        idx = {(1, 0): 0, (2, 0): 1, (2, 1): 2, (3, 0): 3, (3, 1): 4, (3, 2): 5}
        slots = [h[:, :, 0]]
        for k in (1, 2, 3):
            s = h[:, :, k]
            for j in range(k):
                s = s + ep4[:, :, j] @ W[idx[(k, j)]]
            slots.append(s)
        h = torch.stack(slots, 2).reshape(B, T, -1)
        return self.head(h)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
