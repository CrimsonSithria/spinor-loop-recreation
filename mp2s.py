"""MP-2S(p=1/2) optimizer as written in paper Sec. 8 (Eqs. 8.1-8.4) plus the 8.3 guardrails we could pin down.

Paper layout: W in R^{d_in x d_out}, Y = X W.  PyTorch stores weight as (d_out, d_in) = W^T,
so we work on M = grad^T and transpose the update back.

Implemented: EMA two-sided covariances (beta_c=0.92, trace-normalised, damping lambda_c=0.10),
coupled Newton-Schulz inverse square roots refreshed on step 1 and every 4 steps (strict FP32),
Nesterov momentum 0.95, two-sided whitening, 5-step Muon quintic polar, pull-back, Frobenius graft,
Moonlight RMS scaling c_rms=0.45*sqrt(max(d_in,d_out)), decoupled weight decay 0.01,
Soft-Stiefel blend on W_Q only (rho0=0.002, no decay on W_Q), W2 column-norm floor 0.05.
Not implemented: the SO(64) cycle-bridge retraction (we have no cycle bridge).
"""
import math
import torch

A5, B5, C5 = 3.4445, -4.7750, 2.0315


def polar5(X, steps=5):
    X = X / (X.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = A5 * X + (B5 * A + C5 * A @ A) @ X
    return X.T if tr else X


def polar_exact(X):
    X = polar5(X, 6)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(4):
        A = X @ X.T
        X = 1.875 * X - 1.25 * A @ X + 0.375 * A @ A @ X
    return X.T if tr else X


def inv_sqrt_ns(A):
    """Higham coupled Newton-Schulz, Eq. (8.2). A SPD with eigenvalues >= 0.1, trace = d."""
    d = A.shape[0]
    K = 12 if d <= 512 else 13
    alpha = 0.5 * A.double().norm().item()
    Y = A / alpha
    Z = torch.eye(d, device=A.device, dtype=A.dtype)
    I3 = 3 * torch.eye(d, device=A.device, dtype=A.dtype)
    for _ in range(K):
        T = 0.5 * (I3 - Z @ Y)
        Y = Y @ T
        Z = T @ Z
    return (Z + Z.T) / (2 * math.sqrt(alpha))


class MP2S:
    def __init__(self, named_slinears, lr, wd=0.01, mu=0.95, beta_c=0.92, lam_c=0.10, c_rms=0.45, refresh=4):
        self.mods = named_slinears  # list of (name, SLinear)
        self.lr, self.wd, self.mu, self.bc, self.lc, self.crms, self.refresh = lr, wd, mu, beta_c, lam_c, c_rms, refresh
        self.t = 0
        self.state = {}
        for n, m in self.mods:
            dout, din = m.weight.shape
            dev = m.weight.device
            self.state[n] = dict(B=torch.zeros_like(m.weight, dtype=torch.float32),
                                 C=torch.zeros(din, din, device=dev), L=torch.zeros(dout, dout, device=dev),
                                 PL=torch.eye(din, device=dev), PR=torch.eye(dout, device=dev))

    def params(self):
        return [m.weight for _, m in self.mods]

    @torch.no_grad()
    def step(self, lr, sg):
        self.t += 1
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        for n, m in self.mods:
            st = self.state[n]
            W = m.weight
            if m.cin is not None:
                st["C"].mul_(self.bc).add_(m.cin / m.vis, alpha=1 - self.bc)
            if m.lout is not None:
                st["L"].mul_(self.bc).add_(m.lout / max(m.vis, 1), alpha=(1 - self.bc) * sg * sg)
            m.reset_stats()
            if (self.t - 1) % self.refresh == 0:
                torch.backends.cuda.matmul.allow_tf32 = False
                for key, P in (("C", "PL"), ("L", "PR")):
                    A = st[key]
                    d = A.shape[0]
                    tr = A.trace().clamp_min(1e-24)
                    Ah = (1 - self.lc) * d * A / tr + self.lc * torch.eye(d, device=A.device)
                    if A.abs().sum() == 0:
                        Ah = torch.eye(d, device=A.device)
                    st[P] = inv_sqrt_ns(Ah)
                torch.backends.cuda.matmul.allow_tf32 = old_tf32
            if W.grad is None:
                continue
            G = W.grad.float().T  # (d_in, d_out); already clipped (= s_g * G)
            st["B"].mul_(self.mu).add_(G.T)
            Mt = (self.mu * st["B"] + G.T).T  # Nesterov, paper layout
            PL, PR = st["PL"], st["PR"]
            X0 = PL @ Mt @ PR
            Q = polar5(X0)
            U = PL @ Q @ PR
            U = U * (Q.norm() / (U.norm() + 1e-7))
            dmax = max(W.shape)
            is_q = n.endswith("wq")
            if not is_q:
                W.mul_(1 - lr * self.wd)
            W.add_(U.T.to(W.dtype), alpha=-lr * self.crms * math.sqrt(dmax))
            if is_q:  # Soft-Stiefel on W_Q only (Sec. 8.3 (1)); paper layout polar on W^T, same thing
                rho = 0.002 * lr / self.lr
                W.mul_(1 - rho).add_(polar_exact(W.float()).to(W.dtype), alpha=rho)
            if n.endswith("w2"):  # Sec. 8.3 (2) channel-norm floor on FFN output columns
                cn = W.norm(dim=0, keepdim=True)
                W.mul_(torch.where(cn < 0.05, 0.05 / (cn + 1e-12), torch.ones_like(cn)))
