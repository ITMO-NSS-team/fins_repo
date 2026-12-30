"""Neural baselines for conserved functionals of periodic 1D fields (exp86), ported to PyTorch from the authors' code.

All take standardised fields x [B, N] and return learned quantities q(x) [B, K].
  ConservNet  Ha, Jeong, Phys. Rev. Research 3, L042035 (2021); github.com/nokpil/ConservNet, ConservNet.py: noise-
              variance loss Var q(x_g) + beta |Q - Var q(x_g + xi)| over one group (trajectory) per step, L2 spreader
              (uniform radius up to sqrt(R), R = 1 as published), MLP 4 x 320 Mish with Xavier init and the last bias
              frozen, Adam 5e-5; one quantity. The state with the best validation loss is kept, as their code intends
              (its best_model aliases the live module and so keeps the last state: the port favours ConservNet).
  ConCerNet   Zhang, Weng, Das, Megretski, Daniel, Nguyen, ICML 2023; github.com/wz16/concernet,
              train_contrastive_conservation.py: square_ratio loss (within-trajectory squared distances over all
              distances) on batches of 10 trajectories, MLP 2 x 100 tanh (models/MLP.py, three of the four published
              scripts), Adam 1e-3, 1000 epochs, last state kept; their PDE route (an autoencoder before the MLP, heat
              equation) is replaced by DensityNet.
  COMET       Kasim, Lim, NeurIPS 2022; github.com/machine-discovery/comet, methods.py COMET_Continuous: circular
              Conv1d 4 layers x 250 channels, kernel 5, LogSigmoid; channel 0 is u_t, channels 1..ncom are densities
              whose spatial means are the constants; u_t orthogonalised against their gradients by QR; loss
              MSE(orthogonalised) + MSE(raw) + mean((grad c . f)^2) at states + N(0, 0.1^2); Adam 3e-4, batch 32.
              Targets are standardised (theirs divided by 10). Their count by the loss over ncom is published for
              ODEs; COMET_Continuous was published with ncom 0-2.
  FINDE       Matsubara, Yaguchi, ICLR 2023; github.com/tksmatsubara/FINDE, phys/pde.py get_CNN and phys/finde.py
              ContinuousFINDEPDE1d: CNN 3 layers x 200, kernel 3, periodic padding, tanh, orthogonal init; quantities
              = global sums of a second CNN (last bias off); f - M^T (M M^T)^{-1} M f with M the quantities'
              gradients, computed as f - Q Q^T f with Q from a QR factorisation of M^T (the same projection; in
              float32 the normal equations fail at K >= 3, cond(M M^T) ~ 3e10, and the authors run float64). With QR
              the float32 field is within 3e-4 of float64 up to K = 4 at initialisation; at K = 8 the gradients M are
              themselves ill-conditioned there (field 8%, parameter gradients 45% off float64) -- only the KdV and BO
              sweeps pass K = 4. Adam 1e-3, cosine annealing, batch 200; trained on u_t (their --train_deriv).
  Deflation   Zhu, Zhang, Kevrekidis, Phys. Rev. E 108, L022301 (2023); github.com/mrzw731/symmetry_deflation,
              fput/fput.py: H_K learned after H_1..H_{K-1} are frozen, loss (f^ . g^_K)^2 / |P_perp g^_K|^(2 alpha),
              g^ the normalised gradient, alpha 1 (their scripts run 0.5 and 1 for every system; with 0.5 the loss of a
              near-copy of an earlier quantity vanishes with its independent part), MLP 3 x 400 SiLU, Adam 1e-3
              halved at half the steps, batch 500;
              f is the data's u_t (differences) at the data's states. The trajectory form (Chen, Kevrekidis, Zhang,
              Zhu, arXiv:2410.05445) instead fits a Hamiltonian network to eighth-order differences and samples its
              field over phase space; KS and Burgers are not Hamiltonian, so the differences are used directly.
DensityNet (FINDE's quantity network, a sum over x of a learned local density with a 7-point receptive field) is the
common PDE encoder offered to ConservNet, ConCerNet and deflation; their published MLPs are the alternative.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev, vmap

CURVE_N = 512                   # validation states in the learning curves (the full set for the final loss)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class PeriodicPad(nn.Module):
    def __init__(self, p=1):
        super().__init__()
        self.p = p

    def forward(self, x):
        return torch.cat([x[..., -self.p:], x, x[..., :self.p]], -1)


def finde_cnn(out, hidden, bias):
    """FINDE's get_CNN (cnn model): three periodic kernel-3 convolutions with tanh, orthogonal init."""
    net = nn.Sequential(PeriodicPad(1), nn.Conv1d(1, hidden, 3), nn.Tanh(), PeriodicPad(1),
                        nn.Conv1d(hidden, hidden, 3), nn.Tanh(), PeriodicPad(1), nn.Conv1d(hidden, out, 3, bias=bias))
    for m in net.modules():
        if isinstance(m, nn.Conv1d):
            nn.init.orthogonal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net


class DensityNet(nn.Module):
    """q_i(x) = sum over grid points of c_i(local values of x): FINDE's quantities network (global summation)."""

    def __init__(self, k, hidden=200):
        super().__init__()
        self.net = finde_cnn(k, hidden, False)

    def forward(self, x):
        return self.net(x[:, None]).sum(-1)


def conservnet_mlp(n):
    dims = [n, 320, 320, 320, 320, 1]
    layers = []
    for i in range(len(dims) - 1):
        lin = nn.Linear(dims[i], dims[i + 1])
        nn.init.xavier_normal_(lin.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(dims) - 2:
            layers.append(Mish())
    layers[-1].bias.requires_grad_(False)
    return nn.Sequential(*layers)


def concernet_mlp(n, k):
    return nn.Sequential(nn.Linear(n, 100), nn.Tanh(), nn.Linear(100, 100), nn.Tanh(), nn.Linear(100, k))


def deflation_mlp(n, width=400):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, 1))


def encoder(kind, n, k, method):
    if kind == "density":
        return DensityNet(k)
    if method == "conservnet":
        return conservnet_mlp(n)
    if method == "concernet":
        return concernet_mlp(n, k)
    return deflation_mlp(n)


def batched(fn, x, chunk=1024):
    return torch.cat([fn(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def state_of(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


# ---------------------------------------------------------------------------------------------------------------------
# ConservNet

def spreader_l2(shape, R, gen, dev):
    """ConservNet's plugin_L2: direction from U(-1, 1)^d, radius U(0, 1) sqrt(R)."""
    v = torch.rand(shape, generator=gen, device=dev) * 2 - 1
    r = torch.rand(shape[:-1] + (1,), generator=gen, device=dev)
    return v / v.norm(dim=-1, keepdim=True) * r * np.sqrt(R)


def conservnet_loss(net, x, gen, beta, Q, R):
    d1 = net(x)
    d2 = net(x + spreader_l2(x.shape, R, gen, x.device))
    return torch.var(d1) + beta * torch.abs(Q - torch.var(d2, dim=0)).sum()


def train_conservnet(net, Xtr, Xva, steps, seed, lr=5e-5, beta=1.0, Q=1.0, R=1.0, every=1000, log=print):
    """Xtr [G, m, N]: one group per step in a fixed order (their loader, shuffle off); best validation state kept."""
    dev = Xtr.device
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)
    best, best_state, curve = np.inf, state_of(net), []
    for step in range(steps):
        loss = conservnet_loss(net, Xtr[step % len(Xtr)], gen, beta, Q, R)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % every == 0 or step + 1 == steps:
            gv = torch.Generator(device=dev).manual_seed(seed + 1)
            with torch.no_grad():
                val = float(np.mean([conservnet_loss(net, g, gv, beta, Q, R).item() for g in Xva]))
            curve.append((step + 1, float(loss.item()), val))
            if val < best:
                best, best_state = val, state_of(net)
            if (step + 1) % (every * 10) == 0:
                log(f"    conservnet step {step + 1}: train {loss.item():.3e}, validation {val:.3e}")
    net.load_state_dict(best_state)
    return dict(best_validation=best, curve=curve)


# ---------------------------------------------------------------------------------------------------------------------
# ConCerNet

def square_ratio(feat):
    """ConCerNet's square_ratio_loss: feat [n_traj, T, K]."""
    n, T, K = feat.shape
    f = feat.reshape(n * T, K)
    sim = -(f[:, None, :] - f[None, :, :]).pow(2).sum(-1)
    lab = torch.arange(n, device=f.device).repeat_interleave(T)
    same = lab[:, None] == lab[None, :]
    off = ~torch.eye(n * T, dtype=torch.bool, device=f.device)
    pos = sim[same & off].view(n * T, T - 1)
    tot = sim[off].view(n * T, n * T - 1).sum(-1, keepdim=True)
    return (pos / tot).mean()


def train_concernet(net, Xtr, Xva, epochs, seed, batch=10, lr=1e-3, log=print):
    """Xtr [G, T, N]: shuffled batches of `batch` trajectories, every snapshot of each; the last state is kept."""
    dev = Xtr.device
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    G, T, N = Xtr.shape
    curve = []
    for ep in range(epochs):
        perm = torch.randperm(G, generator=gen)
        for i in range(0, G, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            feat = net(Xtr[idx].reshape(-1, N)).reshape(len(idx), T, -1)
            loss = square_ratio(feat)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % 100 == 0 or ep + 1 == epochs:
            with torch.no_grad():
                val = square_ratio(net(Xva.reshape(-1, N)).reshape(len(Xva), T, -1)).item()
            curve.append((ep + 1, float(loss.item()), val))
            log(f"    concernet epoch {ep + 1}: train {loss.item():.3e}, validation {val:.3e}")
    return dict(final_validation=curve[-1][2], curve=curve)


# ---------------------------------------------------------------------------------------------------------------------
# COMET (continuous)

class CometNet(nn.Module):
    def __init__(self, ncom, hidden=250):
        super().__init__()
        c = dict(kernel_size=5, padding=2, padding_mode="circular")
        self.net = nn.Sequential(nn.Conv1d(1, hidden, **c), nn.LogSigmoid(), nn.Conv1d(hidden, hidden, **c),
                                 nn.LogSigmoid(), nn.Conv1d(hidden, hidden, **c), nn.LogSigmoid(),
                                 nn.Conv1d(hidden, 1 + ncom, **c))
        self.ncom = ncom

    def quantities(self, x):
        return self.net(x[:, None])[:, 1:].mean(-1)

    def forward(self, x):
        """-> (u_t orthogonalised, raw u_t, constants, their Jacobian [B, ncom, N])."""
        if self.ncom == 0:
            f = self.net(x[:, None])[:, 0]
            return f, f, None, None

        def one(xs):
            out = self.net(xs[None, None])[0]
            com = out[1:].mean(-1)
            return com, (out[0], com)

        jac, (f, com) = vmap(jacrev(one, has_aux=True))(x)
        A = torch.cat([jac.transpose(-2, -1), f[..., None]], -1)
        q, r = torch.linalg.qr(A)
        return q[..., -1] * r[..., -1, -1:], f, com, jac


def comet_losses(net, x, y, eps):
    f_o, f_r, _, _ = net(x)
    l0 = F.mse_loss(f_o, y)
    l1 = F.mse_loss(f_r, y)
    if net.ncom == 0:
        return l0, l1, torch.zeros((), device=x.device)
    _, f2, _, jac2 = net(x + eps)
    return l0, l1, torch.einsum("bcn,bn->bc", jac2, f2).pow(2).mean()


def comet_validation(net, X, Y, chunk=256):
    tot = 0.0
    for i in range(0, len(X), chunk):
        f_o = net(X[i:i + chunk])[0].detach()
        tot += F.mse_loss(f_o, Y[i:i + chunk], reduction="sum").item()
    return tot / Y.numel()


def train_comet(ncom, Xtr, Ytr, Xva, Yva, steps, seed, batch=32, lr=3e-4, hidden=250, log=print):
    torch.manual_seed(seed)
    dev = Xtr.device
    net = CometNet(ncom, hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)
    curve = []
    for step in range(steps):
        idx = torch.randint(0, len(Xtr), (batch,), generator=gen, device=dev)
        x = Xtr[idx]
        l0, l1, reg = comet_losses(net, x, Ytr[idx], torch.randn(x.shape, generator=gen, device=dev) * 0.1)
        loss = l0 + l1 + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 5) == 0:
            curve.append((step + 1, float(l0.item()), comet_validation(net, Xva[:CURVE_N], Yva[:CURVE_N])))
            log(f"    comet ncom {ncom} step {step + 1}: loss {l0.item():.3e} + {l1.item():.3e} + {reg.item():.3e}, "
                f"validation {curve[-1][2]:.3e}")
    return net, comet_validation(net, Xva, Yva), curve


# ---------------------------------------------------------------------------------------------------------------------
# FINDE (continuous, PDE, trained on u_t)

class FindeNet(nn.Module):
    def __init__(self, k, hidden=200):
        super().__init__()
        self.f = finde_cnn(1, hidden, True)
        self.v = DensityNet(k, hidden) if k else None
        self.k = k

    def quantities(self, x):
        return self.v(x)

    def forward(self, x, create_graph=True):
        fh = self.f(x[:, None])[:, 0]
        if not self.k:
            return fh
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            V = self.v(x)
            M = torch.stack([torch.autograd.grad(V[:, i].sum(), x, create_graph=create_graph, retain_graph=True)[0]
                             for i in range(self.k)], 1)
        Q = torch.linalg.qr(M.transpose(1, 2))[0]
        return fh - (Q @ (Q.transpose(1, 2) @ fh[..., None]))[..., 0]


def train_finde(k, Xtr, Ytr, Xva, Yva, steps, seed, batch=200, lr=1e-3, hidden=200, log=print):
    torch.manual_seed(seed)
    dev = Xtr.device
    net = FindeNet(k, hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator(device=dev).manual_seed(seed)
    curve = []
    for step in range(steps):
        idx = torch.randint(0, len(Xtr), (batch,), generator=gen, device=dev)
        loss = (Ytr[idx] - net(Xtr[idx])).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 5) == 0:
            curve.append((step + 1, float(loss.item()), finde_validation(net, Xva[:CURVE_N], Yva[:CURVE_N])))
            log(f"    finde K {k} step {step + 1}: loss {loss.item():.3e}, validation {curve[-1][2]:.3e}")
    return net, finde_validation(net, Xva, Yva), curve


def finde_validation(net, X, Y, chunk=512):
    tot = 0.0
    for i in range(0, len(X), chunk):
        tot += (Y[i:i + chunk] - net(X[i:i + chunk], create_graph=False).detach()).pow(2).sum().item()
    return tot / Y.numel()


# ---------------------------------------------------------------------------------------------------------------------
# neural deflation

def input_grad(net, x, create_graph):
    x = x.detach().requires_grad_(True)
    h = net(x)
    return torch.autograd.grad(h.sum(), x, create_graph=create_graph)[0]


def fixed_basis(nets, X, chunk=1024):
    """Orthonormal bases [S, N, k] of the frozen H's gradients at the states (None when there are none)."""
    if not nets:
        return None
    out = []
    for i in range(0, len(X), chunk):
        G = torch.stack([input_grad(h, X[i:i + chunk], False) for h in nets], 2)
        out.append(torch.linalg.qr(G)[0].detach())
    return torch.cat(out)


def deflation_loss(net, x, fhat, Qb, alpha, create_graph):
    gn = F.normalize(input_grad(net, x, create_graph), dim=1)
    num = (fhat * gn).sum(1).pow(2)
    if Qb is None:
        return num.mean()
    proj = gn - (Qb @ (Qb.transpose(1, 2) @ gn[..., None]))[..., 0]
    return (num / proj.pow(2).sum(1).pow(alpha)).mean()


def train_deflation_one(make, fixed, Xtr, Ftr, Xva, Fva, steps, seed, batch=500, lr=1e-3, alpha=1.0, log=print):
    """One H after the frozen ones; returns the net and its validation loss (their test loss, last state)."""
    torch.manual_seed(seed)
    dev = Xtr.device
    net = make().to(dev)
    Qtr, Qva = fixed_basis(fixed, Xtr), fixed_basis(fixed, Xva)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)
    half = max(1, steps // 2)
    curve = []
    for step in range(steps):
        if (step + 1) % half == 0:
            for g in opt.param_groups:
                g["lr"] *= 0.5
        idx = torch.randint(0, len(Xtr), (batch,), generator=gen, device=dev)
        loss = deflation_loss(net, Xtr[idx], Ftr[idx], None if Qtr is None else Qtr[idx], alpha, True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 5) == 0:
            curve.append((step + 1, float(loss.item()), deflation_validation(net, Xva[:CURVE_N], Fva[:CURVE_N],
                                                                             None if Qva is None else Qva[:CURVE_N],
                                                                             alpha)))
    for p in net.parameters():
        p.requires_grad_(False)
    val = deflation_validation(net, Xva, Fva, Qva, alpha)
    log(f"    deflation H{len(fixed) + 1}: train {loss.item():.3e}, validation {val:.3e}")
    return net, val, curve


def deflation_validation(net, X, Fh, Qb, alpha, chunk=512):
    tot = 0.0
    for i in range(0, len(X), chunk):
        q = None if Qb is None else Qb[i:i + chunk]
        tot += deflation_loss(net, X[i:i + chunk], Fh[i:i + chunk], q, alpha, False).item() * len(X[i:i + chunk])
    return float(tot / len(X))


class Stack(nn.Module):
    """Frozen per-quantity networks as one map [B, N] -> [B, K]."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.cat([h(x) for h in self.nets], 1)
