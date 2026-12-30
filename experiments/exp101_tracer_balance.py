"""Experiment 101 -- conservation and balance laws of a tracer observed without its flow, from snapshots alone.

exp69's system: a tracer c advected by a hidden incompressible flow (the stream function of a decaying vorticity q,
scaled by a; a = 0 leaves c_t = kappa Lap c) and diffusing with kappa. Only snapshots of c are used: no equation, no
operator calls, no time derivative. Two pencils over local functionals of c (line D's pencil, re-implemented in 2D):
- conservation: densities rho(c, grad c) of degree <= 3; c^T rho is conserved iff its increments along every
  trajectory vanish (D73's drift / spread pencil);
- balance: densities plus productions sigma(c, grad c, grad grad c) of degree <= 3; (a, b) is a closed balance law
  iff  a . I(t) - b . int_0^t S(s) ds  is constant along every trajectory, I = int rho, S = int sigma (the time
  integral by Simpson's rule over the snapshots). Normaliser: the spread of I plus the size of tau S over the states
  (block diagonal: the production class contains the densities' functionals, and cross terms would make it singular),
  tau the window.
Both classes are taken modulo total derivatives (functionals that vanish on every periodic field), read from their
values on random band-limited fields. Theory: for an incompressible flow, int F(c) has the closed balance
d/dt int F(c) = -kappa int F''(c) |grad c|^2 whatever the flow (c, c^2, c^3 in the class); with no flow every density
has a closed balance (c's equation is closed); with the flow a density with gradients picks up the hidden strain,
-int rho_{grad c} . (grad u)^T grad c, which no production of c alone can match.

  python exp101_tracer_balance.py run --flow 1 --seed 1001 --save balance101/dev/a1_s1001
  python exp101_tracer_balance.py run --flow 1 --seed 1001 --refine 2 --save balance101/dev/a1_s1001_fine
  python exp101_tracer_balance.py summary --runs balance101/reg --seeds 42,43,44
"""

import argparse
import itertools
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from scipy.integrate import cumulative_simpson
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp69_hidden_tracer as e69          # noqa: E402

RESULTS = e69.RESULTS
AMP = tuple(e69.VORT["amp"])
FACTORS = ("c", "cx", "cy", "cxx", "cxy", "cyy")
NDENS = 3                                  # densities use c, c_x, c_y; productions all six factors
QUOT_TOL = 1e-10                           # singular values below this (relative) are total derivatives
OWN_FLOOR = 1e-12                          # D73's own count (largest ratio) with eigenvalues clipped here: noise-free data


def monomials(nf, maxdeg=3):
    """Multisets of factor indices of degree 1..maxdeg."""
    return [m for d in range(1, maxdeg + 1) for m in itertools.combinations_with_replacement(range(nf), d)]


DENS = monomials(NDENS)
PROD = monomials(len(FACTORS))


def name(m):
    return "*".join(FACTORS[i] for i in m)


def factor_fields(g, c, pad=2):
    """c [M, n, n] -> the six factor fields [6, M, N, N] on the zero-padded grid N = pad n (Nyquist modes dropped)."""
    n, N = g.n, pad * g.n
    ch = torch.fft.rfft2(c)
    ch[..., n // 2, :] = 0
    ch[..., :, n // 2] = 0
    ikx, iky = g.ikx, g.iky
    specs = [ch, ikx * ch, iky * ch, ikx * ikx * ch, ikx * iky * ch, iky * iky * ch]
    out = torch.zeros((6, c.shape[0], N, N), dtype=c.dtype)
    h = n // 2
    for i, s in enumerate(specs):
        p = torch.zeros((c.shape[0], N, N // 2 + 1), dtype=s.dtype)
        p[:, :h, :h] = s[:, :h, :h]
        p[:, -h:, :h] = s[:, -h:, :h]
        out[i] = torch.fft.irfft2(p, s=(N, N)) * (N * N) / (n * n)
    return out


def values(F, mons):
    """Means over the padded grid of the products [len(mons), M] (alias-free for degree <= 3 at pad 2)."""
    return torch.stack([torch.prod(F[list(m)], 0).mean((-2, -1)) for m in mons]).numpy()


def random_fields(g, M, seed):
    """Band-limited random fields with the data's scale (spectrum exp(-|k| / 2), zero mean removed: the class keeps c)."""
    rng = np.random.default_rng(seed)
    K = np.sqrt(g.K2.cpu().numpy())
    amp = np.exp(-K / 2.0)
    re = rng.standard_normal((M,) + K.shape) * amp
    im = rng.standard_normal((M,) + K.shape) * amp
    h = torch.tensor(re + 1j * im) * (g.n ** 2) * 0.05
    return torch.fft.irfft2(h, s=(g.n, g.n)) + torch.tensor(rng.uniform(0.0, 1.0, (M, 1, 1)))


def mono_scale(F, mons):
    """A monomial's size without cancellation: the product of its factors' rms [len(mons)]."""
    f = F.pow(2).mean((1, 2, 3)).sqrt().numpy()
    return np.array([np.prod(f[list(m)]) for m in mons])


def reduce_basis(V, s):
    """Columns of T span the class modulo total derivatives: the row space of the values V [p, M] scaled by s."""
    U, sv, _ = np.linalg.svd(V / s[:, None], full_matrices=False)
    r = int((sv > QUOT_TOL * sv[0]).sum())
    return U[:, :r] / s[:, None], r


def heat_rates(g, F_c, c, mons, kappa):
    """d/dt int rho along c_t = kappa Lap c, by a directional derivative of the padded products [len(mons), M]."""
    lap = factor_fields(g, kappa * torch.fft.irfft2(-g.K2 * torch.fft.rfft2(c), s=(g.n, g.n)))
    out = []
    for m in mons:
        tot = 0.0
        for j, i in enumerate(m):
            rest = list(m[:j]) + list(m[j + 1:])
            tot = tot + (torch.prod(F_c[rest], 0) if rest else 1.0) * lap[i]
        out.append(tot.mean((-2, -1)))
    return torch.stack(out).numpy()


def classes(g, kappa, seed=7):
    """Quotient bases and, on random fields, the heat closure's productions of every density (least squares in the
    production class; the residual says whether the class holds them)."""
    c = random_fields(g, 384, seed)
    F = factor_fields(g, c)
    Vd, Vp = values(F, DENS), values(F, PROD)
    Td, rd = reduce_basis(Vd, mono_scale(F, DENS))
    Tp, rp = reduce_basis(Vp, mono_scale(F, PROD))
    R = heat_rates(g, F, c, DENS, kappa)                        # [p_dens, M]
    A = (Tp.T @ Vp).T                                           # [M, rp]
    Rr = (Td.T @ R).T                                           # [M, rd]
    coef, *_ = np.linalg.lstsq(A, Rr, rcond=None)
    resid = np.linalg.norm(A @ coef - Rr, axis=0) / np.maximum(np.linalg.norm(Rr, axis=0), 1e-300)
    return dict(Td=Td, Tp=Tp, rd=rd, rp=rp, heat_coef=coef, heat_resid=resid)


def simulate(args, g, seed, refine=1):
    """Functionals of c along trajectories: I [p_dens, B, nt], S [p_prod, B, nt] (raw monomials)."""
    e69.VORT["amp"] = tuple(args.flow * x for x in AMP)
    dt, nt, nsub = args.dt / refine, (args.nt - 1) * refine + 1, args.nsub
    q0, c0 = e69.initial(g, args.n_traj, np.random.default_rng(seed))
    if args.filter == "none":
        g.filtr = torch.ones_like(g.filtr)
    elif args.filter == "dealias":                                # 2/3 rule, the initial c projected on it too
        g.filtr = g.mask.clone()
        c0 = torch.fft.irfft2(g.mask * torch.fft.rfft2(c0), s=(g.n, g.n))
    I = np.zeros((len(DENS), args.n_traj, nt))
    S = np.zeros((len(PROD), args.n_traj, nt))
    cmax = 0.0
    with torch.no_grad():
        for i in range(0, args.n_traj, args.batch):
            q, c = q0[i:i + args.batch], c0[i:i + args.batch]
            b = slice(i, i + len(c))
            for j in range(nt):
                if j:
                    for _ in range(nsub):
                        q, c = e69.step(g, q, c, dt / nsub)
                F = factor_fields(g, c)
                I[:, b, j] = values(F, DENS)
                S[:, b, j] = values(F, PROD)
            cmax = max(cmax, float(c.abs().max()))
    if not (np.isfinite(I).all() and np.isfinite(S).all()):
        raise SystemExit("non-finite functionals")
    return I, S, dt, nt


def pencils(Ir, Sr, cls, dt, K, every):
    """Conservation and balance pencils in the reduced coordinates; windows of K snapshots at every `every`."""
    I = np.einsum("pr,pbt->rbt", cls["Td"], Ir)
    S = np.einsum("pr,pbt->rbt", cls["Tp"], Sr)
    B = cumulative_simpson(S, dx=dt, axis=2, initial=0.0)
    tau = K * dt
    nt = I.shape[2]
    starts = range(0, nt - K, every)
    dI = np.concatenate([(I[:, :, s + 1:s + K + 1] - I[:, :, s:s + 1]).reshape(I.shape[0], -1) for s in starts], 1)
    dB = np.concatenate([(B[:, :, s + 1:s + K + 1] - B[:, :, s:s + 1]).reshape(B.shape[0], -1) for s in starts], 1)
    bI = np.concatenate([I[:, :, s] for s in starts], 1)
    bS = np.concatenate([S[:, :, s] for s in starts], 1)
    cI, cS = bI - bI.mean(1, keepdims=True), tau * bS            # a production's size, not its spread: its mean drives the drift
    Nc, Dc = dI @ dI.T / dI.shape[1], cI @ cI.T / cI.shape[1]        # per drift term and per state
    d = np.concatenate([dI, -dB], 0)
    rd, rp = I.shape[0], S.shape[0]
    Db = np.zeros((rd + rp, rd + rp))
    Db[:rd, :rd], Db[rd:, rd:] = Dc, cS @ cS.T / cS.shape[1]   # block diagonal: a production may repeat a density
    return dict(Nc=Nc, Dc=Dc, Nb=d @ d.T / d.shape[1], Db=Db)


def solve(N, D, tol=1e-9):
    """Ascending generalised eigenpairs after diagonal scaling (D73's conslaw.solve), restricted to the directions
    where the data spread D is above tol (relative): directions the data do not vary along carry no information."""
    s = np.sqrt(np.clip(np.diag(D), 1e-300, None))
    Nn, Dn = N / np.outer(s, s), D / np.outer(s, s)
    w, U = np.linalg.eigh(Dn)
    keep = w > tol * w.max()
    W = U[:, keep] / np.sqrt(w[keep])
    lam, Y = np.linalg.eigh(W.T @ Nn @ W)
    return lam, (W @ Y) / s[:, None]


def truth(cls, kappa, flow):
    """Closed balance laws in reduced coordinates [rd + rp, k]: with no flow every density with its heat production;
    with a flow the F(c) densities c, c^2, c^3 (their productions are the heat closure's, the advection integrates out)."""
    Td, coef = cls["Td"], cls["heat_coef"]
    Tdp = np.linalg.pinv(Td)                                   # monomial -> reduced density coordinates
    if flow == 0:
        A = np.eye(cls["rd"])
    else:
        A = np.stack([Tdp[:, DENS.index(m)] for m in [(0,), (0, 0), (0, 0, 0)]], 1)
    return np.concatenate([A, coef @ A], 0)


def own_count(lam, floor=OWN_FLOOR):
    """The k at the largest ratio lam[k] / lam[k - 1] after clipping at floor (D73's own count)."""
    lo = np.maximum(np.asarray(lam, dtype=float), floor)
    r = lo[1:] / lo[:-1]
    return int(np.argmax(r)) + 1, float(r.max())


def missing(V, Vtrue, M):
    """Dimensions of Vtrue outside span(V) in the metric M (D73's missing)."""
    d = np.sqrt(np.clip(np.diag(M), 1e-300, None))
    w, U = np.linalg.eigh(M / np.outer(d, d))
    R = (U * np.sqrt(np.clip(w, 0, None))) @ U.T                   # metric root in the diagonally scaled coordinates

    def orth(X):
        Y = R @ (X * d[:, None])
        Q, s, _ = np.linalg.svd(Y, full_matrices=False)
        return Q[:, s > 1e-10 * s[0]]
    A, B = orth(V), orth(Vtrue)
    return float(B.shape[1] - (np.linalg.svd(A.T @ B, compute_uv=False) ** 2).sum())


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    g = e69.Grid(args.n, args.L, args.score, torch.float64, "cpu", args.kappa)
    cls = classes(g, args.kappa)
    Ir, Sr, dt, nt = simulate(args, g, 6100 + args.seed, args.refine)
    K, every = args.K * args.refine, args.every * args.refine
    P = pencils(Ir, Sr, cls, dt, K, every)
    lc, Vc = solve(P["Nc"], P["Dc"])
    lb, Vb = solve(P["Nb"], P["Db"])
    T = truth(cls, args.kappa, args.flow)
    k = T.shape[1]
    miss = missing(Vb[:, :k], T, P["Db"])
    Tdp = np.linalg.pinv(cls["Td"])
    miss_c = missing(Vc[:, :1], Tdp[:, [DENS.index((0,))]], P["Dc"])   # the one conserved density: int c
    own_b, gap_b = own_count(lb)
    own_c, gap_c = own_count(lc)
    out = dict(flow=args.flow, seed=args.seed, refine=args.refine, n=args.n, nt=nt, dt=dt, nsub=args.nsub, K=K,
               every=every, kappa=args.kappa, filter=args.filter, n_traj=args.n_traj, rd=cls["rd"], rp=cls["rp"],
               heat_resid=cls["heat_resid"].tolist(), lam_cons=lc.tolist(), lam_bal=lb[:24].tolist(),
               truth_rank=k, missing=miss, missing_cons=miss_c, own_bal=own_b, gap_bal=gap_b, own_cons=own_c, gap_cons=gap_c,
               time=time.time() - t0)
    print(f"[a {args.flow:g} s{args.seed} refine {args.refine}] n {args.n}, nt {nt}, dt {dt:g}, filter {args.filter}; "
          f"classes {cls['rd']} densities, {cls['rp']} productions (heat closure in class to "
          f"{cls['heat_resid'].max():.1e}); {out['time']:.0f} s", flush=True)
    print("  conservation: " + " ".join(f"{v:.1e}" for v in lc[:6]), flush=True)
    print("  balance:      " + " ".join(f"{v:.1e}" for v in lb[:16]), flush=True)
    print(f"  own count: conservation {own_c} (ratio {gap_c:.1e}), balance {own_b} (ratio {gap_b:.1e}); truth rank {k}, "
          f"missing {miss:.4f} (conservation vs int c: {miss_c:.1e})", flush=True)
    if args.save:
        stem = args.save if os.path.isabs(args.save) else os.path.join(RESULTS, args.save)
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        with open(stem + ".json", "w") as f:
            json.dump(out, f, indent=1)
        np.savez(stem + ".npz", Ir=Ir, Sr=Sr, Vb=Vb[:, :24], Vc=Vc)


FLOWS = (0.0, 0.25, 0.5, 1.0)
MISS_OK, GAP_OK, DOSE_OK = 1e-3, 1e4, 16.0


def summary(args):
    runs = args.runs if os.path.isabs(args.runs) else os.path.join(RESULTS, args.runs)
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = {}
    for s in seeds:
        for a in FLOWS:
            f = os.path.join(runs, f"a{a:g}_s{s}.json")
            if os.path.exists(f):
                rows[(a, s)] = json.load(open(f))
    for (a, s), d in sorted(rows.items()):
        lb = d["lam_bal"]
        k = d["truth_rank"]
        print(f"a {a:<4g} s{s}: conservation own {d['own_cons']} (missing vs int c {d.get('missing_cons', float('nan')):.1e}); balance own "
              f"{d['own_bal']} (truth {k}, missing {d['missing']:.1e}); lam[k-1] {lb[k - 1]:.1e}, lam[k] {lb[k]:.1e}, "
              f"ratio {lb[k] / max(lb[k - 1], OWN_FLOOR):.1e}", flush=True)
    n = len(seeds)
    have = lambda test, flows: sum(bool(test(rows[(a, s)])) for a in flows for s in seeds if (a, s) in rows)
    ver = {}
    ver["B0"] = dict(text="13 densities, 44 productions modulo total derivatives; heat productions in the class to 1e-12",
                     met=have(lambda d: d["rd"] == 13 and d["rp"] == 44 and max(d["heat_resid"]) <= 1e-12, FLOWS)
                     == 4 * n)
    ver["B1"] = dict(text=f"conservation own count 1 (int c, missing < {MISS_OK}) at every flow amplitude",
                     met=have(lambda d: d["own_cons"] == 1 and d.get("missing_cons", 1.0) < MISS_OK, FLOWS) == 4 * n,
                     detail=have(lambda d: d["own_cons"] == 1 and d.get("missing_cons", 1.0) < MISS_OK, FLOWS))
    ver["B2"] = dict(text=f"a = 0: balance own count 13, missing < {MISS_OK} against the heat closure's balances",
                     met=have(lambda d: d["own_bal"] == 13 and d["missing"] < MISS_OK, (0.0,)) == n,
                     detail=have(lambda d: d["own_bal"] == 13 and d["missing"] < MISS_OK, (0.0,)))
    ver["B3"] = dict(text=f"a > 0: balance own count 3, missing < {MISS_OK} against int c, int c^2, int c^3's balances",
                     met=have(lambda d: d["own_bal"] == 3 and d["missing"] < MISS_OK, FLOWS[1:]) == 3 * n,
                     detail=have(lambda d: d["own_bal"] == 3 and d["missing"] < MISS_OK, FLOWS[1:]))
    gap = lambda d: d["lam_bal"][3] / max(d["lam_bal"][2], OWN_FLOOR) >= GAP_OK
    ver["B4"] = dict(text=f"a > 0: lam_4 / lam_3 >= {GAP_OK:g}", met=have(gap, FLOWS[1:]) == 3 * n,
                     detail=have(gap, FLOWS[1:]))
    dose = {}
    for s in seeds:
        if all((a, s) in rows for a in FLOWS[1:]):
            l4 = [rows[(a, s)]["lam_bal"][3] for a in FLOWS[1:]]
            dose[s] = dict(lam4=l4, ok=bool(l4[0] < l4[1] < l4[2] and l4[2] / l4[0] >= DOSE_OK))
    ver["B5"] = dict(text=f"lam_4 rises with a over 0.25, 0.5, 1 and lam_4(1) / lam_4(0.25) >= {DOSE_OK:g}",
                     met=len(dose) == n and all(v["ok"] for v in dose.values()),
                     detail={s: [round(x, 8) for x in v["lam4"]] for s, v in dose.items()})
    for k, v in ver.items():
        print(f"{k}: {'MET' if v['met'] else 'NOT MET'} ({v.get('detail', '')}) -- {v['text']}", flush=True)
    if args.save:
        with open(args.save + ".json", "w") as f:
            json.dump(dict(rows={f"a{a:g}_s{s}": {k: d[k] for k in ("own_cons", "missing_cons", "own_bal", "missing",
                                                                     "lam_bal", "lam_cons", "truth_rank")}
                                 for (a, s), d in rows.items()}, verdicts=ver), f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--flow", type=float, default=1.0, help="the hidden vorticity's scale a")
    p.add_argument("--seed", type=int, default=1001, help="data seed 6100 + s")
    p.add_argument("--refine", type=int, default=1, help="snapshot spacing and substep divided by this, same horizon")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--score", type=float, default=4.5)
    p.add_argument("--kappa", type=float, default=0.05)
    p.add_argument("--nt", type=int, default=129)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--nsub", type=int, default=2)
    p.add_argument("--n-traj", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--every", type=int, default=16)
    p.add_argument("--filter", default="dealias", choices=["pyqg", "dealias", "none"],
                   help="after each step: the 2/3 rule (default), exp69's pyqg filter or none")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--save", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", default="balance101/reg")
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--save", default=None)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
