"""Experiment 77 -- the exact budget frontier of the best hidden lift, with a certified lower bound (README_EXPERIMENTS.md,
entries of 05.11.2026; follows exp75).

exp75 follows CGLS on the hidden vorticity dq0. CGLS regularises implicitly in the q-norm, while exp75's budget is in the
stream function, so its path need not be the best adjustment of a given psi size: its leftover at a budget is only an
upper bound. Here, for one norm of the adjustment d = dq0 - Qq0 (psi: ||Lap^-1 d||; energy: ||grad Lap^-1 d||; enstrophy:
||d||), the problem min_y ||M y - r0||^2 with y the adjustment in that norm (d = T y, T a Fourier multiplier) is
bidiagonalised (Golub-Kahan, k steps, the right vectors reorthogonalised), and the Tikhonov solutions
y(lam) = argmin ||M y - r0||^2 + lam ||y||^2 inside the Krylov space are checked with the full tangent at a fixed grid of
lam: the exact residual, ||y||^2 and the gradient G = M^T (M y - r0) + lam y. Since the Tikhonov objective f is
2 lam-strongly convex, f* >= f(y) - ||G||^2 / lam, and for every adjustment with ||y||^2 <= B^2,
||M y - r0||^2 >= f*(lam) - lam B^2 (weak duality; summed over pairs with one lam and the pairs' joint budget). So each
seed gets a certified lower bound and a feasible upper bound on the best leftover at each budget, in exp69's quotient.

Run:  python exp77_lift_frontier.py pair --seed 42 --pair 0 --norm psi --save <stem>
      python exp77_lift_frontier.py run --runs <dir> --seeds 42 --threads 1
      python exp77_lift_frontier.py summary --runs <dir> --lcurve <exp75 summary.json>
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp45_neural_2d as e45                               # noqa: E402
import exp51_noise_weak as e51                             # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402
import exp75_lcurve as e75                                 # noqa: E402
import qg2d                                                # noqa: E402

CANDS = "rotation,S,boost_x,boost_y,sup_x,sup_y,sup_xy,sup_x2-y2,sup_r2"
NORMS = ("psi", "energy", "enstrophy")
BUDGETS = e75.BUDGETS
DENSE = 10.0 ** np.linspace(-3.0, 1.5, 46)                  # budgets of the figure's bound curves
LAM_DECADES = (-8.0, 1.0)                                   # lam / lam_ref, lam_ref = the norm's scale of M^T M
LAM_PER_DECADE = 4


def mults(g, norm):
    """Fourier multipliers (w, tinv): the adjustment in the norm is y = irfft(w rfft(d)), and d = irfft(tinv rfft(y))."""
    k2 = g.K2
    nz = k2 > 0
    one = torch.ones_like(k2)
    k = torch.sqrt(torch.where(nz, k2, one))
    if norm == "psi":
        w, tinv = -1.0 / torch.where(nz, k2, one), -k2
    elif norm == "energy":
        w, tinv = -1.0 / k, -k
    else:
        w, tinv = one, one
    zero = torch.zeros_like(k2)
    return torch.where(nz, w, zero), torch.where(nz, tinv, zero)


def apply(g, m, f):
    return qg2d.irfft(g, m * torch.fft.rfft2(f))


def sizes(g, d):
    """Squared psi, energy and enstrophy sizes of d [m, n, n] (whole box): [3, m]."""
    return torch.stack([(apply(g, mults(g, nm)[0], d) ** 2).sum((-2, -1)) for nm in NORMS])


LAM_REF = {"psi": 10.0, "energy": 0.17, "enstrophy": 0.15}  # about the largest eigenvalue of M^T M (seed 7 development:
                                                            # 8.6, 0.168, 0.150; seed 42 psi 12.9), fixed before the
                                                            # reported runs


def lam_grid(ref):
    """One lam grid for all pairs of a norm (the joint bound needs one lam per point)."""
    lo, hi = LAM_DECADES
    n = int(round((hi - lo) * LAM_PER_DECADE)) + 1
    return ref * 10.0 ** np.linspace(lo, hi, n)


def setup(args):
    """exp75's pair setup: the operator, the scalar lift's residual r0 and the quotient's normalisers."""
    s, r = args.seed, args.pair
    j = 10 + 16 * (r % 2)
    g = e69.grid_of(args)
    c = e69.load(args, args.n_train, 4000 + s, "c", np.float64)
    q = e69.load(args, args.n_train, 4000 + s, "q", np.float64)
    dc, dq = e45.Data(g, c, args.dt), e45.Data(g, q, args.dt)
    cand = e69.candidates(dc.s, args.kappa)
    names = args.cands.split(",")
    V = torch.tensor(e69.vecs([cand[k] for k in names], [(-2.0 if k == "S" else 0.0) for k in names]))
    sl, K = g.sl, args.K
    rr, jj = torch.tensor([r]), torch.tensor([j])
    Qc0 = torch.einsum("fm,fhw->mhw", V, e69.chars_obs(dc, rr, jj, slice(None))[0])
    Qq0 = torch.einsum("fm,fhw->mhw", V, e69.chars_lift(dc, dq, rr, jj, slice(None))[0])
    jk = j + torch.arange(1, K + 1)
    Qk = torch.einsum("fm,kfhw->mkhw", V, e69.chars_obs(dc, torch.full((K,), r), jk, sl))
    base = e69.chars_obs(dc, rr, jj, sl)[0, :4 * e69.NM]
    trBB = float(((e69.chars_obs(dc, torch.full((K,), r), jk, sl)[:, :4 * e69.NM] - base) ** 2).sum())
    trG0 = K * float((base ** 2).sum())
    q0, c0 = dq.u[r, j][None], dc.u[r, j][None]
    zero = torch.zeros_like(Qc0)

    def Op(x):
        return e69.c_response(g, q0, c0, x, zero, K, args.dt, args.nsub, sl)

    with torch.no_grad():
        b = e69.c_response(g, q0, c0, zero, Qc0, K, args.dt, args.nsub, sl) - Qk
        r0 = -(b + Op(Qq0))
        A = e69.c_response(g, q0, c0, Qq0, Qc0, K, args.dt, args.nsub, sl) - Qc0[:, None][..., sl, sl]
    B = Qk - Qc0[:, None][..., sl, sl]
    den = ((A ** 2).sum((1, 2, 3)) + (B ** 2).sum((1, 2, 3))).numpy()
    Qn = (K * (Qc0[..., sl, sl] ** 2).sum((1, 2))).numpy()
    bg = sizes(g, q0)[:, 0].numpy()                         # the background's psi, energy and enstrophy sizes
    return dict(g=g, names=names, r=r, j=j, Op=Op, r0=r0, den=den, Qn=Qn, trBB=trBB, trG0=trG0, bg=bg)


def pair(args):
    """One pair and one norm: bidiagonalisation, then the checked Tikhonov points on the lam grid."""
    t0 = time.time()
    st = setup(args)
    g, Op, r0, names = st["g"], st["Op"], st["r0"], st["names"]
    w, tinv = mults(g, args.norm)

    def M(y):
        return Op(apply(g, tinv, y))

    def MT(u):
        y = torch.zeros((u.shape[0], g.n, g.n), dtype=u.dtype, requires_grad=True)
        return torch.autograd.grad((M(y) * u).sum(), y)[0]

    def nrm(a):
        return torch.sqrt((a ** 2).flatten(1).sum(1))

    m, k = len(names), args.k
    W = torch.zeros((m, k + 1, g.n, g.n), dtype=r0.dtype)    # right vectors v_1..v_{k+1}
    beta = nrm(r0)
    u = r0 / beta[:, None, None, None]
    v = MT(u)
    alpha = nrm(v)
    W[:, 0] = v / alpha[:, None, None]
    al, be = [alpha], [beta]
    for i in range(k):
        with torch.no_grad():
            u = M(W[:, i]) - alpha[:, None, None, None] * u
            beta = nrm(u)
            u = u / beta[:, None, None, None]
        v = MT(u) - beta[:, None, None] * W[:, i]
        for _ in range(2):
            v = v - torch.einsum("mi,mihw->mhw", torch.einsum("mihw,mhw->mi", W[:, :i + 1], v), W[:, :i + 1])
        alpha = nrm(v)
        W[:, i + 1] = v / alpha[:, None, None]
        al.append(alpha)
        be.append(beta)
        if args.log_every and (i + 1) % args.log_every == 0:
            print(f"  pair ({st['r']}, {st['j']}) {args.norm}: step {i + 1} ({time.time() - t0:.0f} s)", flush=True)
    al, be = torch.stack(al).numpy(), torch.stack(be).numpy()   # [k + 1, m]: alpha_1..alpha_{k+1}, beta_1..beta_{k+1}
    Bs, svd = [], []
    for c in range(m):
        Bc = np.zeros((k + 1, k))
        Bc[np.arange(k), np.arange(k)] = al[:k, c]
        Bc[np.arange(1, k + 1), np.arange(k)] = be[1:k + 1, c]
        Bs.append(Bc)
        svd.append(np.linalg.svd(Bc, full_matrices=False))
    ref = LAM_REF[args.norm] if args.lam_ref == 0 else (args.lam_ref if args.lam_ref > 0 else float(svd[0][1][0] ** 2))
    lams = lam_grid(ref)
    nl = len(lams)
    res, ny, gn, rp, nzp = (np.zeros((nl, m)) for _ in range(5))
    sz = np.zeros((nl, 3, m))
    for i, lam in enumerate(lams):
        Z = np.zeros((m, k))
        for c in range(m):
            P, sg, Qt = svd[c]
            Z[c] = Qt.T @ (sg / (sg ** 2 + lam) * (be[0, c] * P[0]))
            e = Bs[c] @ Z[c]
            e[0] -= be[0, c]
            rp[i, c], nzp[i, c] = float(e @ e), float(Z[c] @ Z[c])
        y = torch.einsum("mi,mihw->mhw", torch.tensor(Z), W[:, :k])
        with torch.no_grad():
            rv = M(y) - r0
        G = MT(rv) + lam * y
        res[i] = (rv ** 2).sum((1, 2, 3)).numpy()
        ny[i] = (y ** 2).sum((1, 2)).numpy()
        gn[i] = (G ** 2).sum((1, 2)).numpy()
        sz[i] = sizes(g, apply(g, tinv, y)).numpy()
    smax2 = [float(svd[c][1][0] ** 2) for c in range(m)]
    out = dict(config=vars(args), seed=args.seed, pair=[st["r"], st["j"]], norm=args.norm, names=names, k=k,
               lams=lams.tolist(), r0n=(r0 ** 2).sum((1, 2, 3)).numpy().tolist(), res=res.tolist(), ny=ny.tolist(),
               gn=gn.tolist(), res_proj=rp.tolist(), ny_proj=nzp.tolist(), sizes=sz.tolist(), alpha=al.tolist(),
               beta=be.tolist(), den=st["den"].tolist(), Qn=st["Qn"].tolist(), trBB=st["trBB"], trG0=st["trG0"],
               bg=st["bg"].tolist(), smax2=smax2, seconds=time.time() - t0)
    print(f"[frontier s{args.seed} pair ({st['r']}, {st['j']}) {args.norm}] k {k} ({time.time() - t0:.0f} s); "
          f"sigma_max^2 {min(smax2):.3g} to {max(smax2):.3g}", flush=True)
    for i in range(0, nl, LAM_PER_DECADE * 2):
        print(f"  lam {lams[i]:.1e}: " + ", ".join(
            f"{nm} {res[i, c] / out['r0n'][c]:.2g} at {np.sqrt(sz[i, NORMS.index(args.norm), c] / st['bg'][NORMS.index(args.norm)]):.2g}"
            f" (gap {gn[i, c] / lam / out['r0n'][c]:.1g}, proj {rp[i, c] / out['r0n'][c]:.2g})"
            for c, nm in enumerate(names)), flush=True)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save + ".json", "w") as f:
            json.dump(out, f)
        print(f"  saved {args.save}.json")


def bounds(parts, mu=1.0):
    """One seed and norm from its pairs: the checked frontier points and, at each budget, the feasible upper bound and
    the certified lower bound on the best leftover (exp69's quotient: sums over pairs over the scalar lift's
    denominator); budgets in the norm's own size relative to the background's."""
    names, lams = parts[0]["names"], np.array(parts[0]["lams"])
    norm = parts[0]["norm"]
    ib = NORMS.index(norm)
    res, ny, gn = (sum(np.array(p[k]) for p in parts) for k in ("res", "ny", "gn"))
    sz = sum(np.array(p["sizes"]) for p in parts)             # [nl, 3, m]
    r0n = sum(np.array(p["r0n"]) for p in parts)
    den, Qn = sum(np.array(p["den"]) for p in parts), sum(np.array(p["Qn"]) for p in parts)
    cmu = sum(p["trBB"] for p in parts) / sum(p["trG0"] for p in parts)
    D = den + mu * cmu * Qn
    bg = sum(np.array(p["bg"]) for p in parts)
    Y0 = bg[ib]
    out = {}
    for c, nm in enumerate(names):
        rel = np.sqrt(ny[:, c] / Y0)
        other = {n2: np.sqrt(sz[:, i2, c] / bg[i2]).tolist() for i2, n2 in enumerate(NORMS)}
        fy = res[:, c] + lams * ny[:, c] - gn[:, c] / lams    # certified lower bound on f*(lam), joint over pairs
        ub, lb = {}, {}
        for bv in BUDGETS:
            ok = rel <= bv
            ub[str(bv)] = float(min([r0n[c]] + list(res[ok, c]))) / D[c]
            lb[str(bv)] = float(max(0.0, np.max(fy - lams * bv ** 2 * Y0))) / D[c]
        ubd = [float(min([r0n[c]] + list(res[rel <= bv, c]))) / D[c] for bv in DENSE]
        lbd = [float(max(0.0, np.max(fy - lams * bv ** 2 * Y0))) / D[c] for bv in DENSE]
        out[nm] = dict(leftover=(res[:, c] / D[c]).tolist(), rel=rel.tolist(), sizes=other, scalar=float(r0n[c] / D[c]),
                       ub=ub, lb=lb, gap=(gn[:, c] / lams / D[c]).tolist(), ub_dense=ubd, lb_dense=lbd)
    return dict(norm=norm, lams=lams.tolist(), dense=DENSE.tolist(), curves=out, pairs=[p["pair"] for p in parts])


def jobs(args):
    out = []
    for s in args.seeds.split(","):
        for nm in args.norms.split(","):
            for r in range(args.obs_pairs):
                stem = os.path.join(args.runs, f"fr_{nm}_s{s}_p{r}")
                out.append((stem + ".json", ["exp77_lift_frontier.py", "pair", "--seed", s, "--pair", str(r), "--norm",
                                             nm, "--cache", args.cache, "--k", str(args.k), "--cands", args.cands,
                                             "--save", stem, "--threads", str(max(args.threads, 1))]))
    return out


def summary(args):
    res = {}
    for nm in args.norms.split(","):
        for s in args.seeds.split(","):
            parts = []
            for r in range(args.obs_pairs):
                p = os.path.join(args.runs, f"fr_{nm}_s{s}_p{r}.json")
                if os.path.exists(p):
                    with open(p) as f:
                        parts.append(json.load(f))
            if len(parts) < args.obs_pairs:
                print(f"  {nm} seed {s}: {len(parts)} of {args.obs_pairs} pairs")
                continue
            res.setdefault(nm, {})[s] = bounds(parts, args.mu)
    with open(os.path.join(args.runs, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = []
    for nm, rs in res.items():
        lines += [f"## {nm} norm: best leftover at each budget, certified lower bound / feasible upper bound", "",
                  "| seed | field | scalar lift | " + " | ".join(f"{b:g}" for b in BUDGETS) + " |",
                  "|" + "---|" * (3 + len(BUDGETS))]
        for s, r in rs.items():
            for k, o in r["curves"].items():
                lines.append(f"| {s} | {k} | {o['scalar']:.2e} | " + " | ".join(
                    f"{o['lb'][str(b)]:.1e} / {o['ub'][str(b)]:.1e}" for b in BUDGETS) + " |")
        lines.append("")
    lc = None
    if args.lcurve:
        with open(args.lcurve) as f:
            lc = json.load(f)
    v = verdicts(res, lc)
    if v:
        lines += ["Verdicts (registered 05.11.2026): " + "; ".join(
            f"{k} {'MET' if n == d == 3 else 'NOT MET'} ({n}/{d})" for k, (n, d) in v.items())]
    text = "\n".join(lines)
    with open(os.path.join(args.runs, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


BOOSTS = ("boost_x", "boost_y")
SUPS = ("sup_x", "sup_y", "sup_xy", "sup_x2-y2", "sup_r2")


def verdicts(res, lc=None):
    """FR1-FR4 (README_EXPERIMENTS.md, 05.11.2026): (seeds meeting, seeds with all three norms)."""
    seeds = [s for s in res.get(NORMS[0], {}) if all(s in res.get(nm, {}) for nm in NORMS)]
    if not seeds:
        return {}
    out = {k: 0 for k in ("FR1", "FR2", "FR3", "FR4")}
    for s in seeds:
        ok = dict.fromkeys(out, True)
        for nm in NORMS:
            c = res[nm][s]["curves"]
            ok["FR1"] &= all(c[k]["lb"]["3.0"] >= 0.3 * c[k]["scalar"] for k in BOOSTS)
            ok["FR2"] &= all(c[k]["lb"]["0.3"] >= 0.05 * c[k]["scalar"] for k in SUPS)
            for k in ("rotation", "S"):
                best = c[k]["ub"]["0.3"]
                if nm == "psi" and lc is not None and s in lc:
                    best = min(best, lc[s]["curves"][k]["budget"]["0.3"])
                ok["FR3"] &= best <= 1e-3 * c[k]["scalar"]
            ok["FR4"] &= all(c[k]["lb"]["0.1"] >= 0.7 * c[k]["ub"]["0.1"] for k in BOOSTS + SUPS)
        for k in out:
            out[k] += bool(ok[k])
    return {k: (n, len(seeds)) for k, n in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pair", "run", "summary"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pair", type=int, default=0)
    ap.add_argument("--norm", default="psi", choices=NORMS)
    ap.add_argument("--norms", default="psi,energy,enstrophy")
    ap.add_argument("--lcurve", default=None, help="exp75's summary.json, for FR3 in the psi norm")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--runs", default=os.path.join(e69.RESULTS, "tracer_frontier_runs"))
    ap.add_argument("--cache", default=os.path.join(e69.RESULTS, "tracer_cache"))
    ap.add_argument("--cands", default=CANDS)
    ap.add_argument("--k", type=int, default=150)
    ap.add_argument("--lam-ref", type=float, default=0.0, help="0: the fixed table; < 0: this run's sigma_max^2 (development)")
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--score", type=float, default=4.5)
    ap.add_argument("--nt", type=int, default=51)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--obs-pairs", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.what == "run":
        e51.run(args, jobs(args))
    else:
        {"pair": pair, "summary": summary}[args.what](args)


if __name__ == "__main__":
    main()
