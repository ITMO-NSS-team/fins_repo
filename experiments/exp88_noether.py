"""Experiment 88 (D88) -- data-driven Noether for a nonlocal equation, and the pairing at an equation-free symmetry
count.

D74 paired KdV's multipliers (adjoint transport, cosym.py) with exp46's symmetry spans at exp46's true dimension (its
own count was 2, 2, 3). Here the symmetry side is A81's pencil through the exact solver, and the span's dimension r* is
read without the equation by A81's refinement rule: the lowest quotients classified exact (refined <= 1e-14, or <= 1e-2
of the base value), counted from the bottom.
  kdv  D74's multipliers (exp74 --op exact on data seed 1000 + s) against A81's KdV span (expected r* = 3: u_x, K, K5):
       share of D_x Lambda in the span; operator pencils of weight 1 and 3 over c(u) D^j (exp74's), expected D_x and
       Magri's D^3 + 4 u D + 2 u_x, read as (1/4) D^3 + u D + (1/2) u_x.
  bo   multipliers by adjoint transport through A81's solver, D^T Phi Lambda(Phi u) = Lambda(u), in A81's class for BO
       (products of d_x^b H^a u and H of two- or three-factor products, weights 0..4, reduced per weight by A81's SVD):
       own count, graded readout by weight, a numerical Helmholtz test; shares of D_x Lambda (weights <= 3, images in
       A81's class) in A81's BO span (expected r* = 3: u_x, K, K4); operator pencil of weight 1 over D_x, H D_x, u, H u
       (expected D_x, BO's Hamiltonian operator).
Truth (scoring only): BO's cosymmetries in the same reduced class, the null space of D_Lambda[u](K[u]) + D_K[u]^T
Lambda(u) on A81's generic fields (from the equation's right-hand side, like A81's commutator reference; normaliser the
images' and the values' size, so that the constant counts); and the gradients of the conserved densities of D87's
class. Spans and shares over the held-out snapshots of A81's refined run, every field on the solver's 2/3 band. The BO
multiplier data are zero-mean (A81's initial data): with a mean, a function of the mass is conserved and its gradient,
a constant fixed by the mean, enters the class through Cotlar's identity, on the torus (H f)^2 - f^2 - 2 H(f H f) =
-(mean f)^2.

  python exp88_noether.py run --seed 1 --sym-runs <A81 runs dir> --mult <exp74 json> --out <json>
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from torch.func import jvp, vjp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import cosym as CS                                         # noqa: E402
import exp46_jet_symmetries as e46                         # noqa: E402
import exp81_nonlocal_jets as e81                          # noqa: E402
import exp87_integrable as e87                             # noqa: E402
import jets as J                                           # noqa: E402

L = 2 * np.pi
NTR, NT, HOR, EVERY = 32, 49, 16, 16       # BO multipliers: trajectories, snapshots, horizon, start spacing
CHUNK = 16
TOL_REF = 1e-11                            # cosymmetry reference: eigenvalues below this are exact (A81's tol)
CASIMIR = 1e-12
MISS_OK, SHARE_OK, NEXT_OK = 1e-6, 1e-9, 1e-2
MAGRI = np.array([0.5, 1.0, 0.25])         # (1/2) u_x + u D + (1/4) D^3, ops [(0, u_x), (1, u), (3, 1)]
BO_OPS = ("D_x", "H D_x", "u", "H u")


def band(f, n):
    """Fields [..., n] projected on the solver's 2/3 band (torch)."""
    return torch.fft.irfft(torch.fft.rfft(torch.as_tensor(f, dtype=torch.float64)) * e81.mask_of(n), n=n)


def deriv(f, n, j=1):
    return torch.fft.irfft((1j * e81.wavenumbers(n)) ** j * torch.fft.rfft(f) * e81.mask_of(n), n=n)


def hilbert(f, n):
    return torch.fft.irfft(e81.g_symbol(1.0, e81.wavenumbers(n)) * torch.fft.rfft(f) * e81.mask_of(n), n=n)


def mul(f, g, n, pad=4):
    """Product on a grid pad times finer, projected on the band (no aliasing for band-limited factors)."""
    a = e81.to_pad(torch.fft.rfft(f), n, pad * n)
    b = e81.to_pad(torch.fft.rfft(g), n, pad * n)
    return torch.fft.irfft(e81.from_pad(a * b, n, pad * n, e81.mask_of(n)), n=n)


def refinement_count(lb, lf):
    """A81's refinement rule from the bottom: the number of lowest quotients classified exact."""
    r = 0
    for a, b in zip(lb, lf):
        if e81.classify(a, b) != "exact":
            break
        r += 1
    return r


def sym_span(pde, seed, runs):
    """A81's span through the refined run's pencil at the refinement count; its characteristics on the held-out data."""
    b = json.load(open(os.path.join(runs, e81.stem_of(pde, seed) + ".json")))
    f = json.load(open(os.path.join(runs, e81.stem_of(pde, seed, fine=True) + ".json")))
    z = np.load(os.path.join(runs, e81.stem_of(pde, seed, fine=True) + ".npz"))
    lb, lf = b["levels"]["all"]["lam"], f["levels"]["all"]["lam"]
    rstar = refinement_count(lb, lf)
    cfg = f["config"]
    sol = e81.Solver(pde, cfg["n"], cfg["nu"])
    grid = (cfg["nt"], cfg["dt"], cfg["nsub"])
    ut = sol.solve(e81.initial(pde, cfg["n"], 12, np.random.default_rng(4600 + seed)), *grid)
    ue = sol.solve(e81.initial(pde, cfg["n"], 6, np.random.default_rng(5600 + seed)), *grid)
    klass = e81.Klass(pde)
    scale = (float(z["sigma"]), float(z["k0"]))
    nb = len(klass.mons)
    T, _ = e81.reduce_basis(klass.values(ut, scale).reshape(nb, -1).numpy())
    lam, Cv = e46.gsolve(T.T @ z["N"] @ T, T.T @ z["D"] @ T)
    states = ue.reshape(-1, cfg["n"])
    S = torch.tensor(T @ Cv[:, :rstar])
    Q = torch.einsum("im,i...->m...", S, klass.values(states, scale))
    return dict(rstar=rstar, lam_base=lb[:6], lam_fine=lf[:6], classes=[e81.classify(a, c) for a, c in zip(lb, lf)],
                lam_check=lam[:6].tolist(), Q=Q.reshape(rstar, -1).numpy(), states=states, n=cfg["n"])


def share_in(Q, g):
    """cos^2 of the angle between g [M] and span(Q rows) in L2 over the stacked held-out states."""
    return 1.0 - e46.missing(Q, g[None])


def operator_pencil(images, Q):
    """Operators B = sum beta_l B_l with B Lambda inside span(Q) for every multiplier: images [M, n_ops] per
    multiplier; residual outside the span over the images' size, solved like every other pencil."""
    Qt = Q.T

    def outside(X):
        return X - Qt @ np.linalg.lstsq(Qt, X, rcond=None)[0]

    Nb = sum(outside(I).T @ outside(I) for I in images)
    Db = sum(I.T @ I for I in images)
    lb, Vb = C.solve(Nb, Db)
    best = Vb[:, 0] / Vb[np.argmax(np.abs(Vb[:, 0])), 0]
    return lb, best


def kdv_part(seed, runs, mult):
    sp_ = sym_span("kdv", seed, runs)
    n, states = sp_["n"], sp_["states"]
    d = json.load(open(mult))
    z = np.load(os.path.splitext(mult)[0] + ".npz")
    basis, ranks = CS.multiplier_basis(d["rmax"], 2)
    k = d["own_count"]
    r, W, _ = C.grade_readout(z["V"][:, :k], ranks, z["D"])
    fields = torch.tensor(CS.multiplier_fields(states.numpy(), L, basis))                   # [p, S, n]
    lams = [(float(r[j]), band(torch.einsum("i,i...->...", torch.tensor(W[:, j]), fields), n)) for j in range(k)]
    out = dict(rstar=sp_["rstar"], classes=sp_["classes"][:6], lam_base=sp_["lam_base"], lam_fine=sp_["lam_fine"],
               lam_check=sp_["lam_check"], mult_own_count=k, mult_missing=d["missing"], shares=[])
    for R, lam in lams:
        Rr = int(round(R))
        if Rr + 1 > 7:
            out["shares"].append(dict(rank=R, share=None, note="image outside A81's class (weight > 7)"))
            continue
        g = deriv(lam, n)
        if float(g.norm()) <= CASIMIR * max(float(lam.norm()), 1e-300):
            out["shares"].append(dict(rank=R, share=None, note="Casimir (D_x Lambda = 0)"))
            continue
        out["shares"].append(dict(rank=R, share=share_in(sp_["Q"], g.reshape(-1).numpy())))
    u, ux = states, deriv(states, n)
    out["operators"] = []
    for w in (1, 3):
        ops = [(j, ks) for j in range(w + 1) for ks in ([()] if w == j else J.monomials_of_rank(w - j, 2))]
        coef = {(): torch.ones_like(u), (0,): u, (1,): ux}
        images = []
        for R, lam in lams:
            if int(round(R)) + w <= 7:
                cols = [mul(coef[ks], deriv(lam, n, j) if j else lam, n).reshape(-1) for j, ks in ops]
                images.append(torch.stack(cols, 1).numpy())
        lb, best = operator_pencil(images, sp_["Q"])
        names = [(J.pretty(J.monomial(ks)) + " " if ks else "") + (f"D^{j}" if j else "1") for j, ks in ops]
        entry = dict(weight=w, ops=names, lam=lb[:3].tolist(), operator=best.tolist(), n_multipliers=len(images))
        if w == 3:
            entry["coef_error"] = float(np.linalg.norm(best - MAGRI) / np.linalg.norm(MAGRI))
        else:
            entry["coef_error"] = float(np.linalg.norm(best - np.array([1.0])))
        out["operators"].append(entry)
    return out


def level_reduction(Mv, weights):
    """A81's SVD reduction per weight level: T [nb, r] block-structured, the reduced coordinates' weights."""
    w = np.round(np.asarray(weights), 6)
    blocks, ranks = [], []
    T = np.zeros((len(w), 0))
    for wv in sorted(set(w)):
        idx = np.where(w == wv)[0]
        Tw, rw = e81.reduce_basis(Mv[idx])
        if rw == 0:
            continue
        blk = np.zeros((len(w), rw))
        blk[idx] = Tw
        T = np.concatenate([T, blk], 1)
        ranks += [float(wv)] * rw
    return T, ranks


def helmholtz(c, klass, scale, states, n, seed, m=8):
    """Largest relative defect of <w, D_Lambda[u] v> - <v, D_Lambda[u] w> over m random states and band-limited
    directions: zero iff Lambda's Frechet derivative is self-adjoint (Lambda is a variational derivative)."""
    ct = torch.tensor(c)
    f = lambda v: torch.einsum("i,i...->...", ct, klass.values(v, scale))
    dirs = e81.generic_fields(n, 2 * m, 1.0, 4.0, 9900 + seed)
    out = 0.0
    for t in range(m):
        u = states[(t * 37) % len(states)][None]
        v, w = dirs[2 * t][None], dirs[2 * t + 1][None]
        _, Dv = jvp(f, (u,), (v,))
        _, Dw = jvp(f, (u,), (w,))
        a, b = float((w * Dv).sum()), float((v * Dw).sum())
        out = max(out, abs(a - b) / max(abs(a) + abs(b), 1e-300))
    return out


def bo_part(seed, runs):
    sp_ = sym_span("bo", seed, runs)
    n, states = sp_["n"], sp_["states"]
    spec = e81.PDES["bo"]
    u0 = e81.initial("bo", n, NTR, np.random.default_rng(1000 + seed)).numpy()        # zero mean, as A81
    sol = e81.Solver("bo", n)
    u = sol.solve(torch.tensor(u0), NT, spec["dt"], spec["nsub"])
    starts = list(range(0, NT - HOR, EVERY))
    U0 = torch.cat([u[:, j] for j in starts])
    J1 = deriv(U0, n)
    sigma = float(U0.std())
    k0 = float(((J1 ** 2).mean() / ((U0 - U0.mean()) ** 2).mean()).sqrt())
    scale = (sigma, k0)
    klass = e81.Klass("bo")
    nb = len(klass.mons)

    def fmap(v):
        return sol.solve(v, HOR + 1, spec["dt"], spec["nsub"])[:, -1]

    A, L0 = [], []
    for a in range(0, len(U0), CHUNK):
        x0 = U0[a:a + CHUNK]
        out, pull = vjp(fmap, x0)
        lk = klass.values(out.detach(), scale)
        l0 = klass.values(x0, scale)
        A.append(torch.stack([pull(lk[i])[0] - l0[i] for i in range(nb)]).reshape(nb, -1))
        L0.append(l0.reshape(nb, -1))
    A, L0 = torch.cat(A, 1).numpy(), torch.cat(L0, 1).numpy()
    T, ranks = level_reduction(L0, klass.weights)
    Ar, Lr = T.T @ A, T.T @ L0
    N, D = Ar @ Ar.T, Lr @ Lr.T
    lam, V = C.solve(N, D)
    k, ratio = C.own_count(lam, cap=min(16, len(lam) - 1))
    r, W, inv = C.grade_readout(V[:, :k], ranks, D)
    coefs = [T @ W[:, j] for j in range(k)]
    held = klass.values(states, scale)                                                        # [nb, S, n]
    lams = [(float(r[j]), torch.einsum("i,i...->...", torch.tensor(coefs[j]), held)) for j in range(k)]
    # truth 1: cosymmetries of the equation in the same reduced class, on A81's generic fields
    ug = e81.generic_fields(n, 96, sigma, k0, 7700 + seed)
    Kf = lambda v: e81.rhs_exact("bo", v)
    vals, dvals = jvp(lambda v: klass.values(v, scale), (ug,), (Kf(ug),))
    _, pullK = vjp(Kf, ug)
    At = torch.stack([pullK(vals[i])[0] for i in range(nb)]).reshape(nb, -1).numpy()
    Bt = dvals.reshape(nb, -1).numpy()
    Rt = At + Bt
    Tg, ranks_g = level_reduction(vals.reshape(nb, -1).numpy(), klass.weights)
    Vg = vals.reshape(nb, -1).numpy()
    lam_c, C_c = e46.gsolve(Tg.T @ (Rt @ Rt.T) @ Tg, Tg.T @ (At @ At.T + Bt @ Bt.T + Vg @ Vg.T) @ Tg)
    kt = int(np.sum(lam_c < TOL_REF))
    truth = torch.einsum("im,i...->m...", torch.tensor(Tg @ C_c[:, :kt]), held).reshape(kt, -1).numpy()
    read = torch.stack([lam for _, lam in lams]).reshape(k, -1).numpy()
    miss_c = e46.missing(read[:kt] if k >= kt else read, truth)
    # truth 2: gradients of D87's conserved densities (ranks to 6, at most one H factor)
    dens = e87.NonlocalDensities("bo", n)
    G, _ = dens.ev.gradients(states.numpy())                                                  # [p, S, n]
    gt = band(torch.tensor(np.einsum("ij,isn->jsn", dens.Vt, G)), n).reshape(dens.Vt.shape[1], -1).numpy()
    low = [j for j in range(k) if r[j] < 3.5]
    miss_d = e46.missing(read[low], gt) if low else float(gt.shape[0])
    res = dict(rstar=sp_["rstar"], classes=sp_["classes"][:6], lam_base=sp_["lam_base"], lam_fine=sp_["lam_fine"],
               lam_check=sp_["lam_check"], p=len(ranks), weights=sorted(set(ranks)), lam=lam[:16].tolist(),
               own_count=k, ratio=ratio, graded=[], cosym_count=kt, lam_ref=lam_c[:kt + 2].tolist(),
               missing_cosym=miss_c, density_count=int(dens.Vt.shape[1]), missing_densities=miss_d,
               n_low=len(low), scale=[sigma, k0])
    for j in range(k):
        c = coefs[j]
        top = np.argsort(-np.abs(c))[:6]
        c = c / c[top[0]]
        res["graded"].append(dict(weight=float(r[j]), invariance=float(inv[j]),
                                  helmholtz=helmholtz(coefs[j], klass, scale, states, n, seed),
                                  multiplier=" ".join(f"{c[i]:+.6g} {klass.name(i)}" for i in sorted(top)
                                                      if abs(c[i]) > 1e-6)))
    res["shares"] = []
    for R, fld in lams:
        if R + 1 > 4.0 + 1e-6:
            res["shares"].append(dict(weight=R, share=None, note="image outside A81's class (weight > 4)"))
            continue
        g = deriv(fld, n)
        if float(g.norm()) <= CASIMIR * max(float(fld.norm()), 1e-300):
            res["shares"].append(dict(weight=R, share=None, note="Casimir (D_x Lambda = 0)"))
            continue
        res["shares"].append(dict(weight=R, share=share_in(sp_["Q"], g.reshape(-1).numpy())))
    Hu = hilbert(states, n)
    images = []
    for R, fld in lams:
        if R + 1 <= 4.0 + 1e-6:
            dl = deriv(fld, n)
            cols = [dl, hilbert(dl, n), mul(states, fld, n), mul(Hu, fld, n)]
            images.append(torch.stack([c_.reshape(-1) for c_ in cols], 1).numpy())
    lb, best = operator_pencil(images, sp_["Q"])
    res["operator"] = dict(ops=list(BO_OPS), lam=lb[:3].tolist(), operator=best.tolist(), n_multipliers=len(images),
                           coef_error=float(np.linalg.norm(best - np.array([1.0, 0.0, 0.0, 0.0]))))
    return res, dict(N=N, D=D, lam=lam, V=V, T=T, ranks=np.array(ranks))


def run(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    out = dict(seed=args.seed, sym_runs=args.sym_runs, mult=args.mult)
    out["kdv"] = kdv_part(args.seed, args.sym_runs, args.mult)
    out["bo"], arrays = bo_part(args.seed, args.sym_runs)
    out["seconds"] = time.time() - t0
    kd, bo = out["kdv"], out["bo"]
    print(f"[D88] seed {args.seed} ({out['seconds']:.0f} s)", flush=True)
    print(f"  KdV: A81 refinement count {kd['rstar']} (" + ", ".join(kd["classes"][:5]) + "); D74 multipliers "
          f"{kd['mult_own_count']} (missing {kd['mult_missing']:.1e})", flush=True)
    for s in kd["shares"]:
        print(f"    rank {s['rank']:.2f}: " + (f"share {s['share']:.12f}" if s["share"] is not None else s["note"]),
              flush=True)
    for o in kd["operators"]:
        print(f"    weight {o['weight']}: lowest {o['lam'][0]:.1e}" + (f", next {o['lam'][1]:.1e}" if len(o["lam"]) > 1
              else "") + ": " + " ".join(f"{b:+.6g} {nm}" for b, nm in zip(o["operator"], o["ops"]))
              + f" (error {o['coef_error']:.1e})", flush=True)
    print(f"  BO: A81 refinement count {bo['rstar']} (" + ", ".join(bo["classes"][:5]) + f"); multiplier class "
          f"{bo['p']}, weights {bo['weights']}", flush=True)
    print("    lowest eigenvalues: " + " ".join(f"{v:.1e}" for v in bo["lam"][:8]), flush=True)
    print(f"    own count {bo['own_count']} (ratio {bo['ratio']:.1e}); cosymmetries of the equation in the class "
          f"{bo['cosym_count']} (missing {bo['missing_cosym']:.1e}); against D87's densities ({bo['density_count']}) "
          f"{bo['missing_densities']:.1e}", flush=True)
    for g in bo["graded"]:
        print(f"    weight {g['weight']:.3f} (Helmholtz {g['helmholtz']:.1e}): {g['multiplier']}", flush=True)
    for s in bo["shares"]:
        print(f"    weight {s['weight']:.2f}: " + (f"share {s['share']:.12f}" if s["share"] is not None
                                                  else s["note"]), flush=True)
    o = bo["operator"]
    print(f"    operator: lowest {o['lam'][0]:.1e}, next {o['lam'][1]:.1e}: "
          + " ".join(f"{b:+.3e} {nm}" for b, nm in zip(o["operator"], o["ops"])), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        np.savez(os.path.splitext(args.out)[0] + ".npz", **arrays)


def summary(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, missing = {}, []
    for sd in seeds:
        f = os.path.join(args.runs, f"d88_s{sd}.json")
        if not os.path.exists(f):
            missing.append(sd)
            continue
        rows[sd] = json.load(open(f))

    def shares_ok(part, key, wanted):
        got = {int(round(x[key])): x for x in part["shares"]}
        if any(w not in got or got[w]["share"] is None or got[w]["share"] < 1 - SHARE_OK for w in wanted):
            return False
        return 0 in got and got[0]["share"] is None and got[0]["note"].startswith("Casimir")

    tests = {
        "NP0": ("A81's refinement count r* = 3 for KdV and BO",
                lambda d: d["kdv"]["rstar"] == 3 and d["bo"]["rstar"] == 3),
        "NP1": ("BO multipliers: own count 4 at weights 0-3 = cosymmetry count; missing < 1e-6 (reference, densities); "
                "Helmholtz < 1e-6",
                lambda d: (d["bo"]["own_count"] == 4 == d["bo"]["cosym_count"]
                           and [int(round(g["weight"])) for g in d["bo"]["graded"]] == [0, 1, 2, 3]
                           and d["bo"]["missing_cosym"] < MISS_OK and d["bo"]["missing_densities"] < MISS_OK
                           and all(g["helmholtz"] < MISS_OK for g in d["bo"]["graded"]))),
        "NP2": ("shares of D_x Lambda >= 1 - 1e-9 (BO weights 1-3, KdV ranks 2, 4, 6), the constant a Casimir",
                lambda d: shares_ok(d["bo"], "weight", (1, 2, 3)) and shares_ok(d["kdv"], "rank", (2, 4, 6))),
        "NP3": ("BO weight-1 operator D_x: other coefficients < 1e-6, next eigenvalue > 1e-2",
                lambda d: (abs(d["bo"]["operator"]["operator"][0] - 1.0) < 1e-12
                           and max(abs(b) for b in d["bo"]["operator"]["operator"][1:]) < MISS_OK
                           and d["bo"]["operator"]["lam"][1] > NEXT_OK)),
        "NP4": ("KdV weight-3 operator (1/2) u_x + u D + (1/4) D^3: coefficient error < 1e-6, next eigenvalue > 1e-2",
                lambda d: (d["kdv"]["operators"][1]["coef_error"] < MISS_OK
                           and d["kdv"]["operators"][1]["lam"][1] > NEXT_OK)),
    }
    V = {}
    for key, (text, test) in tests.items():
        ok = [sd for sd, d in rows.items() if test(d)]
        V[key] = dict(text=text, met=len(ok) == len(seeds), detail=f"{len(ok)}/{len(seeds)}",
                      failed=[sd for sd in seeds if sd not in ok])
        print(f"{key}: {'MET' if V[key]['met'] else 'NOT MET'} ({V[key]['detail']}) -- {text}", flush=True)
    if missing:
        print("missing runs:", missing, flush=True)
    for sd, d in rows.items():
        kd, bo = d["kdv"], d["bo"]
        ks = [x["share"] for x in kd["shares"] if x["share"] is not None]
        bs = [x["share"] for x in bo["shares"] if x["share"] is not None]
        print(f"  s{sd}: r* {kd['rstar']}, {bo['rstar']}; KdV D74 count {kd['mult_own_count']} (missing "
              f"{kd['mult_missing']:.1e}), shares 1 - {max(abs(1 - v) for v in ks):.1e}, Magri error "
              f"{kd['operators'][1]['coef_error']:.1e}; BO count {bo['own_count']} (cosym {bo['cosym_count']}, missing "
              f"{bo['missing_cosym']:.1e}, densities {bo['missing_densities']:.1e}), Helmholtz "
              f"{max(g['helmholtz'] for g in bo['graded']):.1e}, shares 1 - {max(abs(1 - v) for v in bs):.1e}, "
              f"D_x others {max(abs(b) for b in bo['operator']['operator'][1:]):.1e}", flush=True)
    if args.out:
        with open(args.out + ".json", "w") as fh:
            json.dump(dict(verdicts=V, missing=missing, seeds=seeds), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--seed", type=int, required=True, help="A81 seed of the symmetry runs; data seed 1000 + s")
    p.add_argument("--sym-runs", required=True, help="A81 runs (kdv, bo: base and _fine json, _fine npz)")
    p.add_argument("--mult", required=True, help="exp74 json (with its npz) on data seed 1000 + s")
    p.add_argument("--out", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
