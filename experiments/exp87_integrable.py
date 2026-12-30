"""Experiment 87 (D87) -- conservation laws of A81's eight equations, and a joint integrability fingerprint.

A81 (exp81_nonlocal_jets.py) reads generalised symmetries through the solution operator and tells integrable equations
from the others by refining the simulator. Here the conservation pencil (D73, conslaw.py) reads the conserved densities
of the same eight equations from snapshots of the same solver, and the two witnesses are combined (registered rule):
  hierarchy      symmetries beyond u_x and K exact (A81's lam3), more than three densities     kdv, mkdv, bo
  linearisable   symmetries exact, at most three densities                                    burgers
  Hamiltonian    symmetries approximate, exactly three densities (mass, momentum, energy)      fkdv
  dissipative    symmetries approximate, at most two densities                                kdvb, ks, bob
Neither witness alone places burgers: its symmetries are those of an integrable equation (Cole-Hopf), its conservation
count that of a dissipative one.

Classes (densities modulo total derivatives, graded by w(u), w(d_x) = 1):
  kdv, kdvb, ks   jet monomials, w(u) = 2, ranks 1..14 (D73's KdV class)
  mkdv            jet monomials, w(u) = 1, ranks 1..8
  burgers         jet monomials, w(u) = 1, ranks 1..6
  bo, bob         monomials in u_k and d_x^k H u, at most one H factor, w(u) = 1, ranks 1..6 (D73's BO class)
  fkdv            the same with G = H Lambda^(1/2) (A81's G at alpha = 1.5), w(u) = 1.5, w(G) = 0.5, ranks 1.5..7.5
Truth (scoring only): local classes symbolic (jets.conserved_in, the whole class at once: kdvb and ks are not graded),
nonlocal ones the null space of the equation's exact rates (A81's rhs_exact) on random states.
Data: A81's solver (integrating-factor RK4) with its grid, snapshot step and substeps, A81's initial data, 64
trajectories of 128 snapshots (data seed 1000 + s); half of the zero-mean families (bo, bob, fkdv, ks) on a uniform
background in [-0.5, 0.5] (with zero-mean data int u has no spread). Pencil: D73's on the data's own later snapshots,
windows of K = 64 every 32; own count (largest ratio above the 1e-6 floor); graded readout.

  python exp87_integrable.py run --pde bo --seed 1 --out d87dev/bo_s1.json
  python exp87_integrable.py summary --runs <dir> --sym-runs <A81 runs dir> --seeds 112,...,121 --out <stem>
"""

import argparse
import json
import os
import sys
import time
from fractions import Fraction

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import exp81_nonlocal_jets as e81                          # noqa: E402
import jets as J                                           # noqa: E402
import nljets as NL                                        # noqa: E402

U = J.U
L = 2 * np.pi
NT, K, EVERY, NTRAJ = 128, 64, 32, 64
ENSEMBLE_SEED = 20261112        # random states of the nonlocal quotient and of the oracle truth (not data)
ORACLE_FLOOR = 1e-10
BACKGROUND = ("bo", "bob", "fkdv", "ks")
PDES = e81.INTEGRABLE + e81.NONINTEGRABLE
CLASSES = {
    "kdv": dict(local=True, w=2, rmax=14, F=-U[3] - 6 * U[0] * U[1]),
    "kdvb": dict(local=True, w=2, rmax=14, F=-U[3] - 6 * U[0] * U[1] + sp.Rational(1, 10) * U[2]),
    "ks": dict(local=True, w=2, rmax=14, F=-U[0] * U[1] - U[2] - sp.Rational(1, 16) * U[4]),
    "mkdv": dict(local=True, w=1, rmax=8, F=-U[3] - 6 * U[0] ** 2 * U[1]),
    "burgers": dict(local=True, w=1, rmax=6, F=U[2] + 2 * U[0] * U[1]),
    "bo": dict(local=False, w=Fraction(1), alpha=1.0, rmax=Fraction(6)),
    "bob": dict(local=False, w=Fraction(1), alpha=1.0, rmax=Fraction(6)),
    "fkdv": dict(local=False, w=Fraction(3, 2), alpha=1.5, rmax=Fraction(15, 2)),
}
THEORY_COUNT = dict(kdv=7, mkdv=5, burgers=1, bo=4, kdvb=1, ks=1, fkdv=3, bob=1)
THEORY_CLASS = dict(kdv="hierarchy", mkdv="hierarchy", bo="hierarchy", burgers="linearisable", fkdv="Hamiltonian",
                    kdvb="dissipative", ks="dissipative", bob="dissipative")
MISS_OK = 1e-6
FLOOR_C = 1e-10                 # conservation quotients at most this (negative ones are round-off: 0) are exact
DROP_EXACT, DROP_APPROX = 1e-2, 0.1


def random_states(n, Nx, rng, modes=12):
    """Band-limited random fields on [0, 2 pi) with a background (D73's ensemble)."""
    x = np.arange(Nx) * L / Nx
    u = np.zeros((n, Nx))
    for r in range(n):
        u[r] = rng.uniform(-1, 1)
        for m in range(1, modes + 1):
            u[r] += rng.standard_normal() * np.exp(-m / 4) * np.cos(m * x + rng.uniform(0, 2 * np.pi))
    return u


class LocalDensities:
    """Jet monomials modulo total derivatives, ranks 1..rmax at w(u); symbolic truth over the whole class."""

    def __init__(self, pde):
        spec = CLASSES[pde]
        basis, ranks = [], []
        for R in range(1, spec["rmax"] + 1):
            qb = J.quotient_basis(J.monomials_of_rank(R, spec["w"]))
            basis += qb
            ranks += [float(R)] * len(qb)
        self.basis, self.ranks = basis, ranks
        cols = J.conserved_in(basis, sp.expand(spec["F"]))
        self.Vt = (np.array([[float(c) for c in col] for col in cols]).T if cols else np.zeros((len(basis), 0)))
        self.names = [J.pretty(J.monomial(b)) for b in basis]

    def functionals(self, u):
        return C.functionals(u, L, self.basis)


class NonlocalDensities:
    """Monomials in u_k and d_x^k G u (at most one G factor; G = H at alpha = 1) modulo total derivatives and G's
    identities (nljets), ranks w(u)..rmax in steps of 1/2; oracle truth from the exact rates."""

    def __init__(self, pde, Nx):
        spec = CLASSES[pde]
        alpha = spec["alpha"]
        wh = Fraction(alpha).limit_denominator(8) - 1
        ens = random_states(64, Nx, np.random.default_rng(ENSEMBLE_SEED))
        basis, ranks = [], []
        R = spec["w"]
        while R <= spec["rmax"]:
            q = NL.quotient_basis(NL.monomials_of_rank(R, spec["w"], max_h=1, wh=wh), ens, L, alpha=alpha)
            basis += q
            ranks += [float(R)] * len(q)
            R += Fraction(1, 2)
        self.basis, self.ranks = basis, ranks
        self.ev = NL.Evaluator(basis, L, Nx, alpha=alpha)
        op = "H" if alpha == 1.0 else "G"
        self.names = [NL.name(b, op) for b in basis]
        fresh = random_states(256, Nx, np.random.default_rng(ENSEMBLE_SEED + 1))
        ut = e81.rhs_exact(pde, torch.tensor(fresh)).numpy()
        Rr = self.ev.rates(fresh, ut)
        c0 = self.ev.numpy_functionals(fresh)
        c0 = c0 - c0.mean(1, keepdims=True)
        lam, V = C.solve(Rr @ Rr.T, c0 @ c0.T)
        kt = int(np.sum(lam < ORACLE_FLOOR))
        self.Vt = V[:, :kt]
        self.oracle_lam = lam[:kt + 2].tolist()

    def functionals(self, u):
        return self.ev.numpy_functionals(u)


def data(pde, seed, refine=1):
    """A81's solver and initial data: [B, Nx, Nt] (D73's layout), data seed 1000 + seed."""
    spec = e81.PDES[pde]
    rng = np.random.default_rng(1000 + seed)
    u0 = e81.initial(pde, spec["n"], NTRAJ, rng).numpy()
    if pde in BACKGROUND:
        u0 = u0 + np.where(rng.random(NTRAJ) < 0.5, 0.0, rng.uniform(-0.5, 0.5, NTRAJ))[:, None]
    sol = e81.Solver(pde, spec["n"])
    u = sol.solve(torch.tensor(u0), NT, spec["dt"], spec["nsub"] * refine)
    if not torch.isfinite(u).all():
        raise SystemExit("non-finite solution")
    return np.moveaxis(u.numpy(), 1, 2)


def run(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    spec = e81.PDES[args.pde]
    cls = LocalDensities(args.pde) if CLASSES[args.pde]["local"] else NonlocalDensities(args.pde, spec["n"])
    p = len(cls.basis)
    u = data(args.pde, args.seed, args.refine)
    I = cls.functionals(np.moveaxis(u, 2, 1))                                   # [p, B, Nt]
    starts = list(range(0, NT - K, EVERY))
    N, D, _, _ = C.pencil_series(I, starts, K)
    lam, V = C.solve(N, D)
    k, ratio = C.own_count(np.abs(lam), cap=min(24, len(lam) - 1))
    kt = int(cls.Vt.shape[1])
    res = dict(pde=args.pde, seed=args.seed, data_seed=1000 + args.seed, refine=args.refine, n=spec["n"],
               dt=spec["dt"], nsub=spec["nsub"] * args.refine, nt=NT, n_traj=NTRAJ, K=K, every=EVERY, p=p,
               k_true=kt, theory=THEORY_COUNT[args.pde], own_count=k, ratio=ratio, lam=lam[:30].tolist(),
               basis=cls.names, ranks=cls.ranks, u_range=[float(u.min()), float(u.max())],
               mean_range=[float(u.mean(1).min()), float(u.mean(1).max())])
    if hasattr(cls, "oracle_lam"):
        res["oracle_lam"] = cls.oracle_lam
    if kt:
        res["missing"] = C.missing(V[:, :kt], cls.Vt, D)[0]
        res["missing_own"] = C.missing(V[:, :k], cls.Vt, D)[0] if k else float(kt)
        res["containment"] = [C.containment(V[:, :kt], cls.Vt[:, j], D) for j in range(kt)]
    if k:
        r, W, inv = C.grade_readout(V[:, :k], cls.ranks, D)
        read = []
        sd = np.sqrt(np.clip(np.diag(D), 0, None))
        for j in range(k):
            c = W[:, j] / W[np.argmax(np.abs(W[:, j]) * sd), j]
            mag = np.abs(c) * sd
            top = np.argsort(-mag)[:6]
            read.append(dict(rank=float(r[j]), invariance=float(inv[j]),
                             density=" ".join(f"{c[i]:+.6g} {cls.names[i]}" for i in sorted(top)
                                              if mag[i] > 1e-6 * mag.max())))
        res["graded"] = read
    res["seconds"] = time.time() - t0
    print(f"[{args.pde}] seed {args.seed} (data seed {1000 + args.seed}), refine {args.refine}: class {p} densities, "
          f"{kt} conserved in it (theory {THEORY_COUNT[args.pde]}); u in [{res['u_range'][0]:.2f}, "
          f"{res['u_range'][1]:.2f}], means [{res['mean_range'][0]:.2f}, {res['mean_range'][1]:.2f}]", flush=True)
    print("  lowest eigenvalues: " + " ".join(f"{v:.1e}" for v in lam[:max(kt, k) + 4]), flush=True)
    print(f"  own count {k} (ratio {ratio:.1e}); missing ({kt}) {res.get('missing', float('nan')):.2e}, at the own "
          f"count {res.get('missing_own', float('nan')):.2e} ({res['seconds']:.0f} s)", flush=True)
    for g in res.get("graded", []):
        print(f"  rank {g['rank']:.3f} (invariance {g['invariance']:.1e}): {g['density']}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        np.savez(os.path.splitext(args.out)[0] + ".npz", N=N, D=D, lam=lam, V=V[:, :min(p, 30)], Vt=cls.Vt)


def refine_class(lb, lf):
    """A81's refinement rule on conservation quotients: exact if the refined value is <= FLOOR_C (negative values are
    round-off) or <= 1e-2 of the base value, approximate if >= 0.1 of it, otherwise inconclusive."""
    lb, lf = max(lb, 0.0), max(lf, 0.0)
    if lf <= FLOOR_C:
        return "exact"
    if lb <= FLOOR_C:
        return "inconclusive"
    r = lf / lb
    return "exact" if r <= DROP_EXACT else ("approximate" if r >= DROP_APPROX else "inconclusive")


def refine_count(lb, lf):
    """Conserved densities without a threshold on the data: the lowest quotients classified exact, from the bottom."""
    k = 0
    for a, b in zip(lb, lf):
        if refine_class(a, b) != "exact":
            break
        k += 1
    return k


def joint_class(sym, k):
    """The registered rule: A81's lam3 class (exact / approximate) and the conservation count k."""
    if sym == "exact":
        return "hierarchy" if k >= 4 else "linearisable"
    if sym == "approximate":
        return "Hamiltonian" if k == 3 else ("dissipative" if k <= 2 else "inconsistent")
    return "inconclusive"


def summary(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    rows, missing_runs = {}, []
    for pde in PDES:
        for s in seeds:
            fc = os.path.join(args.runs, f"{pde}_s{s}.json")
            fcf = os.path.join(args.runs, f"{pde}_s{s}_fine.json")
            fb = os.path.join(args.sym_runs, e81.stem_of(pde, s) + ".json")
            ff = os.path.join(args.sym_runs, e81.stem_of(pde, s, fine=True) + ".json")
            if not all(os.path.exists(f) for f in (fc, fcf, fb, ff)):
                missing_runs.append(f"{pde}_s{s}")
                continue
            c, cf, b, f = (json.load(open(x)) for x in (fc, fcf, fb, ff))
            l3 = (e81.stats(b)[1], e81.stats(f)[1])
            sym = e81.classify(*l3)
            n = min(len(c["lam"]), len(cf["lam"]))
            k = refine_count(c["lam"][:n], cf["lam"][:n])
            rows[f"{pde}_s{s}"] = dict(pde=pde, seed=s, count=k, own_count=c["own_count"],
                                       own_count_fine=cf["own_count"], k_true=c["k_true"], theory=THEORY_COUNT[pde],
                                       missing=c.get("missing"), missing_fine=cf.get("missing"), ratio=c["ratio"],
                                       classes=[refine_class(x, y) for x, y in zip(c["lam"][:12], cf["lam"][:12])],
                                       lam=c["lam"][:c["k_true"] + 2], lam_fine=cf["lam"][:c["k_true"] + 2],
                                       ranks_read=[g["rank"] for g in c.get("graded", [])], lam3=list(l3), sym=sym,
                                       joint=joint_class(sym, k), truth=THEORY_CLASS[pde])
    per = lambda test: {p: sum(bool(test(r)) for r in rows.values() if r["pde"] == p) for p in PDES}
    full = lambda d: all(v == len(seeds) for v in d.values())
    V = {}
    d = per(lambda r: r["k_true"] == r["theory"])
    V["IN0"] = dict(text="the class holds the theory's number of conserved densities", met=full(d), detail=d)
    d = per(lambda r: r["count"] == r["k_true"] and (r["k_true"] == 0 or r["missing"] < MISS_OK))
    V["IN1"] = dict(text=f"refinement count = truth count, missing at it < {MISS_OK:g}", met=full(d), detail=d)
    d = per(lambda r: r["sym"] == ("exact" if r["pde"] in e81.INTEGRABLE else "approximate"))
    V["IN2"] = dict(text="A81's lam3 classified by refinement as theory says", met=full(d), detail=d)
    d = per(lambda r: r["joint"] == r["truth"])
    V["IN3"] = dict(text="joint class = theory", met=full(d), detail=d)
    d = per(lambda r: r["own_count"] == r["k_true"])
    V["own"] = dict(text="reported: D73's own count (1e-6 floor) = truth count", met=full(d), detail=d)
    for key, v in V.items():
        print(f"{key}: {'MET' if v['met'] else 'NOT MET'} ({v['detail']}) -- {v['text']}", flush=True)
    if missing_runs:
        print("missing runs:", ", ".join(missing_runs), flush=True)
    for key in sorted(rows, key=lambda x: (PDES.index(rows[x]["pde"]), rows[x]["seed"])):
        r = rows[key]
        miss = r["missing"] if r["missing"] is not None else float("nan")
        print(f"{key:>12}: count {r['count']} (own {r['own_count']}, truth {r['k_true']}), missing {miss:.1e}; "
              f"lam3 {r['lam3'][0]:.1e} -> {r['lam3'][1]:.1e} ({r['sym']}); joint {r['joint']} (theory "
              f"{r['truth']})", flush=True)
    if args.out:
        with open(args.out + ".json", "w") as fh:
            json.dump(dict(rows=rows, verdicts=V, missing_runs=missing_runs), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--pde", required=True, choices=PDES)
    p.add_argument("--seed", type=int, required=True, help="data seed 1000 + s")
    p.add_argument("--refine", type=int, default=1, help="substeps times this")
    p.add_argument("--out", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--sym-runs", required=True, help="A81 runs (base and _fine json) on the same seeds")
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
