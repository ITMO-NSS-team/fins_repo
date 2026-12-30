"""Experiment 74 -- multipliers by adjoint transport, and their pairing with discovered symmetries (data-driven Noether).

Multipliers (cosym.py): Lambda = sum c_i lambda_i over the constant and the jet monomials of rank 1..R_max (w(u) = 2,
KdV), residual sum_s ||D Phi^T Lambda(Phi u_s) - Lambda(u_s)||^2 over starts u_s and one horizon of K snapshots,
normaliser sum_s ||Lambda(u_s)||^2; VJPs through the exact solver (kdv.flow, the discrete map itself) or a learned
stepper. Count: FINS's own count; readout: graded (conslaw.grade_readout). Each read multiplier: the Helmholtz defect
of its rounded form (zero iff variational) and the homotopy density, compared modulo total derivatives with the
hierarchy. Scored only against E(rho) of the equation's densities (jets).

Pairing (--pair, exact operators only): the symmetry spans of exp46 (results/jets/kdv_s{42,43,44}.npz, the three lowest
eigenvectors of its jet class, weight <= 7, through the exact operator). For each read multiplier, the share of D_x
Lambda inside a span (KdV's Hamiltonian operator D_x maps multipliers to symmetries). Then, without D_x given: the
operators B = sum beta_m c_m(u) D^j of weight w (coefficients c_m jet monomials of rank w - j) with B Lambda inside the
symmetry span for every read multiplier whose image stays in exp46's class; their pencil (residual outside the span /
size of the image) is solved like every other. Expected: w = 1 gives D_x, w = 3 Magri's D^3 + 4 u D + 2 u_x.

Run:  python exp74_multipliers.py --op exact --data-seed 1007 --pair --out mult_exact_s7.json
"""

import argparse
import itertools
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import cosym as CS                                         # noqa: E402
import exp73_steppers as e73s                              # noqa: E402
import jets as J                                           # noqa: E402
import kdv                                                 # noqa: E402

U = J.U
F_KDV = sp.expand(-6 * U[0] * U[1] - U[3])
T, NT, PER = 0.05, 128, 20
EXP46 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "jets")
NJ46 = 6
MONS46 = sorted([e for e in itertools.product(range(4), repeat=NJ46) if sum(ek * (2 + k) for k, ek in enumerate(e)) <= 7],
                key=lambda e: (sum(ek * (2 + k) for k, ek in enumerate(e)), e[::-1]))


def truth(basis, rmax):
    """E(rho) of the KdV densities of rank 2..rmax + 2, as columns over the multiplier basis."""
    cols = []
    for R in range(2, rmax + 3):
        qb = J.quotient_basis(J.monomials_of_rank(R, 2))
        for c in J.conserved_in(qb, F_KDV):
            lam = J.euler(J.expr_of(c, qb))
            v = np.zeros(len(basis))
            for i, ks in enumerate(basis):
                v[i] = float(lam) if (ks == () and lam.is_number) else (
                    float(sp.Poly(lam, *U).coeff_monomial(J.monomial(ks))) if ks and not lam.is_number else 0.0)
            cols.append(v)
    return np.stack(cols, 1)


def to_exp46(Q, sigma, k0):
    """Coefficients of a characteristic in exp46's scaled monomials (S_k = u_kx / (sigma k0^k)); share outside."""
    Q = sp.expand(Q)
    v = np.zeros(len(MONS46))
    if Q == 0:
        return v, 0.0
    out = tot = 0.0
    for mon, c in sp.Poly(Q, *U).terms():
        c = float(c)
        tot += c * c
        head = tuple(mon[:NJ46])
        if not any(mon[NJ46:]) and head in MONS46:
            v[MONS46.index(head)] = c * np.prod([(sigma * k0 ** k) ** ek for k, ek in enumerate(head)])
        else:
            out += c * c
    return v, out / tot


def outside(V, Sb, G):
    """Component of the columns of V outside span(Sb), metric G."""
    return V - Sb @ np.linalg.solve(Sb.T @ G @ Sb, Sb.T @ G @ V)


def pairing(lams, seed):
    z = np.load(os.path.join(EXP46, f"kdv_s{seed}.npz"))
    Sb, G, sigma, k0 = z["C"][:, :3], z["D"], float(z["sigma"]), float(z["k0"])
    out = {"exp46_seed": seed, "noether": [], "operators": []}
    for R, lam in lams:
        v, off = to_exp46(J.dx(lam), sigma, k0)
        if J.dx(lam) == 0:
            out["noether"].append(dict(rank=R, image="0", share=None))
            continue
        if off > 1e-12:
            out["noether"].append(dict(rank=R, image="outside exp46's class", outside_class=off, share=None))
            continue
        r = outside(v[:, None], Sb, G)[:, 0]
        out["noether"].append(dict(rank=R, image=J.pretty(J.dx(lam)), outside_class=off,
                                   share=float(1 - (r @ G @ r) / (v @ G @ v))))
    for w in (1, 3):
        ops = [(j, ks) for j in range(w + 1) for ks in ([()] if w == j else J.monomials_of_rank(w - j, 2))]
        imgs = []
        for R, lam in lams:
            if R + w <= 7:
                imgs.append(np.stack([to_exp46(sp.expand((J.monomial(ks) if ks else 1) * J.dx_n(lam, j)), sigma, k0)[0]
                                      for j, ks in ops], 1))
        Nb = sum(outside(I, Sb, G).T @ G @ outside(I, Sb, G) for I in imgs)
        Db = sum(I.T @ G @ I for I in imgs)
        lb, Vb = C.solve(Nb, Db)
        best = Vb[:, 0] / Vb[np.argmax(np.abs(Vb[:, 0])), 0]
        names = [(J.pretty(J.monomial(ks)) + " " if ks else "") + (f"D^{j}" if j else "1") for j, ks in ops]
        out["operators"].append(dict(weight=w, n_ops=len(ops), n_multipliers=len(imgs), lam=lb[:3].tolist(),
                                     operator=" ".join(f"{b:+.6g} {n}" for b, n in zip(best, names)
                                                       if abs(b) > 1e-6)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", default="exact", choices=["exact", "stepper"])
    ap.add_argument("--seed", type=int, default=7, help="stepper seed (op stepper)")
    ap.add_argument("--data-seed", type=int, default=1007)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--K", type=int, default=16, help="horizon in snapshots")
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--rmax", type=int, default=8, help="highest multiplier rank (densities to rmax + 2)")
    ap.add_argument("--pair", action="store_true", help="pair with exp46's symmetry spans (seeds 42-44)")
    ap.add_argument("--stepper-tag", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    basis, ranks = CS.multiplier_basis(args.rmax, 2)
    Vt = truth(basis, args.rmax)
    x = kdv.grid()
    u = kdv.solve(kdv.initial("humps", args.n, x, np.random.default_rng(args.data_seed)), T, NT, PER)
    starts = list(range(0, NT - args.K, args.every))
    U0 = np.concatenate([u[:, :, j] for j in starts])
    if args.op == "exact":
        h = T / ((NT - 1) * PER)

        def fmap(v):
            return kdv.flow(v, h, args.K * PER)
    else:
        stp = e73s.load(args.seed, args.stepper_tag)

        def fmap(v):
            s = v[:, None]
            for _ in range(args.K):
                s = stp(s)
            return s[:, 0]
    A, L0 = CS.adjoint_blocks(fmap, U0, kdv.L, basis)
    N, D = A @ A.T, L0 @ L0.T
    lam, V = C.solve(N, D)
    k, ratio = C.own_count(lam, cap=min(16, len(lam) - 1))
    res = dict(op=args.op, seed=args.seed if args.op == "stepper" else None, data_seed=args.data_seed, n=args.n,
               K=args.K, every=args.every, rmax=args.rmax, p=len(basis), k_true=int(Vt.shape[1]),
               lam=lam[:20].tolist(), own_count=k, ratio=ratio,
               missing=C.missing(V[:, :Vt.shape[1]], Vt, D)[0], missing_own=C.missing(V[:, :k], Vt, D)[0])
    r, W, inv = C.grade_readout(V[:, :k], ranks, D)
    lams, read = [], []
    for j in range(k):
        R = int(round(r[j]))
        sel = [i for i in range(len(basis)) if ranks[i] == R]
        c = W[sel, j] / W[sel, j][np.argmax(np.abs(W[sel, j]))]
        lamj = sp.expand(sum(sp.Float(ci, 15) * (J.monomial(basis[i]) if basis[i] else 1) for ci, i in zip(c, sel)))
        lams.append((R, lamj))
        entry = dict(rank=float(r[j]), multiplier=J.pretty(lamj))
        tj = [t for t in range(Vt.shape[1]) if np.linalg.norm(np.delete(Vt[:, t], sel)) < 1e-9 * np.linalg.norm(Vt[:, t])]
        if tj:
            tv = Vt[sel, tj[0]] / Vt[sel, tj[0]][np.argmax(np.abs(W[sel, j]))]
            entry["coef_error"] = float(np.linalg.norm(c - tv) / np.linalg.norm(tv))
        if not lamj.is_number:
            # Helmholtz test via the homotopy formula: Lambda is variational iff E(int_0^1 u Lambda(s u) ds) = Lambda
            rho = CS.homotopy_density(lamj)
            diff = sp.expand(J.euler(rho) - lamj)
            size = float(sum(abs(float(cc)) for cc in sp.Poly(lamj, *U).coeffs()))
            entry["density"] = J.pretty(rho)
            entry["helmholtz_rel"] = (float(sum(abs(float(cc)) for cc in sp.Poly(diff, *U).coeffs())) / size
                                      if diff != 0 else 0.0)
        read.append(entry)
    res["graded"] = read
    if args.op == "stepper":
        with torch.no_grad():
            tgt = np.concatenate([u[:, :, j + args.K] for j in starts])
            pred = fmap(torch.tensor(U0)).numpy()
        res["rollout_error"] = float(np.linalg.norm(pred - tgt) / np.linalg.norm(tgt - U0))
    if args.pair:
        res["pairing"] = [pairing(lams, s) for s in (42, 43, 44)]
    res["seconds"] = time.time() - t0
    print(f"[multipliers, {args.op}] data seed {args.data_seed}, n {args.n}, horizon {args.K}, class {len(basis)}, "
          f"{Vt.shape[1]} true")
    if "rollout_error" in res:
        print(f"  rollout error over the horizon relative to the data increment: {res['rollout_error']:.3f}")
    print("  lowest eigenvalues: " + " ".join(f"{v:.1e}" for v in lam[:Vt.shape[1] + 3]))
    print(f"  own count {k} (ratio {ratio:.1e}); missing ({Vt.shape[1]}) {res['missing']:.2e}")
    for e in read:
        print(f"  rank {e['rank']:.3f}: {e['multiplier']}" + (f"  (coef error {e['coef_error']:.1e}" if "coef_error" in e else "  (")
              + (f", Helmholtz defect {e['helmholtz_rel']:.1e})" if "density" in e else ")"))
    for p in res.get("pairing", []):
        print(f"  exp46 seed {p['exp46_seed']}: D_x Lambda shares " + ", ".join(
            (e["image"] if e["share"] is None else f"{e['share']:.6f}") for e in p["noether"]))
        for o in p["operators"]:
            nxt = f", next {o['lam'][1]:.1e}" if len(o["lam"]) > 1 else " (one operator monomial)"
            print(f"    weight {o['weight']}: lowest {o['lam'][0]:.1e}{nxt}: {o['operator']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        np.savez(os.path.splitext(args.out)[0] + ".npz", N=N, D=D, lam=lam, V=V[:, :min(len(lam), 30)], Vt=Vt)
        print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
