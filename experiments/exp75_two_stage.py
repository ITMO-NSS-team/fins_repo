"""Experiment 75 -- the two-stage route to conservation laws: identify the equation, then compute its conserved densities.

Stage 1: reference weak SINDy (pde/method_wsindy.py, Messenger and Bortz 2021, as ported for exp56): library
d_x^k (u^j), j <= 4, k <= 6, and a constant, on exp73's evaluation trajectories with exp73's noise, no extra filter.
--library oracle (BO, BBM): the nonlocal operator added as Fourier-multiplier columns, so the library holds the
equation: BO's H u_xx (symbol i k |k| on u), BBM's -(1 - d_x^2)^{-1} d_x (symbol -i k / (1 + k^2) on u and u^2).
Stage 2, two readings of the identified u_t = F:
  hard  the identified equation taken as exact. Local F: Hereman's condition E(D_t rho) = 0 (jets.py), linear in F, so
        M(F) = sum_j c_j M_j over the library's terms (cached per class), plus one row for the constant part of
        D_t rho, which E does not see (only rho = u carries one, from a constant term of F; added 06.11, after the
        exp79 runs); SVD after column normalisation, null space
        below --tol x the largest singular value (exp56's reading). BO's class has the Hilbert transform, which
        Hereman's calculus lacks: with a local F the condition runs in the local class (weight 1, ranks 1-6), scored by
        the functionals' values; with the oracle library (nonlocal F) the rates of exp73's Hilbert class along F on
        exp73's random ensemble against its spread, eigenvalues below exp73.ORACLE_FLOOR (as BO's truth).
  pencil the identified F evaluated on the evaluation states as u_t, then exp73's normaliser and own count (exp73's dt
        row with the identified equation in place of the true one): the generous reading, same machinery as the
        pencil except the signal.
--op stepper: stage 1 on the rollouts (K steps from exp73's starts) of a learned KdV stepper; the audit: one-step
drift over spread of each true density along the identified equation (rate x step), along the stepper and along the
true equation.
Scoring as exp73 (missing, containment, graded coefficient errors) with one change for noisy data: missing and
containment in the D metric of the clean evaluation states (the noisy states' metric weights high-order monomials by
the noise's derivatives); the graded readout stays in the metric of the data the method reads.

Run:  python exp75_two_stage.py --pde kdv --build-cache
      python exp75_two_stage.py --pde kdv --data-seed 1007 --noise 1e-2 --out kdv_s7.json
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import bbm                                                 # noqa: E402
import conslaw as C                                        # noqa: E402
import corrupt as cr                                       # noqa: E402
import exp73_conservation as e73                           # noqa: E402
import exp73_steppers as e73s                              # noqa: E402
import jets as J                                           # noqa: E402
import method_wsindy as mw                                 # noqa: E402

POLYS, MAX_DX = (0, 1, 2, 3, 4), 6              # exp56's one library for every equation
BO_SYMBOL = (lambda kap: 1j * kap * np.abs(kap), 2)      # H u_xx in bo.py's convention
ORACLE = {"bo": ((BO_SYMBOL,), (1,)), "bbm": (((bbm.symbol, 1),), (1, 2))}   # (multipliers, powers they act on)
LOCAL_TERMS = [(0, 0)] + [(j, k) for j in POLYS if j for k in range(MAX_DX + 1)]


def cache_dir():
    return os.path.join(os.environ.get("FINS_RESULTS_DIR", "."), "hereman_cache")


# ---------------------------------------------------------------------------------------------------------------------
# stage 2, hard: Hereman's condition for a local F, linear in F

def term_expr(j, k):
    return sp.Integer(1) if j == 0 else J.dx_n(J.U[0] ** j, k)


def _image(job):
    """{monomial: coefficient} of E(D_t rho) along one library term."""
    ks, j, k = job
    e = J.euler(J.dt(J.monomial(ks), term_expr(j, k)))
    if e == 0:
        return {}
    return {m: float(c) for m, c in sp.Poly(e, *J.U).terms()}


def hereman_blocks(basis, tag, workers=2):
    """[n_terms, n_rows, p]: coefficients of E(D_t rho_i) along each term of LOCAL_TERMS (cached on disk)."""
    os.makedirs(cache_dir(), exist_ok=True)
    f = os.path.join(cache_dir(), f"hereman_{tag}.npz")
    names = np.array([str(b) for b in basis])
    if os.path.exists(f):
        z = np.load(f)
        if list(z["basis"]) == list(names) and z["M"].shape[0] == len(LOCAL_TERMS):
            return z["M"]
    jobs = [(ks, j, k) for (j, k) in LOCAL_TERMS for ks in basis]
    with Pool(workers) as pool:
        imgs = pool.map(_image, jobs, chunksize=1)
    keys = sorted({m for d in imgs for m in d})
    index = {m: r for r, m in enumerate(keys)}
    M = np.zeros((len(LOCAL_TERMS), len(keys), len(basis)))
    for n, d in enumerate(imgs):
        t, i = divmod(n, len(basis))
        for m, c in d.items():
            M[t, index[m], i] = c
    np.savez(f, M=M, basis=names)
    return M


def hereman_nullspace(Mt, coefs, tol, const_row=None):
    """Singular values (relative, ascending), right singular vectors (columns, the class's coordinates) and the count
    below tol of M(F) = sum_j c_j M_j (with const_row [p] appended: the constant part of D_t rho), columns
    normalised."""
    M = np.tensordot(coefs, Mt, axes=1)
    if const_row is not None:
        M = np.vstack([M, const_row[None, :]])
    cn = np.linalg.norm(M, axis=0)
    cn = np.where(cn > 0, cn, 1.0)
    _, s, vt = np.linalg.svd(M / cn, full_matrices=True)
    sv = np.zeros(vt.shape[0])
    sv[:len(s)] = s
    o = np.argsort(sv)
    sv = sv[o] / max(sv.max(), 1e-300)
    return sv, vt[o].T / cn[:, None], int(np.sum(sv < tol))


# ---------------------------------------------------------------------------------------------------------------------
# the identified right-hand side on periodic grids

def eval_rhs(terms, u, L, pad=4, mults=(BO_SYMBOL,)):
    """u_t = sum c d_x^k (u^j) (+ c M_mi(u^j) for multiplier terms), spectral and alias-free (zero padding);
    u [..., Nx]."""
    Nx = u.shape[-1]
    up = C.derivative_stack(u, L, 0, pad)[0]
    kap = 2 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)
    out = np.zeros_like(u)
    for j, k, mi, c in terms:
        if j == 0:
            out += c
            continue
        vh = np.fft.fft(up ** j, axis=-1) / pad
        wh = np.concatenate([vh[..., :Nx // 2], vh[..., -(Nx // 2):]], -1)
        wh[..., Nx // 2] = 0.0
        sym = mults[mi][0](kap) if mi >= 0 else (1j * kap) ** k
        out += c * np.real(np.fft.ifft(wh * sym, axis=-1))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# scoring helpers

def values_missing(Yf, Yt):
    """k_true - sum cos^2 of the principal angles between the row spaces of functional values Yf [k, S], Yt [kt, S]
    (equal to the D-metric score when both sets live in one class)."""
    if Yt.shape[0] == 0:
        return 0.0
    if Yf.shape[0] == 0:
        return float(Yt.shape[0])
    def orth(Y):
        Y = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-300)
        return C._orth(Y.T)
    A, B = orth(Yf), orth(Yt)
    if A.shape[1] == 0:
        return float(Yt.shape[0])
    s = np.clip(np.linalg.svd(A.T @ B, compute_uv=False), 0, 1)
    return float(Yt.shape[0] - np.sum(s ** 2))


def drift_ratio(d, c):
    """Per column: sum of squared drifts over sum of squared centred values."""
    return (d ** 2).sum(1) / np.maximum((c ** 2).sum(1), 1e-300)


def clean_dict(sc):
    sc = dict(sc)
    sc.pop("_W", None)
    sc.pop("_r", None)
    return sc


def scored(lam, V, k, D, Dc, cls):
    """exp73.score with the readout in the data's metric D and missing / containment in the clean metric Dc."""
    out = clean_dict(e73.score(lam, V, D, cls, k))
    sc = clean_dict(e73.score(lam, V, Dc, cls, k))
    for key in ("missing", "missing_own", "containment"):
        if key in out:
            out[key + "_data_metric"] = out[key]
            out[key] = sc[key]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="kdv", choices=list(e73.SETUPS))
    ap.add_argument("--library", default="reference", choices=["reference", "oracle"])
    ap.add_argument("--op", default="exact", choices=["exact", "stepper"])
    ap.add_argument("--seed", type=int, default=7, help="stepper seed (op stepper)")
    ap.add_argument("--data-seed", type=int, default=1007)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.library == "oracle" and args.pde not in ORACLE:
        raise SystemExit("oracle library: BO and BBM only")
    st = e73.SETUPS[args.pde]
    cargs = SimpleNamespace(weight=None, rmax=None, degree=None, order=None)
    cls = e73.make_class(args.pde, st, cargs)
    if args.pde == "bo":
        hbasis, hranks = [], []
        for R in range(1, st["rmax"] + 1):
            q = J.quotient_basis(J.monomials_of_rank(R, 1))
            hbasis += q
            hranks += [R] * len(q)
    else:
        hbasis, hranks = cls.basis, cls.ranks
    tag = f"{args.pde}_p{len(hbasis)}"
    t0 = time.time()
    Mt = hereman_blocks(hbasis, tag)
    if args.build_cache:
        print(f"[{args.pde}] Hereman blocks {Mt.shape} in {time.time() - t0:.0f} s")
        return
    t0 = time.time()
    u_clean = e73.evaluation_data(args.pde, st, args.n, args.data_seed)
    _, u = cr.corrupt(u_clean, args.noise, 1, args.data_seed, cr.EVAL)
    B, Nx, Nt = u.shape
    x = np.arange(Nx) * st["L"] / Nx
    t = np.linspace(0, st["T"], Nt)
    starts = list(range(0, Nt - args.K, args.every))
    states = np.concatenate([u[:, :, j] for j in starts])              # evaluation states (as exp73's dt row)
    info = {}
    if args.op == "stepper":
        if args.pde != "kdv":
            raise SystemExit("stepper: KdV only")
        stp = e73s.load(args.seed)
        roll = e73.stepper_images(stp, u, starts, args.K)              # [S, Nx, K + 1]
        info["rollout_error"] = e73.rollout_errors(roll, u_clean, starts, args.K)
        fit_u, fit_t = roll, t[:args.K + 1]
    else:
        fit_u, fit_t = u, t
    # stage 1
    mult, mpolys = ORACLE[args.pde] if args.library == "oracle" else ((), None)
    w = mw.WSINDy(polys=POLYS, max_dx=MAX_DX, multipliers=mult, mult_polys=mpolys)
    W, lam_w, resid = w.fit(fit_u, x, fit_t)
    terms = [(j, k, mi, float(c)) for (j, k, mi), c in zip(w.terms, W) if c != 0]
    names = " ".join(f"{c:+.6g} " + (f"d{k}(u^{j})" if mi < 0 else f"M{mi}(u^{j})") for j, k, mi, c in terms)
    t1 = time.time()
    # evaluation states: functionals of the class, spread
    c0 = cls.functionals(states)
    c0 = c0 - c0.mean(1, keepdims=True)
    D = c0 @ c0.T
    states_clean = np.concatenate([u_clean[:, :, j] for j in starts])
    cc = cls.functionals(states_clean)
    cc = cc - cc.mean(1, keepdims=True)
    Dc = cc @ cc.T
    kt = cls.Vt.shape[1]
    res = dict(pde=args.pde, op=args.op, library=args.library, seed=args.seed if args.op == "stepper" else None,
               data_seed=args.data_seed, n=args.n, noise=args.noise, tol=args.tol, k_true=kt, p=len(cls.basis),
               terms=[[j, k, mi, c] for j, k, mi, c in terms], equation=names, wsindy_lambda=float(lam_w),
               wsindy_residual=resid, wsindy={kk: float(v) for kk, v in w.info.items()}, **info)
    # stage 2, hard
    nonlocal_F = any(mi >= 0 for _, _, mi, _ in terms)
    if nonlocal_F:
        ens = e73.random_states(256, st["Nx"], st["L"], np.random.default_rng(e73.ENSEMBLE_SEED + 1))
        R_ = cls.rates(ens, eval_rhs(terms, ens, st["L"], mults=mult))
        e0 = cls.functionals(ens)
        e0 = e0 - e0.mean(1, keepdims=True)
        lam_h, V_h = C.solve(R_ @ R_.T, e0 @ e0.T)
        k_h = int(np.sum(lam_h < e73.ORACLE_FLOOR))
        hard = scored(lam_h, V_h, k_h, D, Dc, cls)
        hard.update(route="ensemble", lowest=lam_h[:kt + 4].tolist())
    else:
        coefs = np.zeros(len(LOCAL_TERMS))
        for j, k, mi, c in terms:
            coefs[LOCAL_TERMS.index((j, k))] += c
        const = np.array([coefs[LOCAL_TERMS.index((0, 0))] if tuple(b) == (0,) else 0.0 for b in hbasis])
        sv, V_h, k_h = hereman_nullspace(Mt, coefs, args.tol, const)
        if args.pde == "bo":
            yl = C.functionals(states_clean, st["L"], hbasis)
            yl = yl - yl.mean(1, keepdims=True)
            Yt = cls.Vt.T @ cc
            hard = dict(own_count=k_h, missing=values_missing(V_h[:, :kt].T @ yl, Yt),
                        missing_own=values_missing(V_h[:, :k_h].T @ yl, Yt) if k_h else float(kt))
        else:
            hard = scored(sv ** 2, V_h, k_h, D, Dc, cls)
        hard.update(route="hereman", lowest=sv[:kt + 4].tolist())
    res["hard"] = hard
    # stage 2, pencil
    ut_hat = eval_rhs(terms, states, st["L"], mults=mult or (BO_SYMBOL,))
    d = cls.rates(states, ut_hat).reshape(len(cls.basis), -1)
    lam_p, V_p = C.solve(d @ d.T, D)
    k_p, ratio = C.own_count(lam_p, cap=min(24, len(lam_p) - 1))
    pen = scored(lam_p, V_p, k_p, D, Dc, cls)
    pen.update(lowest=lam_p[:kt + 4].tolist(), ratio=ratio)
    res["pencil"] = pen
    if args.op == "stepper":
        h = st["T"] / (Nt - 1)
        I_roll = cls.functionals(np.moveaxis(roll[:, :, :2], 2, 1))              # [p, S, 2]
        Yt = cls.Vt.T @ c0
        d_st = cls.Vt.T @ (I_roll[:, :, 1] - I_roll[:, :, 0])
        d_ts = cls.Vt.T @ d * h
        ut_true = e73.equation_ut(args.pde, states, st)
        d_tr = cls.Vt.T @ cls.rates(states, ut_true).reshape(len(cls.basis), -1) * h
        I_all = cls.functionals(np.moveaxis(roll, 2, 1))
        N_r, D_r, _, _ = C.pencil_rollouts(I_all[:, :, 0], I_all[:, :, 1:])
        res["audit"] = dict(
            ranks=[float(np.dot(cls.ranks, np.abs(cls.Vt[:, j]) > 0) / max((np.abs(cls.Vt[:, j]) > 0).sum(), 1))
                   for j in range(kt)],
            one_step_stepper=drift_ratio(d_st, Yt).tolist(), one_step_two_stage=drift_ratio(d_ts, Yt).tolist(),
            one_step_true=drift_ratio(d_tr, Yt).tolist(),
            rollout_rq=[float(cls.Vt[:, j] @ N_r @ cls.Vt[:, j] / (cls.Vt[:, j] @ D_r @ cls.Vt[:, j])) for j in range(kt)])
    res["seconds"] = time.time() - t0
    res["stage2_seconds"] = time.time() - t1
    print(f"[{args.pde}, {args.op}, {args.library}] data seed {args.data_seed}, noise {args.noise:g}: u_t = {names} "
          f"(lambda {lam_w:.2e}, residual {resid:.2e})")
    if "rollout_error" in info:
        print("  rollout error relative to the data increment: "
              + ", ".join(f"{kk} step(s) {v:.3f}" for kk, v in info["rollout_error"].items()))
    print(f"  hard ({hard['route']}): count {hard['own_count']} of {kt}, missing {hard.get('missing', float('nan')):.2e}, "
          f"at the count {hard.get('missing_own', float('nan')):.2e}; lowest " + " ".join(f"{v:.1e}" for v in hard["lowest"]))
    print(f"  pencil: count {k_p} (ratio {ratio:.1e}), missing {pen.get('missing', float('nan')):.2e}, at the count "
          f"{pen.get('missing_own', float('nan')):.2e}; lowest " + " ".join(f"{v:.1e}" for v in pen["lowest"]))
    for lab, sc in (("hard", hard), ("pencil", pen)):
        for g in sc.get("graded", []):
            ce = "-" if g["coef_error"] is None else f"{g['coef_error']:.1e}"
            print(f"  {lab} rank {g['rank']:.3f} (leak {g['leak']:.1e}, coefficient error {ce})")
    if "audit" in res:
        a = res["audit"]
        print("  audit, one-step drift over spread per true density (stepper / two-stage / true): "
              + "; ".join(f"[{r:.0f}] {s1:.1e} / {s2:.1e} / {s3:.1e}" for r, s1, s2, s3 in
                          zip(a["ranks"], a["one_step_stepper"], a["one_step_two_stage"], a["one_step_true"])))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"  saved {args.out}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
