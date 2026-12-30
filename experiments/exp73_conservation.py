"""Experiment 73 -- conserved densities from a solution operator, without the equation and without time derivatives.

Class: densities modulo total derivatives. Local equations (KdV, KS, Burgers): jet monomials, symbolic quotient
(jets.quotient_basis); Benjamin-Ono: monomials in u_k and h_k = d_x^k H u with at most one h factor, quotient read from
autograd gradients (nljets.quotient_basis). Graded (KdV, BO): every Hereman rank 1..R_max with w(u) = --weight,
w(d_x) = 1; from a scaling generator x d_x + a t d_t + (1 - a) u d_u (exponent_readout.py) the weight is w(u) = a - 1,
so FINS's readouts a-hat = 3.01 (KdV) and 2.00 (BO) in results/exponent give 2 and 1. Ungraded (KS, Burgers, BBM: no
scaling): degree <= --degree, derivative order <= --order; BBM's class is local although its explicit form
u_t = -(1 - d_x^2)^{-1} d_x (u + u^2 / 2) is not (OracleLocalClass).
Operators (--op): exact -- the data's own later snapshots (kdv.py, bo.py, ks.py, bbm.py); stepper -- K rollout steps of
a learned FNO stepper (exp73_steppers.py) from the data's snapshots.
Methods (--method):
  fins  the pencil of conslaw.py on the increments I(Phi_k u_s) - I(u_s), k = 1..K, normalised by the spread of I over
        the start states; count: FINS's own count (largest ratio above the 1e-6 floor);
  dt    the null space of the functionals' time derivatives dI_i/dt with the same normaliser: the linear-dictionary
        null space of Kaiser, Kutz, Brunton (CDC 2018) carried to PDE functionals, with u_t from fourth-order
        differences of the snapshots (--ut fd, equation-free) or from the equation (--ut equation: an oracle row,
        Hereman's conservation condition evaluated on the data);
  sid   SID (Liu, Sturm, Bharadwaj, Silva, Tegmark, PRE 109, L023301, 2024; github.com/KindXiaoming/SID, model.py
        find_cq): SVD of the rate matrix [states x densities] (columns divided by each functional's spread, since the
        densities' scales differ by orders), conserved = singular values s / sum(s) < tol_cq = 1e-4 (their default),
        u_t as for dt; their L1 rotation changes only the basis of the span and is not applied;
  zhan  Zhan, Elben, Huang, Tong (PRX Quantum 5, 010350, 2024): no u_t; the functionals over every snapshot, scaled by
        their spread, minus each trajectory's time mean, SVD; conserved = rms singular values below epsilon = 0.02
        (their XXZ value); no normaliser beyond the scaling, unlike the pencil's D;
  lead  Tang, Taylor, Chen, Adcock (Proc. R. Soc. A 481, 20240904, 2025; PySR-CQ is not released): per rank, the
        Miura-form leading term u^m (m w(u) = rank) fixed and the rest of the rank's class fitted to the drift between
        snapshot pairs (their eq. 2.5) by least squares -- the optimum their symbolic search can reach in this class;
        a rank counts when the rms drift over the rms of the leading functional is below 1e-3 (graded classes only).
Readouts: the spectrum, the own count, the graded readout (conslaw.grade_readout); with --fluxes R the flux of every
read density of rank <= R from the data in weak form (conslaw.weak_flux: test functions psi(t) e^{ikx}, no u_t, no
rho_t), candidates every jet monomial of rank R + w(u). Scoring only: the equation's
densities -- symbolic (jets.conserved_in) for local equations, for BO and BBM the null space of the equation's rates on
a fixed ensemble of random states (round-off floor) -- missing dimensions in the D metric of the evaluation states, each
true density's containment, and the coefficient error of the graded readout per rank.

Data: KdV 'humps' (kdv.py) on the stepper's grid (128 x 128 over T = 0.05); BO one to three periodised Lorentzian
humps (bo.initial 'broad') on a zero or uniform [-0.5, 0.5] background, 128 x 128 over T = 1 (over bo.T = 0.2 the
non-conserved functionals move too little for the count); KS states on the
attractor, half on a constant background (ks.training_initial 'mixed': with zero-mean data int u has no spread);
Burgers random waves on a background (kdv.py, nu = 0.05); BBM one to three periodised sech^2 humps on a zero or
uniform [-0.5, 0.5] background (bbm.initial 'humps'), 128 x 128 over T = 20. Windows: K snapshots every `every`
(frozen: 64, 32). Noise: corrupt.py (EVAL draws) on the snapshots the method reads. --denoise: the snapshots low-passed
at their own noise plateau (conslaw.noise_lowpass: modes from the first wavenumber whose power is below
--lowpass-factor times the plateau, default 10; --raised: each trajectory's cut raised to its own such point,
conslaw.noise_lowpass_raised, exp83; with --own-plateau against each trajectory's own plateau, exp84) and, for the
exact-flow pencil, lag-K minus lag-1 increment Grams
(conslaw.pencil_lagdiff: white noise adds the same covariance at every lag), eigenvalues ordered by modulus;
--no-lowpass / --no-lagdiff drop one of the two (ablation, exp76). --weak W (exact fins): the weak-form pencil
(conslaw.pencil_weak: test functions (1 - s^2)^p in time on windows of W snapshots, p = --weak-p) in place of the
increments, with the white-noise share subtracted (lag-1 estimate) unless --no-lagdiff; with --denoise also the
low-pass (exp77). --auto-denoise sets --denoise
from the data's noise floor (conslaw.noise_detected) and drops --weak on clean data; --save-series keeps the functional
series in the npz for the noise-aware count (exp78), and with --shallow-factor also the series at a shallower cut (I2,
the two-cut count of exp80).

Run:  python exp73_conservation.py --pde kdv --op exact --data-seed 1007 --out kdv_exact_s7.json
"""

import argparse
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
import bbm                                                 # noqa: E402
import bo                                                  # noqa: E402
import conslaw as C                                        # noqa: E402
import corrupt as cr                                       # noqa: E402
import exp31_polynomial_discovery as e31                   # noqa: E402
import exp73_steppers as e73s                              # noqa: E402
import jets as J                                           # noqa: E402
import kdv                                                 # noqa: E402
import ks                                                  # noqa: E402
import nljets as NL                                        # noqa: E402

U = J.U
SETUPS = {
    "kdv": dict(L=kdv.L, Nx=128, T=0.05, Nt=128, per_save=20, F=-6 * U[0] * U[1] - U[3], weight=2, rmax=14),
    "bo": dict(L=bo.L, Nx=128, T=1.0, Nt=128, per_save=100, weight=1, rmax=6),
    "burgers": dict(L=kdv.L, Nx=128, T=1.0, Nt=101, per_save=50, F=sp.Rational(1, 20) * U[2] - U[0] * U[1],
                    weight=0, degree=4, order=2),
    "ks": dict(L=ks.L, Nx=128, T=ks.T, Nt=101, per_save=16, F=-U[0] * U[1] - U[2] - U[4], weight=0, degree=4,
               order=2),
    "bbm": dict(L=bbm.L, Nx=128, T=bbm.T, Nt=128, per_save=bbm.PER_SAVE, F=None, weight=0, degree=3, order=2),
}
ENSEMBLE_SEED = 20261105        # random states of the numerical quotient and of BO's oracle truth (not data)
ORACLE_FLOOR = 1e-10            # BO's truth: oracle eigenvalues below this (round-off is ~1e-12)


class LocalClass:
    """Jet monomials modulo total derivatives; symbolic truth."""

    def __init__(self, st, args):
        weight = args.weight if args.weight is not None else st["weight"]
        F = sp.expand(st["F"])
        self.L = st["L"]
        if weight:
            basis, ranks, cols = [], [], []
            for R in range(1, (args.rmax or st["rmax"]) + 1):
                qb = J.quotient_basis(J.monomials_of_rank(R, weight))
                cols += [(len(basis), [float(ci) for ci in c]) for c in J.conserved_in(qb, F)]
                basis += qb
                ranks += [R] * len(qb)
        else:
            basis = J.quotient_basis(J.monomials_bounded(args.degree or st["degree"], args.order or st["order"]))
            ranks = None
            cols = [(0, [float(ci) for ci in c]) for c in J.conserved_in(basis, F)]
        self.basis, self.ranks = basis, ranks
        self.Vt = np.zeros((len(basis), len(cols)))
        for j, (off, c) in enumerate(cols):
            self.Vt[off:off + len(c), j] = c
        self.names = [J.pretty(J.monomial(b)) for b in basis]
        self.order_key = [(b[-1], len(b)) for b in basis]

    def is_power(self, i, m):
        """Basis element i is u^m."""
        return all(k == 0 for k in self.basis[i]) and len(self.basis[i]) == m

    def functionals(self, u):
        return C.functionals(u, self.L, self.basis)

    def rates(self, u, ut):
        return C.functional_rates(u, ut, self.L, self.basis)


class OracleLocalClass(LocalClass):
    """Jet monomials modulo total derivatives with an oracle truth: the null space of the functionals' exact rates
    along the equation on random states (for a right-hand side that is nonlocal in explicit form, BBM)."""

    def __init__(self, st, args, rhs):
        self.L = st["L"]
        self.basis = J.quotient_basis(J.monomials_bounded(args.degree or st["degree"], args.order or st["order"]))
        self.ranks = None
        self.names = [J.pretty(J.monomial(b)) for b in self.basis]
        self.order_key = [(b[-1], len(b)) for b in self.basis]
        fresh = random_states(256, st["Nx"], self.L, np.random.default_rng(ENSEMBLE_SEED + 1))
        R_ = self.rates(fresh, rhs(fresh))
        c0 = self.functionals(fresh)
        c0 = c0 - c0.mean(1, keepdims=True)
        lam, V = C.solve(R_ @ R_.T, c0 @ c0.T)
        kt = int(np.sum(lam < ORACLE_FLOOR))
        self.Vt = V[:, :kt]
        self.oracle_lam = lam[:kt + 2].tolist()


def make_class(pde, st, args):
    if pde == "bo":
        return HilbertClass(st, args)
    if pde == "bbm":
        return OracleLocalClass(st, args, bbm.rhs)
    return LocalClass(st, args)


class HilbertClass:
    """Monomials in u_k, H u_k (at most one H factor) modulo total derivatives and H's identities; oracle truth."""

    def __init__(self, st, args):
        self.L, Nx = st["L"], st["Nx"]
        ens = random_states(64, Nx, self.L, np.random.default_rng(ENSEMBLE_SEED))
        basis, ranks = [], []
        for R in range(1, (args.rmax or st["rmax"]) + 1):
            q = NL.quotient_basis(NL.monomials_of_rank(R, args.weight or st["weight"], max_h=1), ens, self.L)
            basis += q
            ranks += [R] * len(q)
        self.basis, self.ranks = basis, ranks
        self.ev = NL.Evaluator(basis, self.L, Nx)
        self.names = [NL.name(b) for b in basis]
        self.order_key = [(max(k for _, k in b), len(b)) for b in basis]
        fresh = random_states(256, Nx, self.L, np.random.default_rng(ENSEMBLE_SEED + 1))
        R_ = self.ev.rates(fresh, bo_rhs(fresh))
        c0 = self.ev.numpy_functionals(fresh)
        c0 = c0 - c0.mean(1, keepdims=True)
        lam, V = C.solve(R_ @ R_.T, c0 @ c0.T)
        kt = int(np.sum(lam < ORACLE_FLOOR))
        # homogeneous truth vectors: the oracle's null space split by rank, as the method's readout
        self.Vt = C.grade_readout(V[:, :kt], ranks, c0 @ c0.T)[1] if kt else V[:, :0]
        self.oracle_lam = lam[:kt + 2].tolist()

    def is_power(self, i, m):
        """Basis element i is u^m."""
        return all(t == "u" and k == 0 for t, k in self.basis[i]) and len(self.basis[i]) == m

    def functionals(self, u):
        return self.ev.numpy_functionals(u)

    def rates(self, u, ut):
        lead = u.shape[:-1]
        r = self.ev.rates(u.reshape(-1, u.shape[-1]), ut.reshape(-1, ut.shape[-1]))
        return r.reshape((len(self.basis),) + lead)


def random_states(n, Nx, L, rng, modes=12):
    """Band-limited random fields with a background: the ensemble for quotients and oracle truths."""
    x = np.arange(Nx) * L / Nx
    u = np.zeros((n, Nx))
    for r in range(n):
        u[r] = rng.uniform(-1, 1)
        for m in range(1, modes + 1):
            u[r] += rng.standard_normal() * np.exp(-m / 4) * np.cos(2 * np.pi * m * x / L + rng.uniform(0, 2 * np.pi))
    return u


def bo_rhs(u):
    """Benjamin-Ono u_t = H u_xx - u u_x (bo.py's symbol i k |k|), spectral; u [..., Nx] on [0, 2 pi)."""
    k = np.fft.fftfreq(u.shape[-1], d=1.0 / u.shape[-1])
    v = np.fft.fft(u, axis=-1)
    return np.real(np.fft.ifft(1j * k * np.abs(k) * v, axis=-1)) - u * np.real(np.fft.ifft(1j * k * v, axis=-1))


def ks_rhs(u, L):
    """KS u_t = -u u_x - u_xx - u_xxxx, spectral; u [..., Nx]."""
    k = 2 * np.pi * np.fft.fftfreq(u.shape[-1], d=L / u.shape[-1])
    v = np.fft.fft(u, axis=-1)
    return np.real(np.fft.ifft((k ** 2 - k ** 4) * v, axis=-1)) - u * np.real(np.fft.ifft(1j * k * v, axis=-1))


def equation_ut(pde, u, st):
    """u [..., Nx] -> u_t of the equation (oracle rows only)."""
    if pde == "bo":
        return bo_rhs(u)
    if pde == "ks":
        return ks_rhs(u, st["L"])
    if pde == "bbm":
        return bbm.rhs(u)
    return kdv.rhs(u, pde)


def evaluation_data(pde, st, n, dseed):
    x = np.arange(st["Nx"]) * st["L"] / st["Nx"]
    rng = np.random.default_rng(dseed)
    if pde == "ks":
        return ks.solve(ks.training_initial(n, x, rng, "mixed"), st["T"], st["Nt"], st["per_save"])
    if pde == "bbm":
        return bbm.solve(bbm.initial("humps", n, x, rng), st["T"], st["Nt"], st["per_save"])
    if pde == "bo":
        u0 = bo.initial("broad", n, x, rng)
        u0 += np.where(rng.random(n) < 0.5, 0.0, rng.uniform(-0.5, 0.5, n))[:, None]
        return bo.solve(u0, st["T"], st["Nt"], st["per_save"])
    return kdv.solve(kdv.initial("humps" if pde == "kdv" else "waves", n, x, rng), st["T"], st["Nt"],
                     st["per_save"], pde=pde)


def stepper_images(stp, u, starts, K):
    """Rollouts [B * len(starts), Nx, K + 1] of the stepper from the snapshots at the starts (index 0: the start)."""
    s = torch.tensor(np.concatenate([u[:, :, j] for j in starts]))[:, None]
    out = [s[:, 0].numpy()]
    with torch.no_grad():
        for _ in range(K):
            s = stp(s)
            out.append(s[:, 0].numpy())
    return np.stack(out, -1)


def rollout_errors(roll, u, starts, K):
    """Relative error of the rollout after 1 and K steps against the data increment (ground-truth free)."""
    tgt = np.concatenate([u[:, :, j:j + K + 1] for j in starts])
    return {k: float(np.linalg.norm(roll[:, :, k] - tgt[:, :, k]) / np.linalg.norm(tgt[:, :, k] - tgt[:, :, 0]))
            for k in (1, K)}


def sid_count(R, spread, tol=1e-4):
    """SID's null space of the rate matrix: (normalised singular values ascending, right singular vectors as columns
    in the original coordinates, count)."""
    _, s, vt = np.linalg.svd((R / spread[:, None]).T, full_matrices=False)
    sn = s / s.sum()
    o = np.argsort(sn)
    V = (vt[o].T) / spread[:, None]
    return sn[o], V, int(np.sum(sn < tol))


def zhan_count(I, spread, eps=0.02):
    """Zhan et al.: SVD of the time-centred, spread-scaled functionals over every snapshot: (rms singular values
    ascending, vectors, count below eps)."""
    X = I / spread[:, None, None]
    W = (X - X.mean(2, keepdims=True)).reshape(I.shape[0], -1)
    _, s, vt = np.linalg.svd(W.T, full_matrices=False)
    s = s / np.sqrt(W.shape[1])
    o = np.argsort(s)
    return s[o], (vt[o].T) / spread[:, None], int(np.sum(s < eps))


def lead_fit(dI, I0, cls, wu, floor=1e-3):
    """Tang et al. in the linear class: per rank, coefficient of u^m fixed to 1, the rest by least squares of the
    increments dI [p, n]; relative drift = rms drift of the fitted functional over rms of the leading functional's
    values I0 [p, S] (their eq. 2.5 normalises by int |F|, F the leading term). Returns ({rank: relative drift},
    densities as columns for the ranks under the floor)."""
    drifts, cols = {}, []
    ranks = np.array(cls.ranks)
    for R in sorted(set(cls.ranks)):
        sel = np.where(ranks == R)[0]
        m = R / wu
        lead = [i for i in sel if cls.is_power(i, m)]
        if not lead:
            continue
        rest = [i for i in sel if i != lead[0]]
        a = dI[lead[0]]
        c = np.linalg.lstsq(dI[rest].T, -a, rcond=None)[0] if rest else np.zeros(0)
        drift = float(np.sqrt(np.mean((a + dI[rest].T @ c) ** 2)) / np.sqrt(np.mean(I0[lead[0]] ** 2)))
        drifts[R] = drift
        if drift < floor:
            v = np.zeros(len(cls.ranks))
            v[lead[0]] = 1.0
            v[rest] = c
            cols.append(v)
    return drifts, (np.stack(cols, 1) if cols else np.zeros((len(cls.ranks), 0)))


def score(lam, V, D, cls, k):
    Vt, ranks = cls.Vt, cls.ranks
    out = {"own_count": k}
    if Vt.shape[1]:
        out["missing"] = C.missing(V[:, :Vt.shape[1]], Vt, D)[0]
        out["missing_own"] = C.missing(V[:, :k], Vt, D)[0] if k else float(Vt.shape[1])
        out["containment"] = [C.containment(V[:, :Vt.shape[1]], Vt[:, j], D) for j in range(Vt.shape[1])]
    if ranks is not None and k:
        r, W, res = C.grade_readout(V[:, :k], ranks, D)
        scale = np.sqrt(np.clip(np.diag(D), 1e-300, None))
        read = []
        for j in range(k):
            R = int(round(r[j]))
            sel = [i for i in range(len(ranks)) if ranks[i] == R]
            c = W[:, j]
            leak = float(np.linalg.norm(np.delete(c * scale, sel)) / np.linalg.norm(c * scale))
            entry = dict(rank=float(r[j]), invariance=float(res[j]), leak=leak, coef_error=None, density="")
            if sel:
                lead = max(range(len(sel)), key=lambda t: cls.order_key[sel[t]])
                cs = c[sel] / c[sel][lead]
                entry["density"] = " ".join(f"{ci:+.6g} {cls.names[i]}" for ci, i in zip(cs, sel)
                                            if abs(ci) > 1e-6 * np.abs(cs).max())
                tj = [t for t in range(Vt.shape[1]) if np.abs(Vt[sel, t]).max() > 1e-8 * np.abs(Vt[:, t]).max()
                      and np.linalg.norm(np.delete(Vt[:, t], sel)) < 1e-6 * np.linalg.norm(Vt[:, t])]
                if tj and abs(Vt[sel, tj[0]][lead]) > 0:
                    tv = Vt[sel, tj[0]] / Vt[sel, tj[0]][lead]
                    entry["coef_error"] = float(np.linalg.norm(cs - tv) / np.linalg.norm(tv))
            read.append(entry)
        out["graded"] = read
        out["_W"], out["_r"] = W, r
    return out


def flux_readout(cls, u, st, graded, W, r, rmax, weight, M=8, width=65, stride=16):
    """Weak-form fluxes of every read density of rank <= rmax (conslaw.weak_flux): candidates every jet monomial of
    rank R + w(u) (the rank of d_t rho minus that of d_x, w(d_t) = w(u) + 1 for KdV and BO). Scoring only: a read
    density matched to a hierarchy density is compared with that density's symbolic flux, scaled as the read one."""
    B, Nx, Nt = u.shape
    flat = np.moveaxis(u, 2, 1).reshape(-1, Nx)
    ts = np.linspace(0, st["T"], Nt)
    modes = C.density_modes(C.local_fields(cls.basis, st["L"]), flat, st["L"], M)
    F = sp.expand(st["F"])
    out = []
    for j, g in enumerate(graded):
        R = int(round(r[j]))
        if R > rmax or abs(r[j] - R) > 0.25:
            continue
        sel = [i for i in range(len(cls.basis)) if cls.ranks[i] == R]
        if not sel:
            continue
        cands = J.monomials_of_rank(R + weight, weight)
        rho_m = np.einsum("p,psm->sm", W[:, j], modes).reshape(B, Nt, M)
        fl_m = C.density_modes(C.local_fields(cands, st["L"]), flat, st["L"], M).reshape(len(cands), B, Nt, M)
        b, rel, _ = C.weak_flux(rho_m, fl_m, ts, st["L"], width=width, stride=stride, p=8)
        lead = max(range(len(sel)), key=lambda q: cls.order_key[sel[q]])
        nb = b / W[sel[lead], j]
        entry = dict(rank=R, n_candidates=len(cands), weak_residual=rel, coef_error=None,
                     flux=" ".join(f"{bi:+.6g} {J.pretty(J.monomial(ks))}" for bi, ks in zip(nb, cands)
                                   if abs(bi) > 1e-6 * np.abs(nb).max()))
        t = [t for t in range(cls.Vt.shape[1]) if np.linalg.norm(np.delete(cls.Vt[:, t], sel)) < 1e-9
             * np.linalg.norm(cls.Vt[:, t])]
        if t and g["coef_error"] is not None:
            rho_true = sp.expand(sum(sp.nsimplify(cls.Vt[i, t[0]]) * J.monomial(cls.basis[i]) for i in sel))
            scale = W[sel[lead], j] / cls.Vt[sel[lead], t[0]]
            jt = sp.Poly(J.flux(rho_true, F, cands), *U)
            bt = scale * np.array([float(jt.coeff_monomial(J.monomial(ks))) for ks in cands])
            entry["coef_error"] = float(np.linalg.norm(b - bt) / np.linalg.norm(bt))
        out.append(entry)
    return out


def lowpass(u, factor, raised, own=False):
    """Low-pass at `factor` x the noise plateau: global cut, or per-trajectory raised cuts (number raised; None)."""
    if not raised:
        return C.noise_lowpass(u, factor) + (None,)
    v, kc, kcb = C.noise_lowpass_raised(u, factor, own)
    return v, kc, None if kcb is None else int((kcb > kc).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", default="kdv", choices=list(SETUPS))
    ap.add_argument("--op", default="exact", choices=["exact", "stepper"])
    ap.add_argument("--method", default="fins", choices=["fins", "dt", "sid", "zhan", "lead"])
    ap.add_argument("--ut", default="fd", choices=["fd", "equation"], help="dt method: u_t of the data or the oracle")
    ap.add_argument("--seed", type=int, default=7, help="stepper seed (op stepper)")
    ap.add_argument("--data-seed", type=int, default=1007)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--weight", type=float, default=None, help="w(u) of the grading (0: ungraded class)")
    ap.add_argument("--rmax", type=int, default=None)
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--order", type=int, default=None)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--denoise", action="store_true",
                    help="low-pass at the data's noise plateau (conslaw.noise_lowpass); exact fins: lag-difference pencil")
    ap.add_argument("--no-lowpass", action="store_true", help="with --denoise: the lag-difference pencil only")
    ap.add_argument("--lowpass-factor", type=float, default=10.0,
                    help="with --denoise: cut from the first wavenumber whose power is below this factor x the plateau")
    ap.add_argument("--shallow-factor", type=float, default=0.0,
                    help="with --denoise --save-series: also save the series at this factor's cut (I2, two-cut count)")
    ap.add_argument("--raised", action="store_true",
                    help="with --denoise: per-trajectory raised cuts at both factors (conslaw.noise_lowpass_raised)")
    ap.add_argument("--own-plateau", action="store_true",
                    help="with --raised: each trajectory's own noise plateau in its threshold (exp84)")
    ap.add_argument("--no-lagdiff", action="store_true", help="with --denoise: the low-pass only")
    ap.add_argument("--weak", type=int, default=0, help="exact fins: weak-form pencil on windows of this many snapshots")
    ap.add_argument("--weak-p", type=int, default=1, help="order p of the test function (1 - s^2)^p")
    ap.add_argument("--auto-denoise", action="store_true",
                    help="decide --denoise from the data's noise floor (conslaw.noise_detected); no --weak on clean data")
    ap.add_argument("--save-series", action="store_true", help="exact fins: also save the functional series I in the npz")
    ap.add_argument("--fluxes", type=int, default=0, help="weak-form fluxes of the read densities up to this rank")
    ap.add_argument("--stepper-tag", default="")
    ap.add_argument("--out", default=None, help="json summary (npz with the same stem: pencil and eigenvectors)")
    args = ap.parse_args()
    st = SETUPS[args.pde]
    t0 = time.time()
    cls = make_class(args.pde, st, args)
    p = len(cls.basis)
    u_clean = evaluation_data(args.pde, st, args.n, args.data_seed)
    _, u = cr.corrupt(u_clean, args.noise, 1, args.data_seed, cr.EVAL)
    info = {}
    Iser = I2 = None
    if args.auto_denoise:
        args.denoise, info["plateau_ratio"] = C.noise_detected(u)
        info["noise_detected"] = args.denoise
        if not args.denoise:
            args.weak = 0
    weak = bool(args.weak) and args.op == "exact" and args.method == "fins"
    lag = (args.denoise or weak) and not args.no_lagdiff and args.op == "exact" and args.method == "fins"
    if args.denoise and not args.no_lowpass:
        if args.shallow_factor and args.save_series:
            u2, info["lowpass_k2"], info["raised_n2"] = lowpass(u, args.shallow_factor, args.raised, args.own_plateau)
            I2 = cls.functionals(np.moveaxis(u2, 2, 1))
        u, info["lowpass_k"], info["raised_n"] = lowpass(u, args.lowpass_factor, args.raised, args.own_plateau)
    Nt = u.shape[2]
    ts = np.tile(np.linspace(0, st["T"], Nt), (u.shape[0], 1))
    starts = list(range(0, Nt - args.K, args.every))
    baseline = None
    if args.method in ("dt", "sid"):
        ut = (np.moveaxis(equation_ut(args.pde, np.moveaxis(u, 2, 1), st), 1, 2) if args.ut == "equation"
              else e31.time_derivative(u, ts, "central4"))
        sel = np.array(starts)
        d = cls.rates(np.moveaxis(u[:, :, sel], 2, 1), np.moveaxis(ut[:, :, sel], 2, 1)).reshape(p, -1)
        c0 = cls.functionals(np.moveaxis(u[:, :, sel], 2, 1)).reshape(p, -1)
        c0 = c0 - c0.mean(1, keepdims=True)
        N, D = d @ d.T, c0 @ c0.T
        if args.method == "sid":
            baseline = sid_count(d, np.sqrt(np.diag(D) / c0.shape[1]))
    elif args.method in ("zhan", "lead"):
        I = cls.functionals(np.moveaxis(u, 2, 1))
        N, D, dI, c0 = C.pencil_series(I, starts, args.K)
        if args.method == "zhan":
            baseline = zhan_count(I, np.sqrt(np.diag(D) / c0.shape[1]))
        else:
            if cls.ranks is None:
                raise SystemExit("lead: graded classes only")
            I0 = np.concatenate([I[:, :, j] for j in starts], 1)
            drifts, Vl = lead_fit(dI, I0, cls, args.weight if args.weight is not None else st["weight"])
            baseline = (np.array([drifts[R] for R in sorted(drifts)]), Vl, Vl.shape[1])
            info["lead_drifts"] = {int(R): v for R, v in drifts.items()}
    elif weak:
        Iser = cls.functionals(np.moveaxis(u, 2, 1))
        N, D = C.pencil_weak(Iser, args.weak, st["T"] / (Nt - 1), args.weak_p, correct=not args.no_lagdiff)
    elif lag:
        Iser = cls.functionals(np.moveaxis(u, 2, 1))
        N, D = C.pencil_lagdiff(Iser, args.K)
    elif args.op == "exact":
        Iser = cls.functionals(np.moveaxis(u, 2, 1))
        N, D, _, _ = C.pencil_series(Iser, starts, args.K)
    else:
        stp = e73s.load(args.seed, args.stepper_tag)
        roll = stepper_images(stp, u, starts, args.K)
        info["rollout_error"] = rollout_errors(roll, u_clean, starts, args.K)
        I = cls.functionals(np.moveaxis(roll, 2, 1))                    # [p, S, K + 1]
        N, D, _, _ = C.pencil_rollouts(I[:, :, 0], I[:, :, 1:])
    if baseline is not None:
        lam, V, k = baseline
        ratio = float("nan")
        if args.method == "lead" and k < cls.Vt.shape[1]:
            # missing at k_true needs k_true vectors: pad with zeros (a rank without a fit contributes nothing)
            V = np.concatenate([V, np.zeros((p, cls.Vt.shape[1] - k))], 1)
    else:
        lam, V = C.solve(N, D)
        if lag:                                              # indefinite pencil: order by |lambda|
            o = np.argsort(np.abs(lam))
            lam, V = lam[o], V[:, o]
        k, ratio = C.own_count(np.abs(lam), cap=min(24, len(lam) - 1))
    res = dict(pde=args.pde, op=args.op, method=args.method, ut=args.ut if args.method == "dt" else None,
               seed=args.seed if args.op == "stepper" else None, data_seed=args.data_seed, n=args.n, K=args.K,
               every=args.every, noise=args.noise, denoise=args.denoise, no_lowpass=args.no_lowpass,
               lowpass_factor=args.lowpass_factor, shallow_factor=args.shallow_factor, raised=args.raised,
               own_plateau=args.own_plateau,
               no_lagdiff=args.no_lagdiff, weak=args.weak if weak else 0, weak_p=args.weak_p if weak else None, p=p,
               k_true=int(cls.Vt.shape[1]), lam=lam[:30].tolist(),
               ratio=ratio, basis=cls.names, ranks=cls.ranks, **info)
    if hasattr(cls, "oracle_lam"):
        res["oracle_lam"] = cls.oracle_lam
    sc = score(lam, V, D, cls, k)
    W, r = sc.pop("_W", None), sc.pop("_r", None)
    res.update(sc)
    if args.fluxes and W is not None and isinstance(cls, LocalClass):
        res["fluxes"] = flux_readout(cls, u, st, res["graded"], W, r, args.fluxes,
                                     args.weight if args.weight is not None else st["weight"])
    res["seconds"] = time.time() - t0
    kt = cls.Vt.shape[1]
    print(f"[{args.pde}, {args.op}, {args.method}{'/' + args.ut if args.method == 'dt' else ''}] data seed "
          f"{args.data_seed}, n {args.n}, K {args.K}, every {args.every}, noise {args.noise:g}; class {p} densities, "
          f"{kt} conserved in it")
    if "rollout_error" in info:
        print("  rollout error relative to the data increment: "
              + ", ".join(f"{kk} step(s) {v:.3f}" for kk, v in info["rollout_error"].items()))
    print("  lowest eigenvalues: " + " ".join(f"{v:.1e}" for v in lam[:kt + 4]))
    print(f"  own count {k} (ratio {ratio:.1e}); missing ({kt}) {res.get('missing', float('nan')):.2e}, "
          f"at the own count {res.get('missing_own', float('nan')):.2e}")
    for g in res.get("graded", []):
        ce = "-" if g["coef_error"] is None else f"{g['coef_error']:.1e}"
        print(f"  rank {g['rank']:.3f} (leak {g['leak']:.1e}, coefficient error {ce}): {g['density']}")
    for fl in res.get("fluxes", []):
        ce = "-" if fl["coef_error"] is None else f"{fl['coef_error']:.1e}"
        print(f"  flux of rank {fl['rank']} ({fl['n_candidates']} candidates): weak residual {fl['weak_residual']:.1e}, "
              f"coefficient error {ce}: {fl['flux']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        extra = dict(I=Iser) if args.save_series and Iser is not None else {}
        if I2 is not None:
            extra["I2"] = I2
        np.savez(os.path.splitext(args.out)[0] + ".npz", N=N, D=D, lam=lam, V=V[:, :min(len(lam), 40)], Vt=cls.Vt,
                 **extra)
        print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
