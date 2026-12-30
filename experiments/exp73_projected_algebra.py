"""Experiment 73 -- point symmetries of the local (psi, c) system of exp69 and their projection onto (x, y, t, c)
(README_EXPERIMENTS.md, entry of 05.11.2026).

The tracer in a hidden flow of exp69 in local form: the stream function psi and the tracer c obey
    Lap psi_t = F_q,   c_t = F_c,
    F_q = -J(psi, Lap psi) + nu Lap^2 psi - beta psi_x,   F_c = -J(psi, c) + kappa Lap c,   J(a, b) = a_x b_y - a_y b_x
(the barotropic vorticity equation with q = Lap psi), or right-hand sides polynomial in the spatial jets of psi and c (the
system identified by exp69's two-stage route on (q, c), built by rhs_from_terms).
Class: fields xi d_x + eta d_y + tau d_t + phi d_psi + chi d_c whose components are polynomials of degree <= 2 in
(x, y, t, psi, c), 5 x 21 = 105 coefficients (4 x 15 = 60 for the flow alone).
Determining equations: the linearised system applied to the characteristics Q_psi = phi - xi psi_x - eta psi_y - tau psi_t,
Q_c = chi - xi c_x - eta c_y - tau c_t vanishes on solutions. On solutions the principal derivatives (psi_{x^a y^b t^k}
with a >= 2, k >= 1, from psi_xxt = F_q - psi_yyt, and c_{x^a y^b t^k}, k >= 1) are eliminated; the remaining jets are free
(one equation per dependent variable, solved for one derivative each, so no integrability conditions), and every
coefficient of the reduced polynomial is one linear equation in the 105 coefficients. Exact rationals; null space over QQ.
Reported: the dimension and a basis in reduced echelon form; the projectable fields (xi, eta, tau, chi free of psi), the
vertical ones (phi only), the projection onto (x, y, t, c) and its dimension; the projectable fields that add no psi-free
part to psi (phi = 0 at psi = 0), the only ones that keep a decaying stream function decaying.

Run:  python exp73_projected_algebra.py --case f --save <stem>
      cases: f (nu 0, kappa 1/20), f_visc (nu 1/1000), f_nokappa (kappa 0), beta (beta 1/2), flow (psi alone)
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import sympy as sp
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

X, Y, T, P, C = sp.symbols("x y t psi c")
NAMES = ("x", "y", "t", "psi", "c")
CASES = {"f": dict(nu=0, kappa=sp.Rational(1, 20), beta=0, tracer=True),
         "f_visc": dict(nu=sp.Rational(1, 1000), kappa=sp.Rational(1, 20), beta=0, tracer=True),
         "f_nokappa": dict(nu=0, kappa=0, beta=0, tracer=True),
         "beta": dict(nu=0, kappa=sp.Rational(1, 20), beta=sp.Rational(1, 2), tracer=True),
         "flow": dict(nu=0, kappa=0, beta=0, tracer=False)}


def monomials(nvar):
    """Exponents of degree <= 2 in nvar variables, by degree and then lexicographically from the first variable."""
    mons = [m for m in itertools.product(range(3), repeat=nvar) if sum(m) <= 2]
    return sorted(mons, key=lambda m: (sum(m), [-e for e in m]))


class Jets:
    """Total derivatives on the solutions of Lap psi_t = F_q, c_t = F_c. Free jets: psi_{abk} unless a >= 2 and k >= 1,
    c_{ab0}; psi and c themselves are P and C. rhs(jets) returns (F_q, F_c) in the free spatial jets (F_c None without
    the tracer)."""

    def __init__(self, rhs, tracer=True):
        self.tracer = tracer
        self.sym, self.inv, self.memo = {}, {P: ("p", 0, 0, 0)}, {}
        if tracer:
            self.inv[C] = ("c", 0, 0, 0)
        Fq, Fc = rhs(self)
        self.Fq = sp.expand(Fq)
        self.Fc = sp.expand(Fc) if tracer else None

    def s(self, f, a, b, k=0):
        if (a, b, k) == (0, 0, 0):
            return P if f == "p" else C
        key = (f, a, b, k)
        if key not in self.sym:
            v = sp.Symbol(f"{'psi' if f == 'p' else 'c'}_{a}{b}{k}" if max(a, b, k) < 10 else f"{f}_{a}_{b}_{k}")
            self.sym[key], self.inv[v] = v, key
        return self.sym[key]

    def val(self, f, a, b, k):
        """The derivative d_x^a d_y^b d_t^k of psi (f 'p') or c (f 'c') on solutions, in the free jets."""
        if (f == "p" and (a < 2 or k == 0)) or (f == "c" and k == 0):
            return self.s(f, a, b, k)
        key = (f, a, b, k)
        if key not in self.memo:
            if k > 1:
                r = self.D(self.val(f, a, b, k - 1), 2)
            elif b > 0:
                r = self.D(self.val(f, a, b - 1, k), 1)
            elif (f == "p" and a > 2) or (f == "c" and a > 0):
                r = self.D(self.val(f, a - 1, b, k), 0)
            else:
                r = self.Fq - self.s("p", 0, 2, 1) if f == "p" else self.Fc
            self.memo[key] = sp.expand(r)
        return self.memo[key]

    def D(self, g, ax):
        """Total derivative of g along x (0), y (1) or t (2) on solutions."""
        out = sp.diff(g, (X, Y, T)[ax])
        for v in g.free_symbols:
            if v in self.inv:
                f, a, b, k = self.inv[v]
                out += sp.diff(g, v) * self.val(f, a + (ax == 0), b + (ax == 1), k + (ax == 2))
        return sp.expand(out)

    def Dxy(self, g, a, b):
        for _ in range(a):
            g = self.D(g, 0)
        for _ in range(b):
            g = self.D(g, 1)
        return g


def bve_rhs(nu=0, kappa=0, beta=0, tracer=True):
    """The barotropic vorticity equation with an advected, diffused tracer (module docstring)."""
    def rhs(j):
        p = lambda a, b: j.s("p", a, b)                                   # noqa: E731
        jq = p(1, 0) * (p(2, 1) + p(0, 3)) - p(0, 1) * (p(3, 0) + p(1, 2))
        Fq = -jq + nu * (p(4, 0) + 2 * p(2, 2) + p(0, 4)) - beta * p(1, 0)
        if not tracer:
            return Fq, None
        c = lambda a, b: j.s("c", a, b)                                   # noqa: E731
        return Fq, -(p(1, 0) * c(0, 1) - p(0, 1) * c(1, 0)) + kappa * (c(2, 0) + c(0, 2))
    return rhs


def rhs_from_terms(q_terms, c_terms, scales=None, exact=True):
    """Right-hand sides from weak-SINDy terms. Each term is (kind, key, coef) with kind 'loc' and key (j, p, r) for
    d_x^p d_y^r (f^j) (f = q = Lap psi or c; j = 0 the constant), or kind in adv_x, adv_y (d_x (u f), d_y (v f) with
    u = -psi_y, v = psi_x), psi, psi_x, psi_y. Coefficients are physical. With scales (Lx, T, s_psi, s_c) the system is
    written in X = x / Lx, Y, T' = t / T, Psi = psi / s_psi, U = c / s_c (the determining rows are then well scaled for
    a numerical rank). exact: coefficients as exact rationals of their floats (else floats)."""
    Lx, Tm, sp_, sc = (1, 1, 1, 1) if scales is None else scales
    num = (lambda v: sp.Rational(float(v))) if exact else (lambda v: sp.Float(float(v), 30))

    def build(j, terms, field):
        p = lambda a, b: num(sp_ / Lx ** (a + b)) * j.s("p", a, b)        # noqa: E731  (physical jets)
        f0 = (p(2, 0) + p(0, 2)) if field == "q" else num(sc) * C
        out = sp.Integer(0)
        for kind, key, coef in terms:
            if kind == "loc":
                jj, a, b = key
                g = f0 ** jj if jj else sp.Integer(1)
                g = j.Dxy(sp.expand(g), a, b) * num(Lx) ** (-(a + b))       # spatial total derivatives: physical
            elif kind == "adv_x":
                g = j.D(sp.expand(-p(0, 1) * f0), 0) / num(Lx)
            elif kind == "adv_y":
                g = j.D(sp.expand(p(1, 0) * f0), 1) / num(Lx)
            else:
                g = {"psi": p(0, 0), "psi_x": p(1, 0), "psi_y": p(0, 1)}[kind]
            out += num(coef) * g
        return sp.expand(out)

    def rhs(j):
        Fq = build(j, q_terms, "q") * num(Lx ** 2 * Tm / sp_)
        Fc = build(j, c_terms, "c") * num(Tm / sc) if c_terms is not None else None
        return Fq, Fc
    return rhs


def fields_basis(tracer=True):
    """The class: (component, monomial) per coefficient; components 0..4 = xi, eta, tau, phi, chi (no chi, no c without
    the tracer)."""
    nvar = 5 if tracer else 4
    mons = monomials(nvar)
    comps = (0, 1, 2, 3, 4) if tracer else (0, 1, 2, 3)
    return [(comp, m) for comp in comps for m in mons], mons


def monomial_expr(m):
    return sp.Mul(*[v ** e for v, e in zip((X, Y, T, P, C), m)])


def determining(jets, tracer=True, progress=False):
    """Rows of the determining system ({monomial key: coefficient} per column) and the column list."""
    cols, _ = fields_basis(tracer)
    Fc = jets.Fc
    lin_q = [(jets.inv[v], sp.diff(jets.Fq, v)) for v in jets.Fq.free_symbols if v in jets.inv]
    lin_c = [(jets.inv[v], sp.diff(Fc, v)) for v in Fc.free_symbols if v in jets.inv] if tracer else []
    out = []
    t0 = time.time()
    for i, (comp, m) in enumerate(cols):
        f = monomial_expr(m)
        xi, eta, tau, phi, chi = [f if comp == k else sp.Integer(0) for k in range(5)]
        Qp = sp.expand(phi - xi * jets.s("p", 1, 0) - eta * jets.s("p", 0, 1) - tau * jets.s("p", 0, 0, 1))
        Qc = sp.expand(chi - xi * jets.s("c", 1, 0) - eta * jets.s("c", 0, 1) - tau * Fc) if tracer else None

        def lin(terms):
            r = sp.Integer(0)
            for (fld, a, b, _), coef in terms:
                Q = Qp if fld == "p" else Qc
                r += coef * jets.Dxy(Q, a, b)
            return r

        Lq = jets.D(sp.expand(jets.Dxy(Qp, 2, 0) + jets.Dxy(Qp, 0, 2)), 2) - lin(lin_q)
        rows = {("q",) + (k,): v for k, v in sp.expand(Lq).as_coefficients_dict().items()}
        if tracer:
            Lc = jets.D(Qc, 2) - lin(lin_c)
            rows.update({("c",) + (k,): v for k, v in sp.expand(Lc).as_coefficients_dict().items()})
        out.append({k: v for k, v in rows.items() if v != 0})
        if progress and (i + 1) % 21 == 0:
            print(f"  column {i + 1}/{len(cols)} ({time.time() - t0:.0f} s)", flush=True)
    return out, cols


def to_matrix(colrows):
    keys = sorted({k for col in colrows for k in col}, key=str)
    index = {k: i for i, k in enumerate(keys)}
    M = [[sp.Integer(0)] * len(colrows) for _ in keys]
    for jc, col in enumerate(colrows):
        for k, v in col.items():
            M[index[k]][jc] = v
    return M


def exact_null(M, ncols):
    """Basis of the null space over QQ in reduced echelon form (rows), as a list of lists of Rationals."""
    if not M:
        return [[sp.Integer(int(i == j)) for j in range(ncols)] for i in range(ncols)]
    dM = DomainMatrix.from_list_sympy(len(M), ncols, M).convert_to(QQ)
    N = dM.nullspace()
    if N.shape[0] == 0:
        return []
    R, _ = N.rref()
    return [[sp.Rational(int(v.numerator), int(v.denominator)) for v in row] for row in R.to_list()]


def numeric_spectrum(M, ncols):
    """Singular values of the determining rows (each row normalised), divided by the largest, ascending."""
    A = np.array([[float(v) for v in row] for row in M]) if M else np.zeros((0, ncols))
    nrm = np.linalg.norm(A, axis=1)
    A = A[nrm > 0] / nrm[nrm > 0, None]
    sv = np.linalg.svd(A, compute_uv=False)
    s = np.zeros(ncols)
    s[:len(sv)] = sv
    return np.sort(s / s.max())


def field_str(vec, cols):
    """'... d_x + ... d_psi' of a coefficient vector."""
    parts = {}
    for v, (comp, m) in zip(vec, cols):
        if v != 0:
            parts.setdefault(comp, sp.Integer(0))
            parts[comp] += v * monomial_expr(m)
    out = []
    for comp in sorted(parts):
        e = sp.factor_terms(sp.expand(parts[comp]))
        s = str(e)
        out.append(f"({s}) d_{NAMES[comp]}" if (" + " in s or " - " in s.lstrip("-")) else
                   (f"d_{NAMES[comp]}" if e == 1 else (f"-d_{NAMES[comp]}" if e == -1 else f"{s} d_{NAMES[comp]}")))
    return " + ".join(out).replace("+ -", "- ")


def subspace(N, constraint_cols):
    """Rows of N (a basis) combined so that the coefficients at constraint_cols vanish: a basis (rows) in reduced
    echelon form."""
    if not N:
        return []
    A = sp.Matrix(N)
    if not constraint_cols:
        return [list(A.row(i)) for i in range(A.rows)]
    S = A[:, constraint_cols].T                                            # constraints x basis
    ker = S.nullspace()
    if not ker:
        return []
    B = sp.Matrix.hstack(*ker).T * A
    R, _ = B.rref()
    return [list(R.row(i)) for i in range(R.rows) if any(v != 0 for v in R.row(i))]


def rank(rows):
    return sp.Matrix(rows).rank() if rows else 0


def analyse(N, cols, tracer=True):
    """Projectable, vertical and decaying-compatible subspaces and the projection onto (x, y, t, c)."""
    psi_dep = [i for i, (comp, m) in enumerate(cols) if comp != 3 and m[3] > 0]
    non_phi = [i for i, (comp, m) in enumerate(cols) if comp != 3]
    phi_free = [i for i, (comp, m) in enumerate(cols) if comp == 3 and m[3] == 0]
    proj = subspace(N, psi_dep)
    vert = subspace(N, non_phi)
    decay = subspace(proj, phi_free) if proj else []
    keep = [i for i, (comp, m) in enumerate(cols) if comp != 3 and m[3] == 0]   # the projected class (60 fields)
    pr = [[row[i] for i in keep] for row in proj]
    pr_dec = [[row[i] for i in keep] for row in decay]
    return dict(projectable=proj, vertical=vert, decaying=decay, keep=keep, proj_rank=rank(pr),
                proj_decay_rank=rank(pr_dec), proj_rows=pr, proj_decay_rows=pr_dec)


def named_fields(tracer=True):
    """Named fields of the full class, as coefficient vectors over fields_basis (decaying-compatible ones first)."""
    cols, mons = fields_basis(tracer)
    nvar = len(mons[0])
    ix = {cm: i for i, cm in enumerate(cols)}

    def e(*m):
        return tuple(list(m) + [0] * (nvar - len(m)))

    def vec(ents):
        v = [sp.Integer(0)] * len(cols)
        for comp, m, coef in ents:
            v[ix[(comp, e(*m))]] += sp.nsimplify(coef)
        return v

    F = {"d_x": [(0, (), 1)], "d_y": [(1, (), 1)], "d_t": [(2, (), 1)],
         "rotation": [(0, (0, 1), -1), (1, (1,), 1)],
         "S": [(0, (1,), 1), (1, (0, 1), 1), (2, (0, 0, 1), 2)],
         "D1 = t d_t - psi d_psi": [(2, (0, 0, 1), 1), (3, (0, 0, 0, 1), -1)],
         "D2 = x d_x + y d_y + 2 psi d_psi": [(0, (1,), 1), (1, (0, 1), 1), (3, (0, 0, 0, 1), 2)],
         "boost_x = t d_x - y d_psi": [(0, (0, 0, 1), 1), (3, (0, 1), -1)],
         "boost_y = t d_y + x d_psi": [(1, (0, 0, 1), 1), (3, (1,), 1)],
         "accel_x = t^2 d_x - 2 t y d_psi": [(0, (0, 0, 2), 1), (3, (0, 1, 1), -2)],
         "accel_y = t^2 d_y + 2 t x d_psi": [(1, (0, 0, 2), 1), (3, (1, 0, 1), 2)],
         "frame = t rotation + (x^2 + y^2)/2 d_psi": [(0, (0, 1, 1), -1), (1, (1, 0, 1), 1), (3, (2,), 0.5),
                                                       (3, (0, 2), 0.5)],
         "frame' = t rotation - (x^2 + y^2)/2 d_psi": [(0, (0, 1, 1), -1), (1, (1, 0, 1), 1), (3, (2,), -0.5),
                                                        (3, (0, 2), -0.5)],
         "d_psi": [(3, (), 1)], "t d_psi": [(3, (0, 0, 1), 1)], "t^2 d_psi": [(3, (0, 0, 2), 1)]}
    if tracer:
        F.update({"d_c": [(4, (), 1)], "c d_c": [(4, (0, 0, 0, 0, 1), 1)], "c^2 d_c": [(4, (0, 0, 0, 0, 2), 1)]})
    return {k: vec(v) for k, v in F.items()}


def membership(N, named):
    """For each named field: in the span of N (exactly)."""
    r0 = rank(N)
    return {k: bool(rank(N + [v]) == r0) for k, v in named.items()}


def compute(rhs, tracer=True, progress=True):
    t0 = time.time()
    jets = Jets(rhs, tracer)
    colrows, cols = determining(jets, tracer, progress)
    M = to_matrix(colrows)
    t1 = time.time()
    N = exact_null(M, len(cols))
    sv = numeric_spectrum(M, len(cols))
    t2 = time.time()
    return dict(M=M, N=N, cols=cols, sv=sv, jets=jets, times=(t1 - t0, t2 - t1))


def report(res, tracer=True, label=""):
    N, cols = res["N"], res["cols"]
    an = analyse(N, cols, tracer)
    named = named_fields(tracer)
    mem = membership(N, named)
    lines = [f"[{label}] determining system {len(res['M'])} x {len(cols)} ({res['times'][0]:.0f} s; null space "
             f"{res['times'][1]:.0f} s): dimension {len(N)}; projectable {len(an['projectable'])} (projection onto "
             f"(x, y, t, c) of rank {an['proj_rank']}), vertical {len(an['vertical'])}, decaying-compatible "
             f"{len(an['decaying'])} (projection of rank {an['proj_decay_rank']})",
             "  smallest singular values (rows normalised): " + " ".join(f"{v:.1e}" for v in res["sv"][:24])]
    lines.append("  basis (reduced echelon form):")
    for row in N:
        lines.append("    " + field_str(row, cols))
    lines.append("  projectable basis:")
    for row in an["projectable"]:
        lines.append("    " + field_str(row, cols))
    lines.append("  vertical basis:")
    for row in an["vertical"]:
        lines.append("    " + field_str(row, cols))
    lines.append("  decaying-compatible basis:")
    for row in an["decaying"]:
        lines.append("    " + field_str(row, cols))
    lines.append("  named fields in the algebra: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in mem.items()))
    out = dict(label=label, dim=len(N), projectable=len(an["projectable"]), vertical=len(an["vertical"]),
               decaying=len(an["decaying"]), proj_rank=an["proj_rank"], proj_decay_rank=an["proj_decay_rank"],
               rows=len(res["M"]), sv=[float(v) for v in res["sv"][:40]],
               basis=[field_str(r, cols) for r in N], projectable_basis=[field_str(r, cols) for r in an["projectable"]],
               vertical_basis=[field_str(r, cols) for r in an["vertical"]],
               decaying_basis=[field_str(r, cols) for r in an["decaying"]], named=mem,
               N=[[str(v) for v in r] for r in N])
    return "\n".join(lines), out, an


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="f", choices=list(CASES))
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    cfg = CASES[args.case]
    res = compute(bve_rhs(cfg["nu"], cfg["kappa"], cfg["beta"], cfg["tracer"]), cfg["tracer"])
    text, out, _ = report(res, cfg["tracer"], args.case)
    print(text, flush=True)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        out["config"] = {k: str(v) for k, v in cfg.items()}
        with open(args.save + ".json", "w") as f:
            json.dump(out, f, indent=1)
        with open(args.save + ".txt", "w") as f:
            f.write(text + "\n")
        print(f"  saved {args.save}.json/.txt")


if __name__ == "__main__":
    main()
