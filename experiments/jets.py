"""Jet-space calculus for scalar evolution equations u_t = F[u] in one space dimension (sympy, exact rationals).

Differential polynomials in u_k = d_x^k u without explicit x, t. Total derivative D_x, Euler operator E, the time
derivative D_t along u_t = F, monomials graded by a scaling weight and a basis of the quotient by total derivatives.

Grading (Hereman's rank): w(u) = a, w(d_x) = 1, so u_{k1} ... u_{kd} has rank d a + sum k_i. An evolution equation
invariant under x -> l x, t -> l^b t, u -> l^(-a) u has w(d_t) = b, and its conserved densities can be sought one rank
at a time (Goktas, Hereman, J. Symb. Comput. 24, 1997; Hereman et al., Math. Comput. Simul. 74, 2007).

Quotient: for differential polynomials without constant term, ker E = im D_x (Olver, Applications of Lie Groups to
Differential Equations, Thm. 4.7), so a set of monomials is independent modulo total derivatives iff their Euler images
are linearly independent; quotient_basis keeps the first such monomials in the order (highest derivative, -degree).
This is the test of reduceRhoEuler in Hereman's ConservationLawsMD (github.com/willyhereman/ConservationLawsMD-
Mathematica, ConservationLawsMD.m; Hereman et al., arXiv:0803.0083), done here with exact rational ranks.
"""

import itertools
from fractions import Fraction

import sympy as sp

MAX_ORDER = 40
U = sp.symbols(f"u0:{MAX_ORDER + 1}")


def order(f):
    """Highest k with u_k in f (-1 for constants)."""
    ks = [i for i, s in enumerate(U) if f.has(s)]
    return max(ks) if ks else -1


def dx(f):
    """Total x-derivative of a differential polynomial."""
    n = order(f)
    if n + 1 > MAX_ORDER:
        raise ValueError("jet order exceeds MAX_ORDER")
    return sp.expand(sum(sp.diff(f, U[k]) * U[k + 1] for k in range(n + 1)))


def dx_n(f, n):
    for _ in range(n):
        f = dx(f)
    return f


def euler(f):
    """Euler operator E(f) = sum_k (-D_x)^k df/du_k."""
    f = sp.expand(f)
    out = sp.Integer(0)
    for k in range(order(f) + 1):
        g = sp.diff(f, U[k])
        if g != 0:
            out += (-1) ** k * dx_n(g, k)
    return sp.expand(out)


def dt(f, F):
    """Time derivative of f along u_t = F: sum_k df/du_k D_x^k F."""
    f = sp.expand(f)
    out = sp.Integer(0)
    for k in range(order(f) + 1):
        g = sp.diff(f, U[k])
        if g != 0:
            out += g * dx_n(F, k)
    return sp.expand(out)


def frechet(f, q):
    """Frechet derivative D_f[q] = sum_k df/du_k D_x^k q."""
    return dt(f, q)


def frechet_adjoint(f, p):
    """Adjoint D_f^*[p] = sum_k (-D_x)^k (p df/du_k)."""
    f = sp.expand(f)
    out = sp.Integer(0)
    for k in range(order(f) + 1):
        g = sp.diff(f, U[k])
        if g != 0:
            out += (-1) ** k * dx_n(sp.expand(p * g), k)
    return sp.expand(out)


def helmholtz_defect(lam, q):
    """D_lam[q] - D_lam^*[q]: zero for every q iff lam is a variational derivative (Helmholtz condition)."""
    return sp.expand(frechet(lam, q) - frechet_adjoint(lam, q))


# ---------------------------------------------------------------------------------------------------------------------
# monomials and the quotient by total derivatives

def monomial(ks):
    """u_{k1} u_{k2} ... for a multiset of derivative orders."""
    out = sp.Integer(1)
    for k in ks:
        out *= U[k]
    return out


def monomials_of_rank(rank, a, min_degree=1, max_order=None):
    """Multisets (k1 <= k2 <= ...) with d a + sum k = rank, d >= min_degree; a and rank may be Fractions."""
    rank, a = Fraction(rank), Fraction(a)
    out = []
    d = max(min_degree, 1)
    while d * a <= rank:
        s = rank - d * a
        if s.denominator == 1:
            s = int(s)
            for ks in itertools.combinations_with_replacement(range(s + 1), d):
                if sum(ks) == s and (max_order is None or ks[-1] <= max_order):
                    out.append(ks)
        d += 1
    return out


def monomials_bounded(max_degree, max_order, min_degree=1):
    """Ungraded class: every multiset with min_degree <= d <= max_degree and orders <= max_order."""
    out = []
    for d in range(min_degree, max_degree + 1):
        out.extend(itertools.combinations_with_replacement(range(max_order + 1), d))
    return out


def rank_of(ks, a):
    return len(ks) * Fraction(a) + sum(ks)


def coefficient_matrix(exprs, keys=None):
    """Rows: monomials (dict keys) of the expanded expressions; columns: the expressions. Exact rationals."""
    polys = [sp.Poly(sp.expand(e), *U) if e != 0 else None for e in exprs]
    if keys is None:
        keys = sorted({m for p in polys if p is not None for m in p.monoms()})
    index = {m: i for i, m in enumerate(keys)}
    M = sp.zeros(len(keys), len(exprs))
    for j, p in enumerate(polys):
        if p is None:
            continue
        for m, c in p.terms():
            M[index[m], j] = c
    return M, keys


def quotient_basis(cands):
    """Representatives of span(cands) modulo total derivatives: greedy in the order (highest derivative, -degree,
    multiset), a monomial is kept when its Euler image is independent of those kept before."""
    cands = sorted(cands, key=lambda ks: (ks[-1], -len(ks), ks))
    images = [euler(monomial(ks)) for ks in cands]
    M, _ = coefficient_matrix(images)
    keep, rank = [], 0
    for j, ks in enumerate(cands):
        if images[j] == 0:
            continue
        cols = keep + [j]
        r = M[:, cols].rank()
        if r > rank:
            keep.append(j)
            rank = r
    return [cands[j] for j in keep]


def to_basis(expr, basis):
    """Coordinates of a differential polynomial modulo total derivatives in a quotient basis (exact; raises if expr is
    outside span(basis) + im D_x)."""
    images = [euler(monomial(ks)) for ks in basis]
    M, keys = coefficient_matrix(images + [euler(expr)])
    A, b = M[:, :-1], M[:, -1]
    sol, params = A.gauss_jordan_solve(b)
    if params.shape[0]:
        raise ValueError("quotient basis is not independent")
    return [sp.nsimplify(c) for c in sol]


# ---------------------------------------------------------------------------------------------------------------------
# ground truth for scoring (uses the equation)

def conserved_in(basis, F):
    """Exact basis (list of coefficient lists) of the densities in span(basis) conserved by u_t = F:
    E(D_t rho) = 0, since D_t rho is a total derivative iff its Euler image vanishes."""
    imgs = [euler(dt(monomial(ks), F)) for ks in basis]
    M, _ = coefficient_matrix(imgs)
    return [list(v) for v in M.nullspace()]


def flux(rho, F, cands):
    """J in span(cands) with D_t rho + D_x J = 0 (exact; None if there is none)."""
    target = -dt(rho, F)
    imgs = [dx(monomial(ks)) for ks in cands]
    M, keys = coefficient_matrix(imgs + [target])
    A, b = M[:, :-1], M[:, -1]
    try:
        sol, params = A.gauss_jordan_solve(b)
    except ValueError:
        return None
    sol = sol.subs({p: 0 for p in params})
    return sp.expand(sum(c * monomial(ks) for c, ks in zip(sol, cands)))


def expr_of(coeffs, basis):
    return sp.expand(sum(sp.nsimplify(c) * monomial(ks) for c, ks in zip(coeffs, basis)))


def pretty(f):
    """u, u_x, u_xx, u_3, ... instead of u0, u1, ..."""
    names = {U[0]: sp.Symbol("u"), U[1]: sp.Symbol("u_x"), U[2]: sp.Symbol("u_xx")}
    names.update({U[k]: sp.Symbol(f"u_{k}x") for k in range(3, MAX_ORDER + 1)})
    return str(sp.expand(f).subs(names))
