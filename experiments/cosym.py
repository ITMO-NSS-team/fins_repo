"""Multipliers (characteristics of conservation laws) by adjoint transport through a solution operator.

For a conserved I, differentiating I(Phi_tau u) = I(u) gives (D Phi_tau[u])^T grad I(Phi_tau u) = grad I(u): the
variational derivative Lambda = E(rho) is carried by the adjoint linearised flow (a cosymmetry). FINS carries
symmetry characteristics by the tangent map D Phi Q(u) = Q(Phi u); here the cotangent map carries multipliers. In a
class Lambda = sum c_i lambda_i of jet monomials (no quotient: a multiplier is a function, not a density) the residual
sum_{s} || D Phi^T Lambda(Phi u_s) - Lambda(u_s) ||^2 is a quadratic form in c; normaliser sum_s ||Lambda(u_s)||^2
(uncentred: the constant multiplier of the mass must count). One VJP per basis function and start chunk; no time
derivative of the data and no density integral.

A discovered cosymmetry is a multiplier iff its Frechet derivative is self-adjoint (Helmholtz; jets.helmholtz_defect);
then rho = int_0^1 u Lambda(s u) ds is a density (homotopy formula for x-independent differential polynomials).
"""

import numpy as np
import sympy as sp
import torch

import conslaw as C
import jets as J


def multiplier_fields(u, L, basis, pad=4):
    """lambda_i(u) at the grid points, alias-free (evaluated on the padded grid, truncated to the grid's modes):
    [p, S, Nx]; u [S, Nx]; basis: multisets of derivative orders, () the constant 1."""
    Nx = u.shape[-1]
    kmax = max([max(ks) for ks in basis if ks] + [0])
    D = C.derivative_stack(u, L, kmax, pad)
    out = np.empty((len(basis),) + u.shape)
    pos = np.arange(1, Nx // 2)
    M = pad * Nx
    for i, ks in enumerate(basis):
        f = np.ones(D.shape[1:])
        for k in ks:
            f = f * D[k]
        fh = np.fft.fft(f, axis=-1) / pad
        g = np.zeros(u.shape, dtype=complex)
        g[..., 0] = fh[..., 0]
        g[..., pos] = fh[..., pos]
        g[..., Nx - pos] = fh[..., M - pos]
        out[i] = np.real(np.fft.ifft(g, axis=-1))
    return out


def adjoint_blocks(fmap, U0, L, basis, chunk=32):
    """Residual blocks A [p, S * Nx] of D Phi^T lambda_i(Phi u) - lambda_i(u) and the fields lambda_i(u) [p, S * Nx],
    with fmap: torch [S, Nx] -> [S, Nx] the operator over one horizon (differentiable)."""
    A, L0 = [], []
    for a in range(0, len(U0), chunk):
        u0 = torch.tensor(U0[a:a + chunk], dtype=torch.float64)
        out, pull = torch.func.vjp(fmap, u0)
        lk = multiplier_fields(out.detach().numpy(), L, basis)
        l0 = multiplier_fields(U0[a:a + chunk], L, basis)
        blk = np.empty_like(l0)
        for i in range(len(basis)):
            blk[i] = pull(torch.tensor(lk[i]))[0].numpy() - l0[i]
        A.append(blk.reshape(len(basis), -1))
        L0.append(l0.reshape(len(basis), -1))
    return np.concatenate(A, 1), np.concatenate(L0, 1)


def multiplier_basis(rmax, a):
    """Graded multiplier class: the constant and every jet monomial of rank 1..rmax (w(u) = a), with their ranks."""
    basis, ranks = [()], [0]
    for r in range(1, rmax + 1):
        ms = J.monomials_of_rank(r, a)
        basis += ms
        ranks += [r] * len(ms)
    return basis, ranks


def homotopy_density(lam):
    """rho = int_0^1 u0 Lambda(s u) ds for a differential polynomial Lambda (x-independent): E(rho) = Lambda whenever
    Lambda is a variational derivative."""
    s = sp.Symbol("s")
    scaled = lam.subs({J.U[k]: s * J.U[k] for k in range(J.MAX_ORDER + 1)}, simultaneous=True)
    return sp.expand(J.U[0] * sp.integrate(sp.expand(scaled), (s, 0, 1)))
