"""Densities with a nonlocal factor: monomials in u_k = d_x^k u and h_k = d_x^k H u (H the periodic Hilbert transform,
symbol -i sgn k), evaluated in torch so that gradients and directional derivatives come from autograd.

The gradient of I[u] = int rho dx with respect to the grid values, divided by the cell size, is the variational
derivative E(rho) at the grid points (exact for band-limited fields on a padded grid). It replaces the symbolic Euler
operator where that is not closed (H of a product): a set of densities is independent modulo total derivatives and the
identities of H (int f H g = -int g H f, ...) iff their gradients are independent on a rich state ensemble. The time
derivative of a functional along u_t is the directional derivative <grad I, u_t> (an oracle row when u_t comes from the
equation).

Grading: w(u) = a, w(d_x) = 1, w(H) = 0 (Benjamin-Ono: x d_x + 2 t d_t - u d_u, a = 1).
With alpha != 1 the factor 'h' is G = H Lambda^(alpha - 1) (symbol -i sgn k |k|^(alpha - 1), A81's G; on [0, 2 pi)),
of weight alpha - 1 (fractional KdV at alpha = 1.5: w(u) = alpha); alpha = 1 is the Hilbert transform as before.
"""

import itertools
from fractions import Fraction

import numpy as np
import torch

DTYPE = torch.float64


def monomials_of_rank(rank, a, max_h=1, wh=0):
    """Factor multisets ((kind, k), ...) with kind 'u' or 'h', sum over factors of (a + k) plus wh per factor 'h'
    = rank, at most max_h factors 'h' (wh = alpha - 1 for G; 0 for H)."""
    rank, a, wh = Fraction(rank), Fraction(a), Fraction(wh)
    out = []
    d = 1
    while d * a <= rank:
        for nh in range(0, min(max_h, d) + 1):
            s = rank - d * a - nh * wh
            if s.denominator != 1 or s < 0:
                continue
            s = int(s)
            for ks in itertools.combinations_with_replacement(range(s + 1), d):
                if sum(ks) != s:
                    continue
                for hidx in itertools.combinations(range(d), nh):
                    fac = tuple(sorted(("h" if i in hidx else "u", k) for i, k in enumerate(ks)))
                    out.append(fac)
        d += 1
    return sorted(set(out), key=lambda f: (max(k for _, k in f), -len(f), sum(t == "h" for t, _ in f), f))


def name(fac, op="H"):
    def one(t, k):
        base = "u" if t == "u" else op + "u"
        return base if k == 0 else f"{base}_{'x' * k}" if k < 3 else f"{base}_{k}x"
    parts = {}
    for t, k in fac:
        parts[one(t, k)] = parts.get(one(t, k), 0) + 1
    return "*".join(p if e == 1 else f"{p}^{e}" for p, e in parts.items())


class Evaluator:
    """Functionals of a list of densities on states u [S, Nx] (torch, float64, zero-padded spectral evaluation)."""

    def __init__(self, basis, L, Nx, pad=4, alpha=1.0):
        self.basis, self.L, self.Nx, self.pad = basis, L, Nx, pad
        k = 2 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)
        pos = np.arange(1, Nx // 2)
        self.M = pad * Nx
        self.pos = torch.tensor(pos)
        self.k = torch.tensor(k, dtype=DTYPE)
        if alpha == 1.0:
            self.sgn = torch.tensor(-1j * np.sign(k))              # H
        else:
            self.sgn = torch.tensor(-1j * np.sign(k) * np.abs(k) ** (alpha - 1.0))    # G = H Lambda^(alpha - 1)

    def fields(self, u):
        """{('u', k) | ('h', k): [S, M]} on the padded grid."""
        uh = torch.fft.fft(u.to(torch.complex128), dim=-1)
        out = {}
        need = {(t, k) for f in self.basis for t, k in f}
        for t, k in need:
            mul = (1j * self.k) ** k * (self.sgn if t == "h" else 1.0)
            vh = torch.zeros(u.shape[:-1] + (self.M,), dtype=torch.complex128)
            vh[..., 0] = uh[..., 0] * mul[0]
            vh[..., self.pos] = uh[..., self.pos] * mul[self.pos]
            vh[..., self.M - self.pos] = uh[..., self.Nx - self.pos] * mul[self.Nx - self.pos]
            out[(t, k)] = torch.fft.ifft(vh, dim=-1).real * self.pad
        return out

    def functionals(self, u):
        """[p, S]."""
        return self.from_fields(self.fields(u))

    def from_fields(self, F):
        rows = []
        for fac in self.basis:
            f = torch.ones_like(F[fac[0]])
            for key in fac:
                f = f * F[key]
            rows.append(self.L * f.mean(-1))
        return torch.stack(rows)

    def numpy_functionals(self, u, chunk=256):
        u = np.asarray(u)
        lead = u.shape[:-1]
        flat = u.reshape(-1, u.shape[-1])
        out = np.empty((len(self.basis), flat.shape[0]))
        with torch.no_grad():
            for a in range(0, len(flat), chunk):
                out[:, a:a + chunk] = self.functionals(torch.tensor(flat[a:a + chunk], dtype=DTYPE)).numpy()
        return out.reshape((len(self.basis),) + lead)

    def gradients(self, u):
        """Variational derivatives E(rho_i) at the grid points [p, S, Nx] (autograd of sum_s I_i(u_s)), and the scale
        of each before cancellation, sum over factor fields of the norm of that field's term [p]: a total derivative
        cancels to round-off relative to its scale."""
        u = torch.tensor(np.asarray(u), dtype=DTYPE, requires_grad=True)
        F = self.fields(u)
        keys = list(F)
        leaves = {key: F[key].detach().requires_grad_(True) for key in keys}
        I = self.from_fields(leaves)
        out, scale = [], []
        for i in range(len(self.basis)):
            gf = torch.autograd.grad(I[i].sum(), [leaves[key] for key in keys], retain_graph=True, allow_unused=True)
            total = torch.zeros_like(u)
            norm = 0.0
            for key, g in zip(keys, gf):
                if g is None:
                    continue
                gu, = torch.autograd.grad(F[key], u, grad_outputs=g, retain_graph=True)
                total = total + gu
                norm += float(torch.linalg.norm(gu))
            out.append(total.detach().numpy() * self.Nx / self.L)
            scale.append(norm * self.Nx / self.L)
        return np.stack(out), np.array(scale)

    def rates(self, u, ut, chunk=128):
        """dI_i/dt = <grad I_i, u_t>: [p, S]."""
        u, ut = np.asarray(u), np.asarray(ut)
        out = np.empty((len(self.basis), len(u)))
        for a in range(0, len(u), chunk):
            uu = torch.tensor(u[a:a + chunk], dtype=DTYPE)
            tt = torch.tensor(ut[a:a + chunk], dtype=DTYPE)
            _, d = torch.func.jvp(self.functionals, (uu,), (tt,))
            out[:, a:a + chunk] = d.numpy()
        return out


def quotient_basis(cands, states, L, tol=1e-9, trivial=1e-10, alpha=1.0):
    """Greedy representatives (in the order of cands): a candidate is dropped when its gradient on `states` cancels
    below `trivial` of its scale (a total derivative or an identity of H) or lies within sqrt(tol) of the span of
    those kept: the quotient by total derivatives, constants and the identities of H, read numerically."""
    if not cands:
        return []
    ev = Evaluator(cands, L, states.shape[-1], alpha=alpha)
    G, scale = ev.gradients(states)
    G = G.reshape(len(cands), -1)
    norms = np.linalg.norm(G, axis=1)
    keep = []
    Q = np.zeros((G.shape[1], 0))
    for i in range(len(cands)):
        if norms[i] <= trivial * scale[i]:
            continue
        g = G[i] / norms[i]
        r = g - Q @ (Q.T @ g)
        r = r - Q @ (Q.T @ r)
        nr = np.linalg.norm(r)
        if nr > tol ** 0.5:
            keep.append(i)
            Q = np.concatenate([Q, (r / nr)[:, None]], 1)
    return [cands[i] for i in keep]
