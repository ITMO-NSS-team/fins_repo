"""Quadratic-flux evolution equations on the torus [0, 2 pi): u_t = L u - c (u^2)_x, integrated as bo.py and ks.py do
(ETDRK4 with full-circle contour integrals, Kassam and Trefethen; 2/3 dealiasing; torch, float64; per_save steps per
save). KdV u_t + 6 u u_x + u_xxx = 0 (symbol i k^3, c = 3); viscous Burgers u_t + u u_x = nu u_xx (-nu k^2, c = 1/2).

The benchmark KdV solver (pde/data_generation.PDESolver.solve_kdv) averages the contour over the upper half circle,
which equals the integral only for a real symbol; for KdV's imaginary i k^3 its coefficients are off and int u^2
drifts by about 6e-4 of its spread over T = 0.5 on exp73's humps (4e-13 here). The symmetry experiments keep the
benchmark solver; the conservation-law experiments use this one.

Data for conservation laws ('humps'): one to three periodised sech^2 humps of random amplitude and width (not
solitons: they break up and radiate) on a zero (p = 0.5) or uniform [-0.5, 0.5] constant background. 'solitons': two
periodised solitons as exp39's evaluation data (c in [12, 16], no collision within T). Burgers ('waves'): five random
Fourier modes of decaying amplitude on a background.
"""

import numpy as np
import torch

L = 2 * np.pi
NX = 128
T = 0.05
NT = 128
PER_SAVE = 20            # h = 0.05 / (127 * 20) = 2.0e-5
NU = 0.05
DEVICE = torch.device("cpu")
SYMBOLS = {"kdv": (lambda k: 1j * k ** 3, 3.0), "burgers": (lambda k: -NU * k ** 2 + 0j, 0.5)}


def coefficients(Nx, h, pde):
    k = torch.fft.fftfreq(Nx, d=L / Nx, dtype=torch.float64, device=DEVICE) * 2 * np.pi
    sym, c = SYMBOLS[pde]
    Lop = sym(k).to(torch.complex128)
    E, E2 = torch.exp(h * Lop), torch.exp(h * Lop / 2)
    M = 32
    r = torch.exp(2j * np.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=DEVICE) - 0.5) / M)
    LR = h * Lop[:, None] + r[None, :]
    Q = h * torch.mean((torch.exp(LR / 2) - 1) / LR, dim=1)
    f1 = h * torch.mean((-4 - LR + torch.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, dim=1)
    f2 = h * torch.mean((2 + LR + torch.exp(LR) * (-2 + LR)) / LR ** 3, dim=1)
    f3 = h * torch.mean((-4 - 3 * LR - LR ** 2 + torch.exp(LR) * (4 - LR)) / LR ** 3, dim=1)
    keep = (torch.abs(k) <= 2.0 / 3.0 * torch.abs(k).max()).to(torch.float64)
    return E, E2, Q, f1, f2, f3, -c * 1j * k * keep, keep


def solve(u0, T_end, Nt, per_save=PER_SAVE, pde="kdv"):
    """u0 [B, Nx] -> [B, Nx, Nt] on t = linspace(0, T_end, Nt)."""
    u0 = np.atleast_2d(np.asarray(u0, dtype=np.float64))
    n_int = (Nt - 1) * per_save
    E, E2, Q, f1, f2, f3, g, keep = coefficients(u0.shape[1], T_end / n_int, pde)

    def nonlin(v):
        return g * torch.fft.fft(torch.fft.ifft(v * keep).real ** 2)

    v = torch.fft.fft(torch.tensor(u0, device=DEVICE)) * keep
    out = torch.zeros((len(u0), u0.shape[1], Nt), dtype=torch.float64, device=DEVICE)
    out[:, :, 0] = torch.fft.ifft(v).real
    for step in range(1, n_int + 1):
        Nv = nonlin(v)
        a = E2 * v + Q * Nv
        Na = nonlin(a)
        b = E2 * v + Q * Na
        Nb = nonlin(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = nonlin(c)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        if step % per_save == 0:
            out[:, :, step // per_save] = torch.fft.ifft(v).real
    return out.cpu().numpy()


def flow(u0, h, n_steps, pde="kdv"):
    """Differentiable map u0 [B, Nx] (torch, float64) -> state after n_steps ETDRK4 steps of size h (for VJPs)."""
    E, E2, Q, f1, f2, f3, g, keep = coefficients(u0.shape[-1], h, pde)

    def nonlin(v):
        return g * torch.fft.fft(torch.fft.ifft(v * keep).real ** 2)

    v = torch.fft.fft(u0.to(torch.complex128)) * keep
    for _ in range(n_steps):
        Nv = nonlin(v)
        a = E2 * v + Q * Nv
        Na = nonlin(a)
        b = E2 * v + Q * Na
        Nb = nonlin(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = nonlin(c)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
    return torch.fft.ifft(v).real


def rhs(u, pde="kdv"):
    """The solver's own u_t (dealiased), u [..., Nx]: for oracle rows only."""
    Nx = u.shape[-1]
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)
    keep = np.abs(k) <= 2.0 / 3.0 * np.abs(k).max()
    sym, c = SYMBOLS[pde]
    v = np.fft.fft(u, axis=-1) * keep
    um = np.real(np.fft.ifft(v, axis=-1))
    return np.real(np.fft.ifft(sym(k) * v - c * 1j * k * np.fft.fft(um ** 2, axis=-1) * keep, axis=-1))


def periodic_sech2(x, a, w, x0, images=(-2, -1, 0, 1, 2)):
    return sum(a / np.cosh((x - x0 - m * L) / w) ** 2 for m in images)


def initial(kind, n, x, rng):
    u0 = np.zeros((n, len(x)))
    for r in range(n):
        if kind == "humps":
            u0[r] = 0.0 if rng.random() < 0.5 else rng.uniform(-0.5, 0.5)
            for _ in range(rng.integers(1, 4)):
                a, w, x0 = rng.uniform(0.5, 4.0), rng.uniform(0.3, 1.0), rng.uniform(0, L)
                u0[r] += periodic_sech2(x, a, w, x0)
        elif kind == "solitons":
            for lo, hi in ((0.30, 0.34), (0.48, 0.52)):
                c = rng.uniform(12.0, 16.0)
                u0[r] += periodic_sech2(x, c / 2, 2 / np.sqrt(c), rng.uniform(lo, hi) * L)
        elif kind == "waves":
            u0[r] = rng.uniform(-0.5, 0.5)
            for m in range(1, 6):
                u0[r] += rng.uniform(0.2, 1.0) / m * np.cos(m * x + rng.uniform(0, 2 * np.pi))
        else:
            raise ValueError(kind)
    return u0


def grid(nx=NX):
    return np.arange(nx) * L / nx
