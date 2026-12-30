"""Benjamin-Bona-Mahony (regularised long wave) equation on the torus [0, 2 pi): u_t + u_x + u u_x - u_xxt = 0, i.e.
u_t = -(1 - d_x^2)^{-1} d_x (u + u^2 / 2): nonlocal in explicit form, so no library of local terms d_x^k(u^j) holds it.
Conserved densities (Olver 1979, exactly three): u, u^2 + u_x^2, u^3 + 3 u^2.

Data: 'humps', one to three periodised sech^2 humps of random amplitude and width on a zero or constant background (as
kdv.py's evaluation data). solve: ETDRK4 (Kassam and Trefethen's contour integrals over the full circle), 2/3
dealiasing, torch, float64.
"""

import numpy as np
import torch

L = 2 * np.pi
T = 20.0
PER_SAVE = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def symbol(kap):
    """-i k / (1 + k^2): u_t = symbol * (u + u^2 / 2) in Fourier."""
    return -1j * kap / (1 + kap ** 2)


def rhs(u):
    """u [..., Nx] -> u_t, spectral (no dealiasing: the oracle and the truth use it on band-limited states)."""
    Nx = u.shape[-1]
    kap = 2 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)
    return np.real(np.fft.ifft(symbol(kap) * np.fft.fft(u + u ** 2 / 2, axis=-1), axis=-1))


def periodic_sech2(x, a, w, x0):
    """a sech^2((x - x0) / w) summed over the images x0 + m L."""
    return sum(a / np.cosh((x - x0 - m * L) / w) ** 2 for m in (-2, -1, 0, 1, 2))


def initial(kind, n, x, rng):
    u0 = np.zeros((n, len(x)))
    for r in range(n):
        if kind != "humps":
            raise ValueError(kind)
        u0[r] = 0.0 if rng.random() < 0.5 else rng.uniform(-0.5, 0.5)
        for _ in range(rng.integers(1, 4)):
            u0[r] += periodic_sech2(x, rng.uniform(0.5, 4.0), rng.uniform(0.3, 1.0), rng.uniform(0, L))
    return u0


def solve(u0, T_end, Nt, per_save=PER_SAVE):
    """u0 [B, Nx] -> [B, Nx, Nt] on t = linspace(0, T_end, Nt)."""
    u0 = np.atleast_2d(np.asarray(u0, dtype=np.float64))
    Nx = u0.shape[1]
    n_int = (Nt - 1) * per_save
    h = T_end / n_int
    dev = DEVICE
    k = torch.fft.fftfreq(Nx, d=L / Nx, dtype=torch.float64, device=dev) * 2 * np.pi
    Lop = -1j * k / (1 + k ** 2)
    E, E2 = torch.exp(h * Lop), torch.exp(h * Lop / 2)
    M = 32
    r = torch.exp(2j * np.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=dev) - 0.5) / M)
    LR = h * Lop[:, None] + r[None, :]
    Q = h * torch.mean((torch.exp(LR / 2) - 1) / LR, dim=1)
    f1 = h * torch.mean((-4 - LR + torch.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, dim=1)
    f2 = h * torch.mean((2 + LR + torch.exp(LR) * (-2 + LR)) / LR ** 3, dim=1)
    f3 = h * torch.mean((-4 - 3 * LR - LR ** 2 + torch.exp(LR) * (4 - LR)) / LR ** 3, dim=1)
    keep = (torch.abs(k) <= 2.0 / 3.0 * torch.abs(k).max()).to(torch.float64)
    g = 0.5 * Lop * keep                                           # symbol * (u^2 / 2)

    def nonlin(v):
        return g * torch.fft.fft(torch.fft.ifft(v * keep).real ** 2)

    v = torch.fft.fft(torch.tensor(u0, device=dev)) * keep
    out = torch.zeros((len(u0), Nx, Nt), dtype=torch.float64, device=dev)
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
