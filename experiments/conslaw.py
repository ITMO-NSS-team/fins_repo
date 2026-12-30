"""Conserved functionals I[u] = int rho(u, u_x, ...) dx from a solution operator, no equation and no time derivative.

For a quotient basis rho_1..rho_p (jets.quotient_basis) and states u_s with images Phi_k(u_s), k = 1..K (the data's
own later snapshots for the exact flow, or rollouts of a learned stepper), c^T rho is conserved iff
c . (I(Phi_k u_s) - I(u_s)) = 0 for every s and k. Pencil:
  N = sum_{s,k} d_{s,k} d_{s,k}^T,  d_{s,k} = I(Phi_k u_s) - I(u_s)     (drift along the flow)
  D = sum_s (I(u_s) - mean) (I(u_s) - mean)^T                          (spread over the states)
lambda = c^T N c / c^T D c is the drift of the functional relative to its spread over the data: the within/between
ratio ConservNet minimises with a network (Ha, Jeong, Phys. Rev. Research 3, L042035, 2021), here solved exactly in a
linear class as one generalised eigenproblem; the whole ranked spectrum is kept. Total derivatives integrate to zero
on the torus and would enter as 0/0 directions; the quotient basis removes them.

Functionals are evaluated spectrally on zero-padded grids, so products up to the padding's degree are alias-free.
"""

import numpy as np
from scipy.linalg import eigh

import jets as J


# ---------------------------------------------------------------------------------------------------------------------
# evaluation on periodic grids

def derivative_stack(u, L, kmax, pad=4):
    """[kmax + 1, ..., pad * Nx]: d_x^k u, spectral, zero-padded by `pad` (u [..., Nx], periodic of length L)."""
    Nx = u.shape[-1]
    M = pad * Nx
    uh = np.fft.fft(u, axis=-1)
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=L / Nx)
    # zero padding: keep |k| < Nx/2, drop the Nyquist mode (its derivative has no real-valued meaning)
    pos = np.arange(1, Nx // 2)
    out = np.empty((kmax + 1,) + u.shape[:-1] + (M,))
    for n in range(kmax + 1):
        mul = (1j * k) ** n
        vh = np.zeros(u.shape[:-1] + (M,), dtype=complex)
        vh[..., 0] = (uh[..., 0] * mul[0])
        vh[..., pos] = uh[..., pos] * mul[pos]
        vh[..., M - pos] = uh[..., Nx - pos] * mul[Nx - pos]
        out[n] = np.real(np.fft.ifft(vh, axis=-1)) * pad
    return out


def functionals(u, L, basis, pad=4, chunk=256):
    """I[i, ...] = int rho_i(u) dx for monomials rho_i (multisets of derivative orders), u [..., Nx]."""
    kmax = max(max(ks) for ks in basis)
    lead = u.shape[:-1]
    flat = u.reshape(-1, u.shape[-1])
    out = np.empty((len(basis), flat.shape[0]))
    for a in range(0, flat.shape[0], chunk):
        D = derivative_stack(flat[a:a + chunk], L, kmax, pad)
        for i, ks in enumerate(basis):
            f = np.ones(D.shape[1:])
            for k in ks:
                f = f * D[k]
            out[i, a:a + chunk] = L * f.mean(-1)
    return out.reshape((len(basis),) + lead)


def functional_rates(u, ut, L, basis, pad=4, chunk=256):
    """dI_i/dt = int sum_j (prod_{l != j} u_{k_l}) d_x^{k_j} u_t dx for monomials rho_i, given u_t (u, ut [..., Nx])."""
    kmax = max(max(ks) for ks in basis)
    lead = u.shape[:-1]
    fu, ft = u.reshape(-1, u.shape[-1]), ut.reshape(-1, ut.shape[-1])
    out = np.empty((len(basis), fu.shape[0]))
    for a in range(0, fu.shape[0], chunk):
        D = derivative_stack(fu[a:a + chunk], L, kmax, pad)
        Dt = derivative_stack(ft[a:a + chunk], L, kmax, pad)
        for i, ks in enumerate(basis):
            acc = np.zeros(D.shape[1:])
            for j in range(len(ks)):
                f = Dt[ks[j]].copy()
                for l, k in enumerate(ks):
                    if l != j:
                        f = f * D[k]
                acc += f
            out[i, a:a + chunk] = L * acc.mean(-1)
    return out.reshape((len(basis),) + lead)


def density_modes(fields_fn, u, L, M, chunk=256):
    """Fourier coefficients int f e^{-i 2 pi m x / L} dx, m = 1..M, of density fields: fields_fn(u) -> [p, S, Mpad]
    on a padded periodic grid; u [S, Nx]; returns [p, S, M]."""
    out = []
    for a in range(0, len(u), chunk):
        f = fields_fn(u[a:a + chunk])
        out.append(np.fft.fft(f, axis=-1)[..., 1:M + 1] * L / f.shape[-1])
    return np.concatenate(out, 1)


def local_fields(basis, L, pad=4):
    """fields_fn for jet monomials (multisets): u [S, Nx] -> [p, S, pad * Nx]."""
    def fn(u):
        kmax = max(max(ks) for ks in basis)
        D = derivative_stack(u, L, kmax, pad)
        out = []
        for ks in basis:
            f = np.ones(D.shape[1:])
            for k in ks:
                f = f * D[k]
            out.append(f)
        return np.stack(out)
    return fn


def bump(n, p=4):
    """(psi, dpsi/ds) of (1 - s^2)^p on n points s in [-1, 1] (WSINDy's test function family)."""
    s = np.linspace(-1, 1, n)
    return (1 - s ** 2) ** p, -2 * p * s * (1 - s ** 2) ** (p - 1)


def weak_flux(rho_modes, flux_modes, ts, L, width, stride, p=4):
    """Least-squares flux coefficients b of rho_t + (sum_n b_n J_n)_x = 0 in weak form, with test functions
    psi_l(t) e^{i k x}, k = 2 pi m / L: i k int J^_n psi dt = int rho^ psi' dt (integration by parts in t, so neither u_t
    nor rho_t is needed). rho_modes [B, Nt, M], flux_modes [q, B, Nt, M] (density_modes along each trajectory), ts [Nt]
    uniform; psi of `width` snapshots every `stride`. Returns (b, relative residual, rows)."""
    Nt, M = rho_modes.shape[1], rho_modes.shape[2]
    dt = ts[1] - ts[0]
    psi, dpsi = bump(width, p)
    h = (width - 1) * dt / 2
    w = np.full(width, dt)
    w[[0, -1]] = dt / 2
    k = 2 * np.pi * np.arange(1, M + 1) / L
    A, r = [], []
    for a in range(0, Nt - width + 1, stride):
        sl = slice(a, a + width)
        lhs = 1j * k[None, None, :] * np.einsum("j,qbjm->qbm", w * psi, flux_modes[:, :, sl])
        rhs = np.einsum("j,bjm->bm", w * dpsi / h, rho_modes[:, sl])
        A.append(lhs.reshape(lhs.shape[0], -1))
        r.append(rhs.ravel())
    A = np.concatenate(A, 1)
    r = np.concatenate(r)
    A = np.concatenate([A.real, A.imag], 1).T
    r = np.concatenate([r.real, r.imag])
    s = np.linalg.norm(A, axis=0)
    s = np.where(s > 0, s, 1.0)
    b = np.linalg.lstsq(A / s, r, rcond=None)[0] / s
    return b, float(np.linalg.norm(A @ b - r) / np.linalg.norm(r)), A.shape[0]


# ---------------------------------------------------------------------------------------------------------------------
# pencil, spectrum, readouts

def pencil_series(I, starts, K):
    """N, D from functionals along trajectories I [p, B, Nt] (the exact flow): windows [s, s + K] at the starts."""
    d, base = [], []
    for s in starts:
        d.append((I[:, :, s + 1:s + K + 1] - I[:, :, s:s + 1]).reshape(I.shape[0], -1))
        base.append(I[:, :, s])
    d = np.concatenate(d, 1)
    base = np.concatenate(base, 1)
    c = base - base.mean(1, keepdims=True)
    return d @ d.T, c @ c.T, d, c


def pencil_lagdiff(I, K):
    """Noise-corrected pencil for noisy snapshots: N = sum_s d_K d_K^T - d_1 d_1^T over every start s, d_k the lag-k
    increment. Noise white in time adds the same 2 Sigma_eta to both terms (errors in variables), while the drift of a
    non-conserved functional grows with the lag; N is not semidefinite, the count uses |lambda|."""
    p, B, Nt = I.shape
    N = np.zeros((p, p))
    base = []
    for s in range(Nt - K):
        dA = I[:, :, s + K] - I[:, :, s]
        dB = I[:, :, s + 1] - I[:, :, s]
        N += dA @ dA.T - dB @ dB.T
        base.append(I[:, :, s])
    c = np.concatenate(base, 1)
    c = c - c.mean(1, keepdims=True)
    return N, c @ c.T


def pencil_weak(I, width, dt, p=1, stride=1, correct=True):
    """Weak-form pencil: g_w = int psi_w'(t) I dt = -int psi_w dI/dt dt over windows of `width` snapshots every
    `stride` (psi = (1 - s^2)^p; p = 1 weighs the snapshots as a least-squares slope does), N = sum_w g_w g_w^T. The
    integral of psi' vanishes, so a conserved functional gives g = 0 whatever its value, and white noise in time enters
    with weight sum_j a_j^2 instead of 2 for an increment. correct: minus that white-noise share, Sigma_eta from lag-1
    increments (N indefinite, the count uses |lambda|). D: spread over the window starts. I [p, B, Nt]."""
    pn, B, Nt = I.shape
    _, dpsi = bump(width, p)
    h = (width - 1) * dt / 2
    w = np.full(width, dt)
    w[[0, -1]] = dt / 2
    a = w * dpsi / h
    N = np.zeros((pn, pn))
    base = []
    for s in range(0, Nt - width + 1, stride):
        g = np.einsum("j,pbj->pb", a, I[:, :, s:s + width])
        N += g @ g.T
        base.append(I[:, :, s])
    if correct:
        d1 = (I[:, :, 1:] - I[:, :, :-1]).reshape(pn, -1)
        N -= len(base) * B * np.sum(a ** 2) * (d1 @ d1.T) / d1.shape[1] / 2
    c = np.concatenate(base, 1)
    c = c - c.mean(1, keepdims=True)
    return N, c @ c.T


def noise_detected(u, tol=1e-20):
    """Noise floor test: median power over the top quarter of wavenumbers relative to the peak power (clean spectral
    data sit at round-off, about 1e-33; noise of 1e-3 near 1e-9). u [B, Nx, Nt]. Returns (detected, ratio)."""
    vh = np.fft.fft(u, axis=1)
    P = (np.abs(vh) ** 2).mean(axis=(0, 2))
    kk = np.abs(np.fft.fftfreq(u.shape[1], 1.0 / u.shape[1]))
    r = float(np.median(P[kk > 0.75 * kk.max()]) / P.max())
    return r > tol, r


def variance_ratio(y, K):
    """Lag-K over lag-1 increment energy of the series y [B, Nt], over all starts s < Nt - K: about 1 for white noise
    on a constant, about K^2 for a steady drift."""
    S = y.shape[1] - K
    return float(((y[:, K:K + S] - y[:, :S]) ** 2).sum() / ((y[:, 1:S + 1] - y[:, :S]) ** 2).sum())


def vr_pvalue(y, K, rng, M=10000, chunk=1000):
    """Variance ratio of y and P(VR_null >= VR) for white noise with y's per-trajectory lag-1 variances (Monte Carlo,
    M draws in chunks)."""
    vr = variance_ratio(y, K)
    B, Nt = y.shape
    S = Nt - K
    sig = np.sqrt(((y[:, 1:] - y[:, :-1]) ** 2).mean(1) / 2)
    hits = 0
    for m in range(0, M, chunk):
        e = rng.standard_normal((min(chunk, M - m), B, Nt)) * sig[None, :, None]
        null = ((e[:, :, K:K + S] - e[:, :, :S]) ** 2).sum((1, 2)) / ((e[:, :, 1:S + 1] - e[:, :, :S]) ** 2).sum((1, 2))
        hits += int((null >= vr).sum())
    return vr, hits / M


def imhof_sf(w, h=0.02, tail=45.0, chunk=256):
    """P(sum_k w_k chi2_1 > 0) for real weights w (Imhof 1961): 1/2 + (1/pi) int sin(theta)/rho over t = log u, by the
    trapezoid rule with step h, from where theta is below 1e-16 to where rho exceeds exp(tail). Absolute floor about
    1e-13; inaccurate when a few weights carry the variance and many tiny ones the mean (not the count's forms)."""
    w = np.asarray(w, float).ravel()
    w = w / np.abs(w).max()
    w = w[np.abs(w) > 1e-15]
    t0, t1 = np.log(1e-16 / np.abs(w).sum()), 0.0
    while 0.25 * np.log1p((w * np.exp(t1)) ** 2).sum() < tail:
        t1 += 0.5
    t = np.arange(t0, t1 + h, h)
    acc = 0.0
    for i in range(0, len(t), chunk):
        x = w[None, :] * np.exp(t[i:i + chunk])[:, None]
        acc += float(np.sum(np.sin(0.5 * np.arctan(x).sum(1)) * np.exp(-0.25 * np.log1p(x * x).sum(1))))
    return float(min(1.0, max(0.0, 0.5 + acc * h / np.pi)))


_FORMS = {}


def _vr_forms(Nt, K):
    """Matrices of variance_ratio's numerator and denominator as quadratic forms of one trajectory (cached)."""
    key = ("vr", Nt, K)
    if key not in _FORMS:
        S = Nt - K
        out = []
        for lag in (K, 1):
            D = np.zeros((S, Nt))
            D[np.arange(S), np.arange(S) + lag] = 1.0
            D[np.arange(S), np.arange(S)] -= 1.0
            out.append(D.T @ D)
        _FORMS[key] = tuple(out)
    return _FORMS[key]


def _weak_forms(Nt, a):
    """Matrices of weak_ratio's numerator and denominator as quadratic forms of one trajectory (cached)."""
    key = ("weak", Nt, a.tobytes())
    if key not in _FORMS:
        W, S = len(a), Nt - len(a) + 1
        G = np.zeros((S, Nt))
        for s in range(S):
            G[s, s:s + W] = a
        D = np.diff(np.eye(Nt), axis=0)
        _FORMS[key] = (G.T @ G, D.T @ D * S * float((a ** 2).sum()) / (2.0 * (Nt - 1)))
    return _FORMS[key]


def _ratio_sf(A, B, r, y):
    """P(z'Az / z'Bz >= r) summed over trajectories, each trajectory's noise white with y's lag-1 variance."""
    sig2 = ((y[:, 1:] - y[:, :-1]) ** 2).mean(1) / 2
    return imhof_sf(np.outer(sig2, np.linalg.eigvalsh(A - r * B)))


def vr_pvalue_exact(y, K):
    """variance_ratio of y and the exact P(VR_null >= VR) under vr_pvalue's null (Imhof)."""
    vr = variance_ratio(y, K)
    return vr, _ratio_sf(*_vr_forms(y.shape[1], K), vr, y)


def weak_pvalue_exact(y, a):
    """weak_ratio of y and the exact P(ratio_null >= ratio) under weak_pvalue's null (Imhof)."""
    wr = weak_ratio(y, a)
    return wr, _ratio_sf(*_weak_forms(y.shape[1], a), wr, y)


_TRAJ_NULL = {}


def variance_ratio_traj(y, K):
    """Per-trajectory variance ratio: mean over trajectories of mean_{s < Nt-K} (y(s+K) - y(s))^2 / (2 v_b), v_b from
    all lag-1 increments of trajectory b. About 1 for white noise on a constant whatever each trajectory's noise level:
    every trajectory weighs the same, and a trend of the noise variance over the record does not bias it."""
    S = y.shape[1] - K
    v = ((y[:, 1:] - y[:, :-1]) ** 2).mean(1) / 2
    return float((((y[:, K:K + S] - y[:, :S]) ** 2).mean(1) / (2 * np.maximum(v, 1e-300))).mean())


def vr_traj_null(B, Nt, K, M=100000, chunk=1000, seed=0):
    """Sorted null sample of variance_ratio_traj for white noise (it depends on B, Nt and K only); cached."""
    key = (B, Nt, K, M, seed)
    if key not in _TRAJ_NULL:
        rng = np.random.default_rng(seed)
        S = Nt - K
        out = []
        for m in range(0, M, chunk):
            e = rng.standard_normal((min(chunk, M - m), B, Nt))
            v = ((e[:, :, 1:] - e[:, :, :-1]) ** 2).mean(2) / 2
            out.append((((e[:, :, K:K + S] - e[:, :, :S]) ** 2).mean(2) / (2 * v)).mean(1))
        _TRAJ_NULL[key] = np.sort(np.concatenate(out))
    return _TRAJ_NULL[key]


def noise_count(lam, V, I, K, rng, alpha=1e-3, floor=1e-6, cap=24, rule="pooled", exact=False):
    """Noise-aware count: walk the eigenvectors in the pencil's order; a direction counts as conserved if |lambda| <=
    floor or the variance ratio of c.I (I [p, B, Nt]) is consistent with white noise at level alpha; the count stops at
    the first failure. rule 'pooled': variance_ratio with vr_pvalue's Monte Carlo null; 'traj': variance_ratio_traj with
    the cached null of vr_traj_null; with exact, vr_pvalue_exact replaces the Monte Carlo. Returns (count, [(index,
    |lambda|, VR or None, p or None)])."""
    detail = []
    for i in range(min(len(lam), V.shape[1], cap + 1)):
        if abs(lam[i]) <= floor:
            detail.append((i, float(abs(lam[i])), None, None))
            continue
        y = np.einsum("p,pbt->bt", V[:, i], I)
        if rule == "traj":
            vr = variance_ratio_traj(y, K)
            nl = vr_traj_null(y.shape[0], y.shape[1], K)
            pv = float(1.0 - np.searchsorted(nl, vr, side="left") / len(nl))
        else:
            vr, pv = vr_pvalue_exact(y, K) if exact else vr_pvalue(y, K, rng)
        detail.append((i, float(abs(lam[i])), vr, pv))
        if pv < alpha:
            return i, detail
    return len(detail), detail


def noise_count_twocut(lam, V, I, I2, K, rng, alpha=1e-3, floor=1e-6, cap=24, g=1.2):
    """noise_count with a second, shallower low-pass against the cut's truncation drift. The pencil (lam, V) and I
    [p, B, Nt] come from the deep cut, I2 from the same data at the shallow cut. A direction that fails the white-noise
    test on c.I still counts as conserved if c.I2 passes it and the shallow cut raised the direction's white variance
    (mean squared lag-1 increment) at most g times, so that the pass is not bought with lost power. Returns (count,
    [(index, |lambda|, VR, p, VR2, p2, noise ratio, drift ratio)]); the drift ratio (lag-K minus lag-1 mean square,
    shallow over deep) is reported only."""
    detail = []
    S = I.shape[2] - K
    for i in range(min(len(lam), V.shape[1], cap + 1)):
        if abs(lam[i]) <= floor:
            detail.append((i, float(abs(lam[i])), None, None, None, None, None, None))
            continue
        y = np.einsum("p,pbt->bt", V[:, i], I)
        vr, pv = vr_pvalue(y, K, rng)
        if pv >= alpha:
            detail.append((i, float(abs(lam[i])), vr, pv, None, None, None, None))
            continue
        y2 = np.einsum("p,pbt->bt", V[:, i], I2)
        vr2, pv2 = vr_pvalue(y2, K, rng)
        w = ((y[:, 1:S + 1] - y[:, :S]) ** 2).mean()
        w2 = ((y2[:, 1:S + 1] - y2[:, :S]) ** 2).mean()
        ratio = float(w2 / w)
        detail.append((i, float(abs(lam[i])), vr, pv, vr2, pv2, ratio, float(ratio * (vr2 - 1.0) / (vr - 1.0))))
        if not (pv2 >= alpha and ratio <= g):
            return i, detail
    return len(detail), detail


def noise_count_shallow(lam2, V2, I2, I, K, rng, alpha=1e-3, alpha_accept=1e-2, floor=1e-6, cap=24, g=1.2,
                        exact=False):
    """Noise-aware count on the shallow-cut pencil (lam2, V2 from I2) with a power guard. A direction counts as conserved
    if |lambda| <= floor, or c.I2 passes the white-noise test at alpha and either passes it clearly (p >= alpha_accept)
    with the shallow cut raising its white variance over the deep series c.I (I [p, B, Nt]) at most g times, or c.I
    passes the test too; the count stops at the first failure (exact: vr_pvalue_exact). Returns (count, [(index,
    |lambda|, VR2, p2, noise ratio, VR or None, p or None)])."""
    detail = []
    S = I.shape[2] - K
    for i in range(min(len(lam2), V2.shape[1], cap + 1)):
        if abs(lam2[i]) <= floor:
            detail.append((i, float(abs(lam2[i])), None, None, None, None, None))
            continue
        y2 = np.einsum("p,pbt->bt", V2[:, i], I2)
        vr2, pv2 = vr_pvalue_exact(y2, K) if exact else vr_pvalue(y2, K, rng)
        y = np.einsum("p,pbt->bt", V2[:, i], I)
        ratio = float(((y2[:, 1:S + 1] - y2[:, :S]) ** 2).mean() / ((y[:, 1:S + 1] - y[:, :S]) ** 2).mean())
        if pv2 < alpha:
            detail.append((i, float(abs(lam2[i])), vr2, pv2, ratio, None, None))
            return i, detail
        if ratio <= g and pv2 >= alpha_accept:
            detail.append((i, float(abs(lam2[i])), vr2, pv2, ratio, None, None))
            continue
        vr, pv = vr_pvalue_exact(y, K) if exact else vr_pvalue(y, K, rng)
        detail.append((i, float(abs(lam2[i])), vr2, pv2, ratio, vr, pv))
        if pv < alpha:
            return i, detail
    return len(detail), detail


def weak_weights(width, dt, p=1):
    """pencil_weak's window weights a_j (dt psi'(t_j) / h, trapezoid ends): sum_j a_j y_j is the series' smoothed time
    derivative over the window, zero for a constant."""
    _, dpsi = bump(width, p)
    w = np.full(width, dt)
    w[[0, -1]] = dt / 2
    return w * dpsi / ((width - 1) * dt / 2)


def windowed(y, a):
    """sum_j a_j y[..., s + j] for every window start s (correlation by zero-padded FFT along the last axis)."""
    Nt, W = y.shape[-1], len(a)
    nfft = 1 << (Nt + W - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(y, nfft) * np.conj(np.fft.rfft(a, nfft)), nfft)[..., :Nt - W + 1]


def weak_ratio(y, a):
    """Weak-form white-noise statistic of y [B, Nt]: the energy of the windowed derivatives g_bs = sum_j a_j y_b(s + j)
    over every window start, over its white-noise expectation (per-trajectory variance from lag-1 increments); about 1
    for white noise on a constant, large for a drift that is smooth over the window."""
    g = windowed(y, a)
    s2 = ((y[:, 1:] - y[:, :-1]) ** 2).mean(1) / 2
    return float((g ** 2).sum() / (s2.sum() * g.shape[1] * (a ** 2).sum()))


def weak_pvalue(y, a, rng, M=10000, chunk=200):
    """weak_ratio of y and P(ratio_null >= ratio) for white noise with y's per-trajectory lag-1 variances (Monte Carlo,
    the null's variances re-estimated from each draw)."""
    wr = weak_ratio(y, a)
    B, Nt = y.shape
    sig = np.sqrt(((y[:, 1:] - y[:, :-1]) ** 2).mean(1) / 2)
    hits = 0
    for m in range(0, M, chunk):
        e = rng.standard_normal((min(chunk, M - m), B, Nt)) * sig[None, :, None]
        g = windowed(e, a)
        s2 = ((e[:, :, 1:] - e[:, :, :-1]) ** 2).mean(2) / 2
        hits += int(((g ** 2).sum((1, 2)) / (s2.sum(1) * g.shape[2] * (a ** 2).sum()) >= wr).sum())
    return wr, hits / M


def weak_check(lam, V, k, I2, a, rng, alpha=1e-3, floor=1e-6, M=10000, exact=False):
    """How many of a pencil's first k accepted directions also pass the weak-form white-noise test on the shallow-cut
    series c.I2, walking in order and stopping at the first failure (|lambda| <= floor exempt; exact:
    weak_pvalue_exact). Returns (count, [(index, ratio, p)])."""
    detail = []
    for i in range(k):
        if abs(lam[i]) <= floor:
            detail.append((i, None, None))
            continue
        y = np.einsum("p,pbt->bt", V[:, i], I2)
        wr, pw = weak_pvalue_exact(y, a) if exact else weak_pvalue(y, a, rng, M=M)
        detail.append((i, wr, pw))
        if pw < alpha:
            return i, detail
    return k, detail


def noise_lowpass(u, factor=10.0):
    """Zero the Fourier modes from the first wavenumber whose mean power (over trajectories and snapshots) falls below
    `factor` times the noise plateau (median power over the top quarter of wavenumbers); u [B, Nx, Nt]. Returns the
    filtered data and the cut wavenumber (None: no mode below the threshold)."""
    vh = np.fft.fft(u, axis=1)
    P = (np.abs(vh) ** 2).mean(axis=(0, 2))
    kk = np.abs(np.fft.fftfreq(u.shape[1], 1.0 / u.shape[1]))
    plateau = np.median(P[kk > 0.75 * kk.max()])
    below = [k for k in np.unique(kk) if k > 0 and P[kk == k].mean() < factor * plateau]
    if not below:
        return u, None
    kc = min(below)
    return np.real(np.fft.ifft(vh * (kk < kc)[None, :, None], axis=1)), int(kc)


def noise_lowpass_raised(u, factor=10.0, own=False):
    """noise_lowpass with a per-trajectory raised cut: a trajectory keeps its modes below the first wavenumber, at or
    above the global cut, where its own power (mean over snapshots) is below `factor` times the plateau (all modes if
    none is): the global plateau, or with `own` the trajectory's own (median power over its top quarter of wavenumbers;
    corrupt.py scales each trajectory's noise by its spread). Returns the filtered data, the global cut and the
    per-trajectory cuts (None, None: no cut)."""
    vh = np.fft.fft(u, axis=1)
    pw = np.abs(vh) ** 2
    P, Pb = pw.mean(axis=(0, 2)), pw.mean(axis=2)
    kk = np.abs(np.fft.fftfreq(u.shape[1], 1.0 / u.shape[1]))
    plateau = np.median(P[kk > 0.75 * kk.max()])
    ks = np.unique(kk)[1:]
    below = [k for k in ks if P[kk == k].mean() < factor * plateau]
    if not below:
        return u, None, None
    kc = min(below)
    up = ks[ks >= kc]
    ref = np.median(Pb[:, kk > 0.75 * kk.max()], axis=1) if own else np.full(len(Pb), plateau)
    low = np.stack([Pb[:, kk == k].mean(1) < factor * ref for k in up], 1)
    kcb = np.where(low.any(1), up[np.argmax(low, 1)], ks.max() + 1).astype(int)
    return np.real(np.fft.ifft(vh * (kk[None, :] < kcb[:, None])[:, :, None], axis=1)), int(kc), kcb


def pencil_rollouts(I0, Ik):
    """N, D from functionals of start states I0 [p, S] and of their images Ik [p, S, K] (a learned operator)."""
    d = (Ik - I0[:, :, None]).reshape(I0.shape[0], -1)
    c = I0 - I0.mean(1, keepdims=True)
    return d @ d.T, c @ c.T, d, c


def solve(N, D, ridge=1e-12):
    """Ascending generalised eigenpairs of (N, D) after diagonal scaling; eigenvectors in the original coordinates,
    normalised to c^T D c = 1."""
    s = np.sqrt(np.clip(np.diag(D), 1e-300, None))
    Nn, Dn = N / np.outer(s, s), D / np.outer(s, s)
    lam, V = eigh(Nn, Dn + ridge * np.eye(len(s)))
    return lam, V / s[:, None]


OWN_FLOOR = 1e-6       # drift below 0.1 % of the spread (squared: 1e-6) counts as exact, as FINS's own count


def own_count(lam, floor=OWN_FLOOR, cap=None):
    """Number of conserved directions: the k at the largest ratio lam[k] / lam[k - 1] after clipping at `floor`
    (FINS's own count; without the floor round-off zeros make the largest ratio)."""
    lam = np.asarray(lam, dtype=float)
    cap = len(lam) - 1 if cap is None else min(cap, len(lam) - 1)
    lo = np.maximum(lam, floor)
    r = lo[1:cap + 1] / lo[:cap]
    return int(np.argmax(r)) + 1, float(r.max())


def grade_readout(V, ranks, D):
    """Homogeneous components of a discovered span: eigenpairs of the rank operator diag(ranks) projected onto span(V)
    (least squares in the coordinates scaled by sqrt(diag D)). The true span is a direct sum of homogeneous parts (the
    flow commutes with the scaling), so the eigenvalues sit on ranks and the eigenvectors are single densities.
    Returns (ranks read, eigenvectors as columns, residual of the invariance per eigenvector)."""
    s = np.sqrt(np.clip(np.diag(D), 1e-300, None))
    Vs = V * s[:, None]
    RVs = np.asarray(ranks, float)[:, None] * Vs
    P = np.linalg.lstsq(Vs, RVs, rcond=None)[0]
    r, W = np.linalg.eig(P)
    o = np.argsort(r.real)
    r, W = r.real[o], W[:, o].real
    out = V @ W
    res = np.linalg.norm(RVs @ W - (Vs @ W) * r[None, :], axis=0) / np.linalg.norm(Vs @ W, axis=0)
    return r, out, res


def _metric_root(M):
    """(diagonal scale, root of the unit-diagonal metric): the D metric spans many orders between densities, so
    angles are taken after scaling to unit diagonal."""
    sc = np.sqrt(np.clip(np.diag(M), 1e-300, None))
    w, Q = np.linalg.eigh(M / np.outer(sc, sc))
    return sc, Q @ np.diag(np.sqrt(np.clip(w, 0, None))) @ Q.T


def _orth(X, tol=1e-12):
    """Orthonormal basis of span(X) by SVD with a relative cut on unit columns (zero or dependent columns contribute
    nothing). Columns are normalised first: the true densities' norms span more than the cut on noisy data (42 to
    6e14 on n1e-2/fins_kdv_s50), and the unnormalised cut dropped three of seven (fixed 06.11)."""
    if X.shape[1] == 0:
        return X
    n = np.linalg.norm(X, axis=0)
    X = X[:, n > 0] / n[n > 0]
    if X.shape[1] == 0:
        return X
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > tol * s.max()]


def missing(V, Vtrue, M):
    """k_true - sum cos^2 of the principal angles between span(V) and span(Vtrue) in the metric M (the D metric makes
    the score independent of the basis), computed after diagonal scaling with SVD bases. The registered computation of
    05.11 (missing_unscaled) orthonormalised in the unscaled metric, where the Gram of the true densities spans about
    16 orders: float64 lost orthonormality and the 1e-14 cut dropped directions."""
    if Vtrue.shape[1] == 0:
        return 0.0, np.zeros(0)
    sc, R = _metric_root(M)
    A = _orth(R @ (V * sc[:, None]))
    B = _orth(R @ (Vtrue * sc[:, None]))
    if A.shape[1] == 0:
        return float(Vtrue.shape[1]), np.zeros(Vtrue.shape[1])
    s = np.clip(np.linalg.svd(A.T @ B, compute_uv=False), 0, 1)
    return float(Vtrue.shape[1] - np.sum(s ** 2)), s


def missing_unscaled(V, Vtrue, M):
    """The registered computation (05.11): eigen-orthonormalisation in the unscaled metric with a 1e-14 relative cut,
    which drops directions of small spread when the densities' spreads differ by many orders. Kept to reproduce the
    registered verdicts."""
    def orth(X):
        if X.shape[1] == 0:
            return X
        w, Q = np.linalg.eigh(X.T @ M @ X)
        keep = w > w.max() * 1e-14
        return X @ (Q[:, keep] / np.sqrt(w[keep]))
    A, B = orth(V), orth(Vtrue)
    if A.shape[1] == 0 or B.shape[1] == 0:
        return float(B.shape[1]), np.zeros(B.shape[1])
    s = np.linalg.svd(A.T @ M @ B, compute_uv=False)
    s = np.clip(s, 0, 1)
    return float(B.shape[1] - np.sum(s ** 2)), s


def containment(V, v, M):
    """Share of one vector v inside span(V) in the metric M: |P v|^2 / |v|^2 (scaled, SVD basis)."""
    sc, R = _metric_root(M)
    A = _orth(R @ (V * sc[:, None]))
    b = R @ (v * sc)
    p = A.T @ b
    return float(p @ p / (b @ b))


def normalise_density(c, basis):
    """Scale coefficients so the density's highest-rank, highest-order monomial has coefficient 1 (display only)."""
    j = max(range(len(basis)), key=lambda i: (abs(c[i]) > 1e-8 * np.abs(c).max(), basis[i][-1], len(basis[i])))
    return c / c[j]


def as_expression(c, basis, digits=4):
    terms = []
    for ci, ks in zip(c, basis):
        if abs(ci) > 10 ** (-digits) * np.abs(c).max():
            terms.append(f"{ci:+.{digits}g} {J.pretty(J.monomial(ks))}")
    return " ".join(terms)
