"""Transport defect of candidate symmetries on the tracer, pseudo-spectral vorticity/tracer solver with tangent-linear RK4."""
import json
import sys

import numpy as np

L_BOX, N_GRID, KAPPA = 16.0, 128, 0.05
T0, HORIZON = 0.5, 0.4
INTERIOR = 5.0


def _bump(s):
    return np.where(s > 0, np.exp(-1.0 / np.where(s > 0, s, 1.0)), 0.0)


def smooth_step(s):
    """C-infinity step: 0 at s<=0, 1 at s>=1."""
    return _bump(s) / (_bump(s) + _bump(1.0 - s))


class Solver:
    def __init__(self, beta, n=N_GRID, box=L_BOX, kappa=KAPPA, dealias=True):
        self.n, self.beta, self.kappa = n, beta, kappa
        x = -box / 2 + box * np.arange(n) / n
        self.X, self.Y = np.meshgrid(x, x, indexing='ij')
        k = 2 * np.pi / box * np.fft.fftfreq(n, 1.0 / n)
        self.KX, self.KY = np.meshgrid(k, k, indexing='ij')
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.K2inv = np.where(self.K2 > 0, 1.0 / np.where(self.K2 > 0, self.K2, 1.0), 0.0)
        kmax = np.abs(k).max()
        self.mask = ((np.abs(self.KX) < 2.0 / 3.0 * kmax) & (np.abs(self.KY) < 2.0 / 3.0 * kmax)).astype(float) \
            if dealias else np.ones_like(self.K2)
        r = np.maximum(np.abs(self.X), np.abs(self.Y))
        self.window = smooth_step(np.clip((7.5 - r) / 1.5, 0.0, 1.0))
        self.interior = (r <= INTERIOR)

    fft = staticmethod(np.fft.fft2)

    @staticmethod
    def ifft(a):
        return np.fft.ifft2(a).real

    def vel(self, qh):
        ph = -qh * self.K2inv
        return self.ifft(-1j * self.KY * ph), self.ifft(1j * self.KX * ph)

    def div_flux(self, u, v, f):
        return self.mask * (1j * self.KX * self.fft(u * f) + 1j * self.KY * self.fft(v * f))

    def rhs(self, qh, ch):
        u, v = self.vel(qh)
        q, c = self.ifft(qh), self.ifft(ch)
        qt = -self.div_flux(u, v, q) - self.beta * self.fft(v)
        ct = -self.div_flux(u, v, c) - self.kappa * self.K2 * ch
        return qt, ct

    def jvp(self, qh, ch, dqh, dch, bg=None):
        """Tangent-linear RHS; bg = (gx, gy) is the gradient of an analytic background added to dc."""
        u, v = self.vel(qh)
        du, dv = self.vel(dqh)
        q, c = self.ifft(qh), self.ifft(ch)
        dq, dc = self.ifft(dqh), self.ifft(dch)
        dqt = -self.div_flux(du, dv, q) - self.div_flux(u, v, dq) - self.beta * self.fft(dv)
        dct = -self.div_flux(du, dv, c) - self.div_flux(u, v, dc) - self.kappa * self.K2 * dch
        if bg is not None:
            dct = dct - self.mask * self.fft(self.window * (u * bg[0] + v * bg[1]))
        return dqt, dct

    def step(self, U, dU, dt, bg=None):
        qh, ch = U
        k1 = self.rhs(qh, ch)
        U2 = (qh + 0.5 * dt * k1[0], ch + 0.5 * dt * k1[1])
        k2 = self.rhs(*U2)
        U3 = (qh + 0.5 * dt * k2[0], ch + 0.5 * dt * k2[1])
        k3 = self.rhs(*U3)
        U4 = (qh + dt * k3[0], ch + dt * k3[1])
        k4 = self.rhs(*U4)
        Un = tuple(U[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(2))
        if dU is None:
            return Un, None
        d1 = self.jvp(qh, ch, dU[0], dU[1], bg)
        d2 = self.jvp(*U2, dU[0] + 0.5 * dt * d1[0], dU[1] + 0.5 * dt * d1[1], bg)
        d3 = self.jvp(*U3, dU[0] + 0.5 * dt * d2[0], dU[1] + 0.5 * dt * d2[1], bg)
        d4 = self.jvp(*U4, dU[0] + dt * d3[0], dU[1] + dt * d3[1], bg)
        dUn = tuple(dU[i] + dt / 6 * (d1[i] + 2 * d2[i] + 2 * d3[i] + d4[i]) for i in range(2))
        return Un, dUn

    def integrate(self, U, dU, dt, nsteps, bg=None):
        for _ in range(nsteps):
            U, dU = self.step(U, dU, dt, bg)
        return U, dU

    def characteristic(self, U, t, fld):
        """(Q_q_hat, Q_c_hat) of field fld at state U, time t."""
        qh, ch = U
        qt, ct = self.rhs(qh, ch)
        ph = -qh * self.K2inv
        d = lambda fh, a, b: self.ifft((1j * self.KX) ** a * (1j * self.KY) ** b * fh)
        X, Y = self.X, self.Y
        xi, eta, tau, gxi, geta, chi = fld(X, Y, t, self.ifft(ch))
        Qq = -(xi * d(qh, 1, 0) + eta * d(qh, 0, 1) + tau * self.ifft(qt)) \
            - 2 * (gxi[0] * d(ph, 2, 0) + gxi[1] * d(ph, 1, 1) + geta[0] * d(ph, 1, 1) + geta[1] * d(ph, 0, 2))
        Qc = chi - xi * d(ch, 1, 0) - eta * d(ch, 0, 1) - tau * self.ifft(ct)
        return self.fft(Qq), self.fft(Qc)


Z = 0.0
FIELDS = {
    'd_x': lambda X, Y, t, c: (1.0, Z, Z, (Z, Z), (Z, Z), Z),
    'd_y': lambda X, Y, t, c: (Z, 1.0, Z, (Z, Z), (Z, Z), Z),
    'd_t': lambda X, Y, t, c: (Z, Z, 1.0, (Z, Z), (Z, Z), Z),
    'd_c': lambda X, Y, t, c: (Z, Z, Z, (Z, Z), (Z, Z), np.ones_like(X)),
    'c d_c': lambda X, Y, t, c: (Z, Z, Z, (Z, Z), (Z, Z), c),
    'rotation': lambda X, Y, t, c: (-Y, X, Z, (Z, -1.0), (1.0, Z), Z),
    'S': lambda X, Y, t, c: (X, Y, 2 * t, (1.0, Z), (Z, 1.0), Z),
    'heat boost': lambda X, Y, t, c: (2 * KAPPA * t, Z, Z, (Z, Z), (Z, Z), -X * c),
}
HEAT_SUP = 'heat sup (x^2-y^2) d_c'


def initial_state(sol, seed):
    rng = np.random.default_rng(seed)
    nv = 4
    pos = rng.uniform(-2.5, 2.5, size=(nv, 2))
    wid = rng.uniform(0.8, 1.2, size=nv)
    amp = rng.choice([-1, 1], size=nv) * rng.uniform(0.6, 1.4, size=nv)
    amp[-1] = -np.sum(amp[:-1] * wid[:-1] ** 2) / wid[-1] ** 2
    q = sum(a * np.exp(-((sol.X - p[0]) ** 2 + (sol.Y - p[1]) ** 2) / (2 * w ** 2)) for a, p, w in zip(amp, pos, wid))
    q -= q.mean()
    cx, cy = rng.uniform(-1.0, 1.0, size=2)
    ang = rng.uniform(0, np.pi)
    sa, sb = 1.3, 0.85
    xr = np.cos(ang) * (sol.X - cx) + np.sin(ang) * (sol.Y - cy)
    yr = -np.sin(ang) * (sol.X - cx) + np.cos(ang) * (sol.Y - cy)
    c = np.exp(-xr ** 2 / (2 * sa ** 2) - yr ** 2 / (2 * sb ** 2))
    info = {'vortex_pos': pos.tolist(), 'vortex_amp': amp.tolist(), 'vortex_width': wid.tolist(),
            'tracer_center': [cx, cy], 'tracer_angle': ang, 'c_edge_max': float(np.max(np.abs(c[np.maximum(np.abs(sol.X), np.abs(sol.Y)) > 7.4])))}
    return (sol.fft(q), sol.fft(c)), info


def norm(a, m=None):
    return float(np.sqrt(np.sum(a ** 2))) if m is None else float(np.sqrt(np.sum(a[m] ** 2)))


def defects(beta, seed, dt):
    sol = Solver(beta)
    U0, info = initial_state(sol, seed)
    nsteps = int(round(HORIZON / dt))
    out = {}
    UT = None
    for name, fld in FIELDS.items():
        dU0 = sol.characteristic(U0, T0, fld)
        UT, dUT = sol.integrate(U0, dU0, dt, nsteps)
        QT = sol.characteristic(UT, T0 + HORIZON, fld)
        diff = sol.ifft(dUT[1] - QT[1])
        ref = sol.ifft(QT[1])
        out[name] = {'full': norm(diff) / norm(ref), 'interior': norm(diff, sol.interior) / norm(ref, sol.interior)}
    h = sol.X ** 2 - sol.Y ** 2
    bg = (2 * sol.X, -2 * sol.Y)
    dU0 = (np.zeros_like(U0[0]), np.zeros_like(U0[1]))
    _, dUT = sol.integrate(U0, dU0, dt, nsteps, bg)
    w = sol.ifft(dUT[1])
    out[HEAT_SUP] = {'full': None, 'interior': norm(w, sol.interior) / norm(h, sol.interior)}
    qT = sol.ifft(UT[0])
    info['max_speed_T'] = float(np.max(np.hypot(*sol.vel(UT[0]))))
    info['q_rms_T'] = float(np.sqrt(np.mean(qT ** 2)))
    return out, info


def tl_check(beta, seed, dt, fld_name, eps=1e-4):
    """Tangent-linear vs central difference of the time-T map along Q_V."""
    sol = Solver(beta)
    U0, _ = initial_state(sol, seed)
    nsteps = int(round(HORIZON / dt))
    dU0 = sol.characteristic(U0, T0, FIELDS[fld_name])
    _, dUT = sol.integrate(U0, dU0, dt, nsteps)
    Up = sol.integrate((U0[0] + eps * dU0[0], U0[1] + eps * dU0[1]), None, dt, nsteps)[0]
    Um = sol.integrate((U0[0] - eps * dU0[0], U0[1] - eps * dU0[1]), None, dt, nsteps)[0]
    fd = sol.ifft((Up[1] - Um[1]) / (2 * eps))
    tl = sol.ifft(dUT[1])
    return norm(fd - tl) / norm(tl)


if __name__ == '__main__':
    out_path = sys.argv[1]
    res = {}
    for seed in (0, 1):
        for beta in (0.0, 0.5):
            for dt in (0.025, 0.0125):
                key = f'seed{seed}_beta{beta}_dt{dt}'
                res[key], info = defects(beta, seed, dt)
                res[key + '_info'] = info
                print(key, json.dumps({k: (round(v['full'], 12) if v['full'] is not None else None,
                                           float(f"{v['interior']:.4e}")) for k, v in res[key].items()}), flush=True)
    for fld in ('rotation', 'S', 'heat boost'):
        e = tl_check(0.5, 0, 0.025, fld)
        res[f'tl_vs_fd_{fld}'] = e
        print(f'tangent-linear vs central difference ({fld}, beta=0.5, eps=1e-4): rel diff {e:.3e}', flush=True)
    with open(out_path, 'w') as fh:
        json.dump(res, fh, indent=1)
