"""Diagnostics for the beta=0 rotation/S floor: box size, resolution, dealiasing, point-wise check of Q at t0."""
import json
import sys

import numpy as np

import transport_defect as T


def run(beta, seed, dt, n, box, dealias, fields=('rotation', 'S', 'heat boost')):
    sol = T.Solver(beta, n=n, box=box, dealias=dealias)
    U0, _ = T.initial_state(sol, seed)
    nsteps = int(round(T.HORIZON / dt))
    out = {}
    for name in fields:
        fld = T.FIELDS[name]
        dU0 = sol.characteristic(U0, T.T0, fld)
        UT, dUT = sol.integrate(U0, dU0, dt, nsteps)
        QT = sol.characteristic(UT, T.T0 + T.HORIZON, fld)
        out[name] = T.norm(sol.ifft(dUT[1] - QT[1])) / T.norm(sol.ifft(QT[1]))
    return out


def finite_rotation_check(seed, n=128, box=16.0, eps=1e-4):
    """Q_q, Q_c at t0 for rotation vs finite difference of analytically rotated initial data."""
    sol = T.Solver(0.0, n=n, box=box)
    U0, _ = T.initial_state(sol, seed)
    X0, Y0 = sol.X.copy(), sol.Y.copy()
    res = []
    for s in (+1, -1):
        a = s * eps
        sol.X = np.cos(a) * X0 + np.sin(a) * Y0
        sol.Y = -np.sin(a) * X0 + np.cos(a) * Y0
        res.append(T.initial_state(sol, seed)[0])
    sol.X, sol.Y = X0, Y0
    fdq = sol.ifft((res[0][0] - res[1][0]) / (2 * eps))
    fdc = sol.ifft((res[0][1] - res[1][1]) / (2 * eps))
    Q = sol.characteristic(U0, T.T0, T.FIELDS['rotation'])
    return (T.norm(fdq - sol.ifft(Q[0])) / T.norm(fdq), T.norm(fdc - sol.ifft(Q[1])) / T.norm(fdc))


if __name__ == '__main__':
    res = {}
    print('finite-rotation check of Q at t0 (rel err q, c):', finite_rotation_check(0))
    for seed in (0, 1):
        for (n, box, dealias) in ((128, 16.0, True), (128, 16.0, False), (96, 16.0, True), (128, 24.0, True), (128, 32.0, True)):
            r = run(0.0, seed, 0.025, n, box, dealias)
            key = f'seed{seed}_beta0_n{n}_L{box}_dealias{dealias}'
            res[key] = r
            print(key, {k: f'{v:.4e}' for k, v in r.items()}, flush=True)
    with open(sys.argv[1], 'w') as fh:
        json.dump(res, fh, indent=1)


def beta_box_scan(out_path):
    res = {}
    for seed in (0, 1):
        for box in (16.0, 24.0, 32.0):
            for beta in (0.0, 0.5):
                r = run(beta, seed, 0.025, 128, box, True, fields=('d_t', 'rotation', 'S', 'heat boost'))
                key = f'seed{seed}_beta{beta}_L{box}'
                res[key] = r
                print(key, {k: f'{v:.4e}' for k, v in r.items()}, flush=True)
    with open(out_path, 'w') as fh:
        json.dump(res, fh, indent=1)
