"""Task 2 follow-up: transport defects from the pipeline's cached shielded-vortex states, two lifts of q, two grid conventions."""
import json
import sys

import numpy as np

sys.path.insert(0, '/home/claude/work/verify_A2')
import transport_defect as T  # noqa: E402

CACHE = '/home/claude/work/runsA/cache/tracer_n128_k0.05_traj16_seed4042_{}.npy'
STARTS = [(0, 10), (1, 26)]
SNAP_DT = 0.05
DT = 0.025
W_SCALAR = {'S': -2.0}


def load_state(traj, snap, transpose):
    q = np.array(np.load(CACHE.format('q'), mmap_mode='r')[traj, snap])
    c = np.array(np.load(CACHE.format('c'), mmap_mode='r')[traj, snap])
    if transpose:
        q, c = q.T.copy(), c.T.copy()
    return q, c


def make_solver(beta, centred):
    sol = T.Solver(beta)
    if centred:
        h = T.L_BOX / T.N_GRID
        sol.X = sol.X + h / 2
        sol.Y = sol.Y + h / 2
        r = np.maximum(np.abs(sol.X), np.abs(sol.Y))
        sol.window = T.smooth_step(np.clip((7.5 - r) / 1.5, 0.0, 1.0))
        sol.interior = r <= T.INTERIOR
    return sol


def char_scalar(sol, U, t, name):
    """Scalar lift of q: Q_q = w q - xi q_x - eta q_y - tau q_t; Q_c as before."""
    qh, ch = U
    qt, ct = sol.rhs(qh, ch)
    d = lambda fh, a, b: sol.ifft((1j * sol.KX) ** a * (1j * sol.KY) ** b * fh)
    xi, eta, tau, _, _, chi = T.FIELDS[name](sol.X, sol.Y, t, sol.ifft(ch))
    w = W_SCALAR.get(name, 0.0)
    Qq = w * sol.ifft(qh) - xi * d(qh, 1, 0) - eta * d(qh, 0, 1) - tau * sol.ifft(qt)
    Qc = chi - xi * d(ch, 1, 0) - eta * d(ch, 0, 1) - tau * sol.ifft(ct)
    return sol.fft(Qq), sol.fft(Qc)


def consistency(transpose):
    """Relative mismatch of own beta=0 integration over 0.4 vs the cached snapshot 8 frames later."""
    out = []
    for traj, snap in STARTS:
        sol = make_solver(0.0, False)
        q0, c0 = load_state(traj, snap, transpose)
        q1, c1 = load_state(traj, snap + 8, transpose)
        UT, _ = sol.integrate((sol.fft(q0), sol.fft(c0)), None, DT, 16)
        out.append((T.norm(sol.ifft(UT[0]) - q1) / T.norm(q1 - q0), T.norm(sol.ifft(UT[1]) - c1) / T.norm(c1 - c0)))
    return out


def defects(beta, traj, snap, lift, centred, transpose, dt=DT):
    sol = make_solver(beta, centred)
    q0, c0 = load_state(traj, snap, transpose)
    U0 = (sol.fft(q0), sol.fft(c0))
    t0 = snap * SNAP_DT
    nsteps = int(round(T.HORIZON / dt))
    out = {}
    qdiff = 0.0
    for name, fld in T.FIELDS.items():
        if lift == 'psi':
            charf = lambda U, t: sol.characteristic(U, t, fld)
        else:
            charf = lambda U, t: char_scalar(sol, U, t, name)
        dU0 = charf(U0, t0)
        qdiff = max(qdiff, float(np.max(np.abs(sol.ifft(dU0[0] - sol.characteristic(U0, t0, fld)[0])))))
        UT, dUT = sol.integrate(U0, dU0, dt, nsteps)
        QT = charf(UT, t0 + T.HORIZON)
        out[name] = T.norm(sol.ifft(dUT[1] - QT[1])) / T.norm(sol.ifft(QT[1]))
    h = sol.X ** 2 - sol.Y ** 2
    _, dUT = sol.integrate(U0, (np.zeros_like(U0[0]), np.zeros_like(U0[1])), dt, nsteps, (2 * sol.X, -2 * sol.Y))
    out[T.HEAT_SUP] = T.norm(sol.ifft(dUT[1]), sol.interior) / T.norm(h, sol.interior)
    out['max|Qq(lift) - Qq(psi lift)| at t0'] = qdiff
    return out


if __name__ == '__main__':
    res = {}
    for tr in (False, True):
        res[f'consistency_transpose{tr}'] = consistency(tr)
        print(f'consistency (transpose={tr}): rel mismatch (q, c) per start =',
              [(f'{a:.2e}', f'{b:.2e}') for a, b in res[f'consistency_transpose{tr}']], flush=True)
    transpose = res['consistency_transposeTrue'][0][0] < res['consistency_transposeFalse'][0][0]
    print('using transpose =', transpose, flush=True)
    for traj, snap in STARTS:
        for lift in ('psi', 'scalar'):
            for centred in (False, True):
                for beta in (0.0, 0.5):
                    key = f'traj{traj}_snap{snap}_{lift}_centred{centred}_beta{beta}'
                    res[key] = defects(beta, traj, snap, lift, centred, transpose)
                    print(key, {k: f'{v:.3e}' for k, v in res[key].items()}, flush=True)
        for beta in (0.0, 0.5):
            key = f'traj{traj}_snap{snap}_psi_centredFalse_beta{beta}_dthalf'
            res[key] = defects(beta, traj, snap, 'psi', False, transpose, dt=DT / 2)
            print(key, {k: f'{v:.3e}' for k, v in res[key].items()}, flush=True)
    with open('/home/claude/work/verify_A2/followup/followup.json', 'w') as fh:
        json.dump(res, fh, indent=1)
