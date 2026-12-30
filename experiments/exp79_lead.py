"""Tang et al.'s leading-term fit without a scaling grading, on BBM (exp79 addendum, BB8).

Tang, Taylor, Chen, Adcock (Proc. R. Soc. A 481, 20240904, 2025) fix the leading term u^m of a density and fit the rest
to the drift between snapshot pairs (their eq. 2.5); exp73 --method lead ports this per rank of a scaling grading. BBM
has no scaling grading, so here the class is filtered by degree: per degree d, u^d fixed to 1 and the other monomials of
degree <= d fitted to the increments by least squares; a degree counts when the rms drift over the rms of u^d's values is
below 1e-3 (exp73.lead_fit's rule). Data: exp73's BBM evaluation data with corrupt.py's EVAL draws (the draws of every
exp79 arm), plain or low-passed at the data's noise plateau (--denoise, conslaw.noise_lowpass as exp73 --denoise);
increments over K = 64 from the frozen starts (conslaw.pencil_series). Scores in the clean metric (exp76.clean_metric):
missing at k_true with zero columns for the degrees not counted (as exp73's lead row), and missing of the fits of every
degree without the threshold.

Run:  python exp79_lead.py --data-seed 1042 --noise 1e-2 [--denoise] --out lead-n1e-2_bbm_s42.json
"""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np

import conslaw as C
import corrupt as cr
import exp73_conservation as e73
import exp76_ablation as e76

FLOOR = 1e-3


def lead_degree(dI, I0, degrees, cls, floor=FLOOR):
    """Per degree d: u^d fixed, the class's other monomials of degree <= d fitted to the increments dI [p, n]. Returns
    ({d: relative drift}, densities as columns for the degrees under the floor)."""
    drifts, cols = {}, []
    for d in sorted(set(degrees)):
        sel = np.where(degrees <= d)[0]
        lead = [i for i in sel if cls.is_power(i, d)]
        if not lead:
            continue
        rest = [i for i in sel if i != lead[0]]
        a = dI[lead[0]]
        c = np.linalg.lstsq(dI[rest].T, -a, rcond=None)[0] if rest else np.zeros(0)
        drifts[int(d)] = float(np.sqrt(np.mean((a + dI[rest].T @ c) ** 2)) / np.sqrt(np.mean(I0[lead[0]] ** 2)))
        if drifts[int(d)] < floor:
            v = np.zeros(len(degrees))
            v[lead[0]] = 1.0
            v[rest] = c
            cols.append(v)
    return drifts, (np.stack(cols, 1) if cols else np.zeros((len(degrees), 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seed", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--n", type=int, default=64)                 # exp73 and exp75: the same trajectories
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    st = e73.SETUPS["bbm"]
    cls = e73.make_class("bbm", st, SimpleNamespace(weight=None, rmax=None, degree=None, order=None))
    degrees = np.array([len(b) for b in cls.basis])
    kt = cls.Vt.shape[1]
    u_clean = e73.evaluation_data("bbm", st, args.n, args.data_seed)
    _, u = cr.corrupt(u_clean, args.noise, 1, args.data_seed, cr.EVAL)
    lowpass_k = None
    if args.denoise:
        u, lowpass_k = C.noise_lowpass(u)
    starts = list(range(0, u.shape[2] - args.K, args.every))
    I = cls.functionals(np.moveaxis(u, 2, 1))
    _, _, dI, _ = C.pencil_series(I, starts, args.K)
    I0 = np.concatenate([I[:, :, j] for j in starts], 1)
    drifts, V = lead_degree(dI, I0, degrees, cls)
    _, Vall = lead_degree(dI, I0, degrees, cls, floor=np.inf)
    k = V.shape[1]
    Vk = np.concatenate([V, np.zeros((len(degrees), max(0, kt - k)))], 1)[:, :kt]
    Dc = e76.clean_metric("bbm", args.data_seed, args.n)
    res = dict(pde="bbm", method="lead-degree", data_seed=args.data_seed, n=args.n, K=args.K, every=args.every,
               noise=args.noise, denoise=args.denoise, lowpass_k=None if lowpass_k is None else int(lowpass_k),
               k_true=kt, count=k, drifts=drifts, missing=C.missing(Vk, cls.Vt, Dc)[0],
               missing_all=C.missing(Vall, cls.Vt, Dc)[0], V=V.tolist(), names=cls.names,
               time=time.time() - t0)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"bbm s{args.data_seed} noise {args.noise:g}{' low-passed' if args.denoise else ''}: count {k} of {kt}, "
          f"missing {res['missing']:.2e}, fits of every degree {res['missing_all']:.2e}; drifts "
          + " ".join(f"{d}: {v:.1e}" for d, v in drifts.items()))


if __name__ == "__main__":
    main()
