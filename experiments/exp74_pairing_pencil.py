"""Post hoc (not registered): exp74's pairing without a symmetry-span dimension.

exp74 --pair scored D_x Lambda against the three lowest eigenvectors of exp46, i.e. at exp46's true dimension; exp46's
own count is 2, 2, 3 on seeds 42-44 (its J4 not met), and with those spans the pairing holds on 10/30 pairs. Here
exp46's pencil itself is the symmetry test: the Rayleigh quotient q^T N q / q^T D q of a characteristic q in exp46's
class (its eigenvalues are the drifts of the discovered symmetries), and the Noether operators of weight w are the
lowest eigenvectors of sum_j I_j^T N I_j against sum_j I_j^T D I_j, I_j the images of the operator monomials applied to
the read multiplier Lambda_j. Multipliers: the "graded" readout of exp74's runs (parsed from the JSON).

Run:  python exp74_pairing_pencil.py --runs <cons_runs>/mult --out results/conservation/pairing_pencil.json
"""

import argparse
import glob
import json
import os

import numpy as np
import sympy as sp

import conslaw as C
import exp74_multipliers as e74
import jets as J

NAMES = {"u": J.U[0], "u_x": J.U[1], "u_xx": J.U[2]}
NAMES.update({f"u_{k}x": J.U[k] for k in range(3, 20)})


def parse(text):
    return sp.expand(sp.sympify(text, locals=NAMES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(args.runs, "exp74_s*.json"))):
        with open(f) as h:
            d = json.load(h)
        lams = [(int(round(g["rank"])), parse(g["multiplier"])) for g in d["graded"]]
        per = []
        for s46 in (42, 43, 44):
            z = np.load(os.path.join(e74.EXP46, f"kdv_s{s46}.npz"))
            N, D, lam46, sigma, k0 = z["N"], z["D"], z["lam"], float(z["sigma"]), float(z["k0"])
            rq = []
            for R, lam in lams:
                q, off = e74.to_exp46(J.dx(lam), sigma, k0)
                rq.append(dict(rank=R, rq=None if not np.any(q) or off > 1e-12 else float(q @ N @ q / (q @ D @ q))))
            ops_out = []
            for w in (1, 3):
                ops = [(j, ks) for j in range(w + 1) for ks in ([()] if w == j else J.monomials_of_rank(w - j, 2))]
                imgs = [np.stack([e74.to_exp46(sp.expand((J.monomial(ks) if ks else 1) * J.dx_n(lam, j)), sigma, k0)[0]
                                  for j, ks in ops], 1) for R, lam in lams if R + w <= 7]
                lb, Vb = C.solve(sum(I.T @ N @ I for I in imgs), sum(I.T @ D @ I for I in imgs))
                best = Vb[:, 0] / Vb[np.argmax(np.abs(Vb[:, 0])), 0]
                names = [(J.pretty(J.monomial(ks)) + " " if ks else "") + (f"D^{j}" if j else "1") for j, ks in ops]
                ops_out.append(dict(weight=w, lam=lb[:3].tolist(), operator=" ".join(
                    f"{b:+.6g} {n}" for b, n in zip(best, names) if abs(b) > 1e-6)))
            per.append(dict(exp46_seed=s46, exp46_lam=lam46[:5].tolist(), rq=rq, operators=ops_out))
        res[os.path.basename(f)] = per
        print(os.path.basename(f))
        for p in per:
            print(f"  exp46 s{p['exp46_seed']} (lambda {' '.join(f'{v:.1e}' for v in p['exp46_lam'])}): RQ of D_x Lambda "
                  + ", ".join(f"[{e['rank']}] " + ("-" if e["rq"] is None else f"{e['rq']:.1e}") for e in p["rq"]))
            for o in p["operators"]:
                print(f"    weight {o['weight']}: lowest {o['lam'][0]:.1e}"
                      + (f", next {o['lam'][1]:.1e}" if len(o["lam"]) > 1 else "") + f": {o['operator']}")
    with open(args.out, "w") as h:
        json.dump(res, h, indent=1)


if __name__ == "__main__":
    main()
