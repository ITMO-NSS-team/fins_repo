"""Check of exp77's bounds on small linear problems with a known frontier: exp77.pair and exp77.bounds run on a random
operator (16^2 grid, two pairs, three fields) in place of the tangent; the exact joint frontier at each budget comes
from the dense SVD (secular equation). Passes if lower bound <= exact <= upper bound everywhere, for every norm.

Run:  python check_bounds.py      (from this directory or anywhere; imports exp77 from ../../..)
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import exp69_hidden_tracer as e69                          # noqa: E402
import exp77_lift_frontier as e77                          # noqa: E402

N, NOUT, M_FIELDS, K = 16, 60, 3, 40


def fake_setup(seed):
    """A random linear Op from [m, n, n] to [m, 1, NOUT, 1], shared by the fields, with decaying singular values."""
    g = e69.Grid(N, 16.0, 4.5, torch.float64, "cpu", 0.05)
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((NOUT, NOUT)))
    V, _ = np.linalg.qr(rng.standard_normal((N * N, NOUT)))
    A = torch.tensor(U @ np.diag(10.0 ** np.linspace(0, -6, NOUT)) @ V.T)

    def Op(x):
        return torch.einsum("oi,mi->mo", A, x.reshape(x.shape[0], -1))[:, None, :, None]

    r0 = torch.tensor(rng.standard_normal((M_FIELDS, 1, NOUT, 1)))
    q0 = torch.tensor(rng.standard_normal((1, N, N)))
    return dict(g=g, names=[f"f{i}" for i in range(M_FIELDS)], r=seed, j=0, Op=Op, r0=r0,
                den=np.ones(M_FIELDS), Qn=np.zeros(M_FIELDS), trBB=0.0, trG0=1.0,
                bg=e77.sizes(g, q0)[:, 0].numpy(), A=A)


def dense(st, norm):
    """M_y as a dense matrix [NOUT, n^2] for one field (the operator is shared)."""
    g = st["g"]
    _, tinv = e77.mults(g, norm)
    eye = torch.eye(N * N, dtype=torch.float64).reshape(-1, N, N)
    cols = st["Op"](e77.apply(g, tinv, eye))[:, 0, :, 0]
    return cols.T.numpy()


def exact(Ms, rs, B2):
    """min sum_p ||M_p y_p - r_p||^2 s.t. sum_p ||y_p||^2 <= B2 (block-diagonal; secular equation in lam)."""
    sv = [np.linalg.svd(M, full_matrices=False) for M in Ms]
    c = [(U.T @ r, s, float(r @ r - (U.T @ r) @ (U.T @ r))) for (U, s, _), r in zip(sv, rs)]

    def norm2(lam):
        return sum(float(np.sum((s * b / (s ** 2 + lam)) ** 2)) for b, s, _ in c)

    def res(lam):
        return sum(float(np.sum((lam * b / (s ** 2 + lam)) ** 2)) + o for b, s, o in c)

    if norm2(1e-30) <= B2:
        return res(1e-30)
    lam = brentq(lambda x: np.log(norm2(x)) - np.log(B2), 1e-30, 1e12)
    return res(lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    fails = 0
    for norm in e77.NORMS:
        sts = {s: fake_setup(s) for s in (1, 2)}
        parts = []
        with tempfile.TemporaryDirectory() as tmp:
            e77.LAM_REF[norm] = float(np.linalg.svd(dense(sts[1], norm), compute_uv=False)[0] ** 2)
            for s, st in sts.items():
                e77.setup = (lambda a, st=st: st)
                args = argparse.Namespace(seed=0, pair=s, norm=norm, k=K, lam_ref=0.0, log_every=0,
                                          save=os.path.join(tmp, f"p{s}"))
                e77.pair(args)
                with open(args.save + ".json") as f:
                    parts.append(json.load(f))
        b = e77.bounds(parts)
        ib = e77.NORMS.index(norm)
        Y0 = sum(st["bg"][ib] for st in sts.values())
        Ms = [dense(st, norm) for st in sts.values()]
        D = sum(float(st["den"][0]) for st in sts.values())          # exp77.bounds divides by the summed denominators
        for c, nm in enumerate(b["curves"]):
            o = b["curves"][nm]
            rs = [st["r0"][c, 0, :, 0].numpy() for st in sts.values()]
            for bv, lb, ub in zip(b["dense"], o["lb_dense"], o["ub_dense"]):
                ex = exact(Ms, rs, bv ** 2 * Y0) / D
                ok = lb <= ex * (1 + 1e-9) + 1e-30 and ex <= ub * (1 + 1e-9) + 1e-30
                fails += not ok
                if not ok:
                    print(f"FAIL {norm} {nm} budget {bv:.3g}: lb {lb:.6g} exact {ex:.6g} ub {ub:.6g}")
            mid = [(bv, lb / ex, ub / ex) for bv, lb, ub in zip(b["dense"], o["lb_dense"], o["ub_dense"])
                   if (ex := exact(Ms, rs, bv ** 2 * Y0) / D) > 0][::9]
            print(f"{norm} {nm}: " + "; ".join(f"b {bv:.2g}: lb/ex {l:.3f}, ub/ex {u:.3f}" for bv, l, u in mid))
    print("all bounds hold" if not fails else f"{fails} violations")


if __name__ == "__main__":
    main()
