"""Experiment 76 -- the tracer in a hidden flow on the beta-plane, simulator arm (README_EXPERIMENTS.md, entries of
05.11.2026; a first part of request 6 of the 12.10 mock reviews).

exp69's system with beta: q_t + J(psi, q) + beta psi_x = 0 (pyqg's convention, q_t = -div(u q) - beta v, v = psi_x) and
c_t + J(psi, c) = kappa Lap c; beta = 0.5 (exp61's beta regime). Ground truth (exp73, case beta): the observed algebra is
B5 = {d_x, d_y, d_t, d_c, c d_c}; beta breaks the rotation and S (and the time-dependent meridional translations).
The script patches exp69's module functions rhs, rhs_tan (looked up at call time by step and step_tan) and cache_path
(beta in the file name), then runs exp69's commands (fins --arm oracle, regress, observability) unchanged; run and summary
are this script's own. Summary readouts from the saved pencils (N, D): the own count, the quotients, the pencil restricted
to B5, and the D-metric principal angles between B5 and the span of the five lowest eigenvectors (missing = 5 minus the
sum of the squared cosines).

Run:  python exp76_beta_tracer.py fins --arm oracle --seed 7 --cache <dir> --save <stem> [--beta 0.5]
      python exp76_beta_tracer.py run --runs <dir> --cache <dir> --seeds 42,...,51 --threads 1
      python exp76_beta_tracer.py summary --runs <dir> --seeds 42,...,51
"""

import argparse
import json
import os
import sys

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp51_noise_weak as e51                             # noqa: E402
import exp61_pyqg as e61                                   # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402

BETA = {"beta": 0.5}
B5 = ("d_x", "d_y", "d_t", "d_c", "c_dc")
RHS0, RHS_TAN0, CACHE0 = e69.rhs, e69.rhs_tan, e69.cache_path


def rhs(g, q, c):
    dq, dc = RHS0(g, q, c)
    _, v = e69.velocity(g, q)
    return dq - BETA["beta"] * v, dc


def rhs_tan(g, q, c, dq, dc):
    tq, tc = RHS_TAN0(g, q, c, dq, dc)
    _, vd = e69.velocity(g, dq)
    return tq - BETA["beta"] * vd, tc


def cache_path(args, n_traj, seed, var):
    p = CACHE0(args, n_traj, seed, var)
    return p.replace("tracer_n", f"tracer_b{BETA['beta']:g}_n")


def patch(beta):
    BETA["beta"] = beta
    e69.rhs, e69.rhs_tan, e69.cache_path = rhs, rhs_tan, cache_path


def jobs(args):
    out = []
    for s in args.seeds.split(","):
        stem = os.path.join(args.runs, f"oracle_s{s}")
        out.append((stem + ".json", ["exp76_beta_tracer.py", "fins", "--arm", "oracle", "--seed", s, "--beta",
                                     f"{BETA['beta']:g}", "--cache", args.cache, "--save", stem, "--threads",
                                     str(max(args.threads, 1))]))
    return out


def d_angles(N, D, A, B):
    """Squared cosines of the principal angles between span A and span B in the D inner product."""
    L = np.linalg.cholesky(D + 1e-14 * np.trace(D) / len(D) * np.eye(len(D)))
    Qa, _ = np.linalg.qr(L.T @ A)
    Qb, _ = np.linalg.qr(L.T @ B)
    return np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0, 1) ** 2


def summary(args):
    rows = []
    for s in args.seeds.split(","):
        p = os.path.join(args.runs, f"oracle_s{s}")
        if not os.path.exists(p + ".json"):
            print(f"  missing {p}.json")
            continue
        with open(p + ".json") as f:
            r = json.load(f)
        z = np.load(p + ".npz")
        N, D = z["N"], z["D"]
        cand = e69.candidates(r["scale"], args.kappa)
        Vb = e69.vecs([cand[k] for k in B5], [0.0] * len(B5))
        lb, _ = e61.sub_eig(N, D, Vb)
        lam, C = sla.eigh(N, D)
        cos2 = d_angles(N, D, C[:, :5], Vb)
        qt = r["quotients"]
        b5max = max(qt[k] for k in B5)
        rows.append(dict(seed=int(s), own=r["own"], lam=lam[:8].tolist(), B5_lam=lb.tolist(), b5max=b5max,
                         missing5=float(5 - cos2.sum()), rotation=qt["rotation"], S=qt["S"],
                         H_min=min(qt[k] for k in e69.HEAT_FALSE), ratio_rot=qt["rotation"] / b5max,
                         ratio_S=qt["S"] / b5max, ratio_H=min(qt[k] for k in e69.HEAT_FALSE) / b5max,
                         quotients=qt))
    with open(os.path.join(args.runs, "summary.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| seed | own | lambda_5, lambda_6 | B5 max quotient | missing (5 lowest vs B5) | rotation / B5 | S / B5 | "
             "H min / B5 |", "|" + "---|" * 8]
    for r in rows:
        lines.append(f"| {r['seed']} | {r['own']} | {r['lam'][4]:.1e}, {r['lam'][5]:.1e} | {r['b5max']:.1e} | "
                     f"{r['missing5']:.1e} | {r['ratio_rot']:.1e} | {r['ratio_S']:.1e} | {r['ratio_H']:.1e} |")
    n = len(rows)
    counts = {"BT1": sum(r["b5max"] <= 1e-10 for r in rows),
              "BT2": sum(min(r["ratio_rot"], r["ratio_S"]) >= 1e3 for r in rows),
              "BT3": sum(r["ratio_H"] >= 1e3 for r in rows), "BT4": sum(r["missing5"] <= 0.01 for r in rows)}
    lines += ["", "Verdicts (registered 05.11.2026): " + "; ".join(
        f"{k} {'MET' if v >= 9 else 'NOT MET'} ({v}/{n})" for k, v in counts.items())
        + f"; own count 5 on {sum(r['own'] == 5 for r in rows)}/{n} (no prediction)"]
    text = "\n".join(lines)
    with open(os.path.join(args.runs, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


def main():
    argv = sys.argv[1:]
    beta = 0.5
    if "--beta" in argv:
        i = argv.index("--beta")
        beta = float(argv[i + 1])
        del argv[i:i + 2]
    patch(beta)
    if argv and argv[0] in ("run", "summary"):
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("what", choices=["run", "summary"])
        ap.add_argument("--runs", required=True)
        ap.add_argument("--cache", default=os.path.join(e69.RESULTS, "tracer_beta_cache"))
        ap.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
        ap.add_argument("--kappa", type=float, default=0.05)
        ap.add_argument("--threads", type=int, default=1)
        args = ap.parse_args(argv)
        if args.what == "run":
            e51.run(args, jobs(args))
        else:
            summary(args)
        return
    sys.argv = [sys.argv[0]] + argv
    e69.main()


if __name__ == "__main__":
    main()
