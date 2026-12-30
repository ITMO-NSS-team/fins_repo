"""Figure: the budget frontier of the best hidden lift (exp77). The best leftover of the c-only transport identity over
the scalar lift's, against the size of the hidden adjustment relative to the background's, in three norms (columns).
Lines: the feasible upper bound, worst seed; bands: down to the certified lower bound, best seed, drawn where the bound
is at least a quarter of the upper one (beyond, the lines are upper bounds only). Top row: the observed algebra's
rotation and S (in the psi norm also along exp75's CGLS path) and the heat boosts; bottom row: the heat superpositions.

Run:  python make_fig_frontier.py [--summary ../results/tracer/frontier/summary.json]
                                  [--lcurve ../results/tracer/lcurve/summary.json] [--out fig_frontier.pdf]
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

ROWS = ((("rotation", "rotation", fs.INK), ("S", "$S$", fs.MUTED), ("boost_x", "boost $x$", fs.BLUE),
         ("boost_y", "boost $y$", fs.ORANGE)),
        (("sup_x", "$x$", fs.BLUE), ("sup_y", "$y$", fs.ORANGE), ("sup_xy", "$xy$", fs.AQUA),
         ("sup_x2-y2", "$x^2-y^2$", fs.SECOND), ("sup_r2", "$r^2+4\\kappa t$", fs.MUTED)))
NORMS = (("psi", r"$\|\Delta\psi\|/\|\psi_0\|$"), ("energy", r"$\|\nabla\Delta\psi\|/\|\nabla\psi_0\|$"),
         ("enstrophy", r"$\|\Delta q\|/\|q_0\|$"))
OBS = ("rotation", "S")
YMIN, CERT = 1e-5, 0.25


def path_ub(lc, key, xs, seed):
    """exp75's CGLS path: the lowest leftover over the scalar lift's within each psi size."""
    c = lc[seed]["curves"][key]
    x, y = np.array(c["dpsi_rel"]), np.array(c["leftover"]) / c["scalar"]
    return np.array([y[x <= b].min() for b in xs])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="../results/tracer/frontier/summary.json")
    ap.add_argument("--lcurve", default="../results/tracer/lcurve/summary.json")
    ap.add_argument("--out", default="fig_frontier.pdf")
    args = ap.parse_args()
    with open(args.summary) as f:
        summ = json.load(f)
    lc = None
    if os.path.exists(args.lcurve):
        with open(args.lcurve) as f:
            lc = json.load(f)
    fs.setup()
    fig, axes = plt.subplots(2, 3, figsize=(fs.WIDTH, 3.2), sharex="col", sharey=True)
    for jc, (norm, xlabel) in enumerate(NORMS):
        seeds = summ.get(norm, {})
        for ir, rows in enumerate(ROWS):
            ax = axes[ir, jc]
            for key, label, color in rows:
                if not seeds:
                    continue
                xs = np.array(next(iter(seeds.values()))["dense"])
                ubs, lbs = [], []
                for s, r in seeds.items():
                    c = r["curves"][key]
                    ub = np.array(c["ub_dense"]) / c["scalar"]
                    if norm == "psi" and key in OBS and lc is not None and s in lc:
                        ub = np.minimum(ub, path_ub(lc, key, xs, s))
                    ubs.append(ub)
                    lbs.append(np.array(c["lb_dense"]) / c["scalar"])
                hi, lo = np.max(ubs, 0), np.min(lbs, 0)
                ok = lo >= CERT * hi
                if key not in OBS:
                    ax.fill_between(xs, np.maximum(lo, YMIN), hi, where=ok, color=color, alpha=0.3, lw=0, zorder=2)
                ax.plot(xs, np.maximum(hi, YMIN), color=color, lw=0.9, zorder=3, label=label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(YMIN, 1.8)
            fs.tidy(ax, grid="both")
            if jc == 0:
                ax.set_ylabel("best leftover / scalar lift")
            if ir == 0:
                ax.set_title(f"{norm} norm", loc="left", color=fs.INK)
            else:
                ax.set_xlabel(xlabel)
            if jc == 0:
                ax.legend(loc="center right" if ir == 0 else "lower left", handlelength=1.2, borderaxespad=0.2, labelspacing=0.2, ncol=1)
    fig.tight_layout(w_pad=0.5, h_pad=0.5)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
