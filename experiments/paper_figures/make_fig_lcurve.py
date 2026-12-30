"""Figure: the L-curve of the best hidden lift (exp75). For each candidate field, the leftover of the c-only transport
identity (exp69's quotient, sums over a seed's four pairs) against the size of the hidden adjustment,
||Lap^-1 (dq0 - Qq0)|| / ||psi0||, along the CGLS path; one thin line per seed. The scalar lift (no adjustment) sits at
the left edge; the dashed line is the registered budget 0.3.
(a) the observed algebra's rotation and S; (b) the heat boosts; (c) the heat superpositions.

Run:  python make_fig_lcurve.py [--summary ../results/tracer/lcurve/summary.json] [--out fig_lcurve.pdf]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

XMIN, BUDGET = 1e-3, 0.3
PANELS = (("observed algebra", (("rotation", "rotation", fs.BLUE), ("S", "$S$", fs.ORANGE))),
          ("heat boosts", (("boost_x", "$x$", fs.BLUE), ("boost_y", "$y$", fs.ORANGE))),
          ("heat superpositions", (("sup_x", "$x$", fs.BLUE), ("sup_y", "$y$", fs.ORANGE), ("sup_xy", "$xy$", fs.AQUA),
                                   ("sup_x2-y2", "$x^2-y^2$", fs.SECOND), ("sup_r2", "$r^2+4\\kappa t$", fs.MUTED))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="../results/tracer/lcurve/summary.json")
    ap.add_argument("--out", default="fig_lcurve.pdf")
    args = ap.parse_args()
    with open(args.summary) as f:
        summ = json.load(f)
    seeds = sorted(k for k in summ if k.isdigit())
    fs.setup()
    fig, axes = plt.subplots(1, 3, figsize=(fs.WIDTH, 1.9), sharey=True)
    for ax, (title, rows) in zip(axes, PANELS):
        for key, label, color in rows:
            for i, s in enumerate(seeds):
                cur = summ[s]["curves"][key]
                x = np.maximum(np.array(cur["dpsi_rel"]), XMIN)
                y = np.array(cur["leftover"])
                ax.plot(x, y, color=color, lw=0.8, alpha=0.85, zorder=3, label=label if i == 0 else None)
                ax.plot(x[:1], y[:1], ls="none", marker="o", mfc="white", mec=color, mew=0.7, ms=2.6, zorder=4)
        ax.axvline(BUDGET, color=fs.SECOND, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=fs.INK)
        fs.tidy(ax, grid="both")
        ax.legend(loc="lower left", handlelength=1.2, borderaxespad=0.2, labelspacing=0.25, ncol=1)
    axes[0].set_ylabel("leftover (quotient)")
    axes[0].text(BUDGET, 0.45, " budget 0.3", transform=axes[0].get_xaxis_transform(), fontsize=6, color=fs.SECOND,
                 ha="left", va="bottom")
    fig.supxlabel(r"hidden adjustment $\|\Delta\psi\|/\|\psi_0\|$ (scalar lift at the left edge)", fontsize=7,
                  color=fs.INK, y=0.02)
    for ax in axes:
        lo, hi = ax.get_xlim()
        ax.set_xlim(XMIN / 1.5, hi * 2)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
