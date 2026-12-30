"""Verdicts WK1-WK5 of the weak-form pencil (exp77: exp73 --weak; README_EXPERIMENTS.md, pre-registration of 06.11)
from exp76 posthoc scores (clean metric): the weak runs against the registered lag-difference runs on the same data.

Run:  python exp77_summary.py --weak results/conservation/weak_posthoc.json \
          --lag results/conservation/ablation_posthoc.json --out results/conservation/weak_summary
"""

import argparse
import json

import numpy as np

LAG_ROWS = {("kdv", 1e-3): ("n1e-3", "fins-dn_kdv_s"), ("kdv", 1e-2): ("n1e-2", "fins-dn_kdv_s"),
            ("bo", 1e-3): ("noisecomp", "fins-dn-n1e-3_bo_s"), ("bo", 1e-2): ("n1e-2", "fins-dn_bo_s")}


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def verdict(ok):
    return "MET" if ok else "NOT MET"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weak", required=True)
    ap.add_argument("--lag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    weak = [r for r in json.load(open(args.weak)) if r.get("weak") and not r.get("baseline")]
    lagp = json.load(open(args.lag))
    S, V, md = {}, {}, []
    md.append("| equation | noise | weak: count right (counts) | weak: median missing [range] | lag-difference: count "
              "right | lag-difference: median missing | weak below, paired |")
    md.append("|---|---|---|---|---|---|---|")
    for pde in ("kdv", "bo"):
        for nz in (0.0, 1e-3, 1e-2):
            w = sorted((r for r in weak if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12), key=lambda r: r["data_seed"])
            if not w:
                continue
            kt = w[0]["k_true"]
            e = dict(runs=len(w), k_true=kt, counts=[r["spread"]["count"] for r in w],
                     right=sum(r["spread"]["count"] == kt for r in w), missing=[r["spread"]["missing"] for r in w],
                     data_seeds=[r["data_seed"] for r in w])
            cells = ["-", "-", "-"]
            if (pde, nz) in LAG_ROWS:
                d, pre = LAG_ROWS[(pde, nz)]
                lag = {r["data_seed"]: r for r in lagp if r["dir"] == d and r["file"].startswith(pre)}
                pairs = [(r["spread"]["missing"], lag[r["data_seed"]]["spread"]["missing"]) for r in w
                         if r["data_seed"] in lag]
                e.update(lag_right=sum(lag[s]["spread"]["count"] == kt for s in lag),
                         lag_missing=[lag[s]["spread"]["missing"] for s in sorted(lag)], pairs=len(pairs),
                         weak_below=sum(a < b for a, b in pairs), weak_above=sum(a > b for a, b in pairs))
                cells = [f"{e['lag_right']}/{len(lag)}", f"{med(e['lag_missing']):.2e}",
                         f"{e['weak_below']}/{e['pairs']}"]
            S[f"{pde}|{nz:g}"] = e
            md.append(f"| {pde} | {nz:g} | {e['right']}/{e['runs']} ({', '.join(map(str, e['counts']))}) | "
                      f"{med(e['missing']):.2e} [{min(e['missing']):.1e}, {max(e['missing']):.1e}] | " + " | ".join(cells)
                      + " |")
    k0, k3, k2 = S["kdv|0"], S["kdv|0.001"], S["kdv|0.01"]
    b0, b3, b2 = S["bo|0"], S["bo|0.001"], S["bo|0.01"]
    V["WK1"] = verdict(k0["runs"] == 10 and k0["right"] == 10 and max(k0["missing"]) <= 1e-10)
    r3 = med(k3["missing"]) / med(k3["lag_missing"])
    V["WK2"] = verdict(k3["runs"] == 10 and 2 <= k3["right"] <= 8 and k3["weak_above"] >= 6 and 1 / 3 <= r3 <= 3)
    r2 = med(k2["lag_missing"]) / med(k2["missing"])
    V["WK3"] = verdict(k2["runs"] == 10 and k2["right"] <= 3 and med(k2["missing"]) <= 0.2 and r2 >= 4
                       and k2["weak_below"] >= 8)
    V["WK4"] = verdict(b0["runs"] == 10 and b0["runs"] - b0["right"] >= 5 and max(b0["missing"]) <= 1e-10)
    V["WK5"] = verdict(b2["runs"] == 10 and b2["right"] <= 3 and b3["runs"] == 10 and b3["weak_below"] >= 7)
    S["ratios"] = dict(kdv_1e3_weak_over_lag=r3, kdv_1e2_lag_over_weak=r2)
    S["verdicts"] = V
    md.insert(0, "# Weak-form pencil under noise (exp77): summary\n\nVerdicts: " + ", ".join(f"{k} {v}" for k, v in V.items())
              + f"\n\nMedian missing ratios: KdV 1e-3 weak / lag-difference {r3:.2f}; KdV 1e-2 lag-difference / weak "
                f"{r2:.1f}.\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
