"""Two-pencil noise-aware count (exp81): post hoc on exp73 runs with --auto-denoise --save-series --shallow-factor 2.

exp80 re-tested the deep-cut pencil's directions at the shallow cut; on half of BBM's failures at 1e-2 the deep pencil's
conserved direction itself still drifted there. Here the shallow cut also gives the directions: the lag-difference
pencil of the shallow series I2 (2 x the plateau) is counted with a power guard (conslaw.noise_count_shallow: c.I2 must
pass the white-noise test, and unless it passes clearly (p >= ALPHA_ACCEPT) with the shallow cut raising the
direction's white variance over the deep series c.I at most G times, c.I must pass too). The count is the larger of
this and exp78's count on the deep pencil (10 x the plateau), with the directions of the pencil that gave it (the deep
one on ties).
Per run: exp78's count, exp80's two-cut count, the guarded shallow count, the two-pencil count, both gap counts, missing
at k_true of both pencils and at each count in the clean metric (exp76's). README_EXPERIMENTS.md, pre-registration of
07.11 (TP1-TP6).

Run:  python exp81_twopencil.py posthoc --runs <dir> [<dir> ...] --out results/conservation/twopencil_posthoc.json
      python exp81_twopencil.py summary --posthoc results/conservation/twopencil_posthoc.json \
          --out results/conservation/twopencil_summary
"""

import argparse
import glob
import json
import os

import numpy as np

import conslaw as C
import exp76_ablation as e76

ALPHA = 1e-3
ALPHA_ACCEPT = 1e-2
G = 1.2
PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)
BLOCKS = (("dev", 1, 41), ("42-51", 42, 51), ("52-61", 52, 61), ("62-71", 62, 71))


def num(x):
    return None if x is None else float(x)


def posthoc_one(js):
    d = json.load(open(js))
    z = np.load(os.path.splitext(js)[0] + ".npz")
    lam, V, I, I2, Vt, K = z["lam"], z["V"], z["I"], z["I2"], z["Vt"], d["K"]
    kt = int(Vt.shape[1])
    Dc = e76.clean_metric(d["pde"], d["data_seed"], d["n"])
    N2, D2 = C.pencil_lagdiff(I2, K)
    lam2, V2 = C.solve(N2, D2)
    o = np.argsort(np.abs(lam2))
    lam2, V2 = lam2[o], V2[:, o]
    kd, _ = C.noise_count(lam, V, I, K, np.random.default_rng([d["data_seed"], 78]), alpha=ALPHA)
    kc, _ = C.noise_count_twocut(lam, V, I, I2, K, np.random.default_rng([d["data_seed"], 78]), alpha=ALPHA, g=G)
    ks, det = C.noise_count_shallow(lam2, V2, I2, I, K, np.random.default_rng([d["data_seed"], 81]), alpha=ALPHA,
                                    alpha_accept=ALPHA_ACCEPT, g=G)
    shallow = ks > kd
    k = max(kd, ks)
    gd, _ = C.own_count(np.abs(lam), cap=min(24, len(lam) - 1))
    gs, _ = C.own_count(np.abs(lam2), cap=min(24, len(lam2) - 1))

    def miss(W, k):
        return C.missing(W[:, :k], Vt, Dc)[0] if k else float(kt)

    W = V2 if shallow else V
    return dict(file=os.path.basename(js), pde=d["pde"], noise=d["noise"], data_seed=d["data_seed"], k_true=kt,
                cut=d.get("lowpass_k"), cut2=d.get("lowpass_k2"), detected=d.get("noise_detected"),
                deep=int(kd), twocut=int(kc), shallow=int(ks), twopencil=int(k),
                pencil="shallow" if shallow else "deep",
                gap_deep=int(gd), gap_shallow=int(gs), missing_deep=miss(V, kt), missing_shallow=miss(V2, kt),
                missing_twopencil=miss(W, k), missing_twopencil_kt=miss(W, kt),
                lam2=[float(abs(x)) for x in lam2[:kt + 3]],
                detail=[[r[0]] + [num(x) for x in r[1:]] for r in det])


def posthoc(args):
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if os.path.exists(npz) and "I2" in np.load(npz).files:
                rows.append(posthoc_one(js))
                r = rows[-1]
                print(f"{r['file']}: deep {r['deep']} two-cut {r['twocut']} shallow {r['shallow']} two-pencil "
                      f"{r['twopencil']} ({r['pencil']}; k_true {r['k_true']}) missing deep {r['missing_deep']:.1e} "
                      f"shallow {r['missing_shallow']:.1e}", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| seeds | equation | noise | runs | exp78 right | exp80 right | shallow right | two-pencil right "
              "(counts) | shallow pencil chosen | median missing at k_true: deep, shallow | median missing at the "
              "two-pencil count |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for block, lo, hi in BLOCKS:
        for pde in PDES:
            for nz in LEVELS:
                rs = sorted((r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12
                             and lo <= r["data_seed"] - 1000 <= hi), key=lambda r: r["data_seed"])
                if not rs:
                    continue
                kt = rs[0]["k_true"]
                e = dict(runs=len(rs), k_true=kt, detected=sum(r["detected"] is True for r in rs),
                         seeds=[r["data_seed"] - 1000 for r in rs])
                for k in ("deep", "twocut", "shallow", "twopencil", "gap_deep", "gap_shallow"):
                    e[k] = [r[k] for r in rs]
                    e[k + "_right"] = sum(c == kt for c in e[k])
                for k in ("missing_deep", "missing_shallow", "missing_twopencil"):
                    e[k] = [r[k] for r in rs]
                e["pencil"] = [r["pencil"] for r in rs]
                e["chosen_shallow"] = [r["data_seed"] - 1000 for r in rs if r["pencil"] == "shallow"]
                S[f"{block}|{pde}|{nz:g}"] = e
                md.append(f"| {block} | {pde} | {nz:g} | {e['runs']} | {e['deep_right']}/{e['runs']} | "
                          f"{e['twocut_right']}/{e['runs']} | {e['shallow_right']}/{e['runs']} | "
                          f"{e['twopencil_right']}/"
                          f"{e['runs']} ({''.join(map(str, e['twopencil']))}) | "
                          f"{', '.join('s' + str(s) for s in e['chosen_shallow']) or '-'} | "
                          f"{np.median(e['missing_deep']):.2e}, {np.median(e['missing_shallow']):.2e} | "
                          f"{np.median(e['missing_twopencil']):.2e} |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# Two-pencil noise-aware count (exp81): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """TP1-TP6 as worded in README_EXPERIMENTS.md (pre-registration of 07.11). Fresh seeds 62-71: TP1-TP5; seeds
    42-61 (not blind): TP6."""
    V = {}

    def cell(block, pde, nz):
        return S.get(f"{block}|{pde}|{nz:g}")

    fresh = [cell("62-71", p, z) for p in PDES for z in LEVELS]
    if all(e is not None and e["runs"] == 10 for e in fresh):
        V["TP1"] = "MET" if all(e["detected"] == 10 for e in fresh) and all(
            sum(a == b for a, b in zip(cell("62-71", p, z)["twopencil"], cell("62-71", p, z)["deep"])) >= 9
            for p in PDES[:4] for z in LEVELS) else "NOT MET"
        b2 = cell("62-71", "bbm", 1e-2)
        kt = b2["k_true"]
        lost = sum(a != kt and b != kt for a, b in zip(b2["deep"], b2["twopencil"]))
        V["TP2"] = "MET" if b2["twopencil_right"] >= 9 and lost <= 1 else "NOT MET"
        V["TP3"] = "MET" if not any(b > e["k_true"] >= a for e in fresh for a, b in zip(e["deep"], e["twopencil"])) \
            else "NOT MET"
        V["TP4"] = "MET" if cell("62-71", "bbm", 1e-3)["twopencil_right"] >= 9 else "NOT MET"
        lower = sum(s < d for s, d in zip(b2["missing_shallow"], b2["missing_deep"]))
        chosen = [m for e in (b2, cell("62-71", "bbm", 1e-3)) for m, p in zip(e["missing_twopencil"], e["pencil"])
                  if p == "shallow"]
        V["TP5"] = "MET" if lower >= 8 and 3 * np.median(b2["missing_shallow"]) <= np.median(b2["missing_deep"]) and \
            all(m <= 1e-4 for m in chosen) else "NOT MET"
    old = [cell(b, p, z) for b in ("42-51", "52-61") for p in PDES for z in LEVELS]
    if all(e is not None and e["runs"] == 10 for e in old):
        bb = [cell(b, "bbm", 1e-2) for b in ("42-51", "52-61")]
        others = [cell(b, p, z) for b in ("42-51", "52-61") for p in PDES for z in LEVELS if (p, z) != ("bbm", 1e-2)]
        V["TP6"] = "MET" if sum(e["twopencil_right"] for e in bb) >= 19 and \
            not any(b > e["k_true"] >= a for e in old for a, b in zip(e["deep"], e["twopencil"])) and \
            all(sum(a == b for a, b in zip(e["twopencil"], e["deep"])) >= 9 for e in others) else "NOT MET"
    return V


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("posthoc")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("summary")
    b.add_argument("--posthoc", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    posthoc(args) if args.mode == "posthoc" else summary(args)


if __name__ == "__main__":
    main()
