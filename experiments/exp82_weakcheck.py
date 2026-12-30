"""Two-pencil count with a weak-form check (exp82): post hoc on exp73 --auto-denoise --save-series --shallow-factor 2.

exp81's count is the larger of the deep pencil's count (exp78) and the shallow pencil's guarded count; on KS at 1e-2
both accept non-conserved directions whose drift the variance ratio at lag 64 does not resolve (1-3/10 per block).
Here every direction a count accepts with |lambda| > WFLOOR must also pass a weak-form white-noise test on its series
at the shallow cut (conslaw.weak_check: windowed derivatives over 65 snapshots with the weak-form pencil's weights,
against their white-noise expectation; at the shallow cut the low-pass's truncation drift is small), walking in order
and stopping at the first failure; directions whose drift energy is at most WFLOOR of their spread are exempt, since
the test resolves the small leak of non-conserved functionals into an estimated conserved direction. The count is
the larger of the two checked counts, with the directions of the pencil that gave it (the deep one on ties); it is
never above exp81's.
Per run: exp78's, exp81's and this count, both checked counts, missing at each count in the clean metric (exp76's),
and missing at k_true of the weak-form pencil (conslaw.pencil_weak, W 65, p 1, on the deep series).
README_EXPERIMENTS.md, pre-registration of 07.11 (TW1-TW7).

Run:  python exp82_weakcheck.py posthoc --runs <dir> [<dir> ...] --out results/conservation/weakcheck_posthoc.json
      python exp82_weakcheck.py summary --posthoc results/conservation/weakcheck_posthoc.json \
          --out results/conservation/weakcheck_summary
"""

import argparse
import glob
import json
import os

import numpy as np

import conslaw as C
import exp73_conservation as e73
import exp76_ablation as e76

ALPHA = 1e-3
ALPHA_ACCEPT = 1e-2
G = 1.2
WIDTH = 65
WFLOOR = 1e-4
PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)
BLOCKS = (("dev", 1, 41), ("42-71", 42, 71), ("72-81", 72, 81))
BIG = 256


def num(x):
    return None if x is None else float(x)


def posthoc_one(js, mc, known=None, exact=False):
    d = json.load(open(js))
    z = np.load(os.path.splitext(js)[0] + ".npz")
    lam, V, I, I2, Vt, K = z["lam"], z["V"], z["I"], z["I2"], z["Vt"], d["K"]
    kt = int(Vt.shape[1])
    seed = d["data_seed"]
    Dc = e76.clean_metric(d["pde"], seed, d["n"])
    N2, D2 = C.pencil_lagdiff(I2, K)
    lam2, V2 = C.solve(N2, D2)
    o = np.argsort(np.abs(lam2))
    lam2, V2 = lam2[o], V2[:, o]
    if known is not None:
        kd, ks = known["deep"], known["shallow"]
    else:
        kd, _ = C.noise_count(lam, V, I, K, np.random.default_rng([seed, 78]), alpha=ALPHA, exact=exact)
        ks, _ = C.noise_count_shallow(lam2, V2, I2, I, K, np.random.default_rng([seed, 81]), alpha=ALPHA,
                                      alpha_accept=ALPHA_ACCEPT, g=G, exact=exact)
    a = C.weak_weights(WIDTH, e73.SETUPS[d["pde"]]["T"] / (I.shape[2] - 1))
    kdw, detd = C.weak_check(lam, V, kd, I2, a, np.random.default_rng([seed, 82]), alpha=ALPHA, floor=WFLOOR, M=mc,
                             exact=exact)
    ksw, dets = C.weak_check(lam2, V2, ks, I2, a, np.random.default_rng([seed, 83]), alpha=ALPHA, floor=WFLOOR, M=mc,
                             exact=exact)
    Nw, Dw = C.pencil_weak(I, WIDTH, e73.SETUPS[d["pde"]]["T"] / (I.shape[2] - 1), 1)
    lamw, Vw = C.solve(Nw, Dw)
    Vw = Vw[:, np.argsort(np.abs(lamw))]
    shallow = ksw > kdw
    k = max(kdw, ksw)
    W = V2 if shallow else V

    def miss(U, k):
        return C.missing(U[:, :k], Vt, Dc)[0] if k else float(kt)

    return dict(file=os.path.basename(js), pde=d["pde"], noise=d["noise"], data_seed=seed, n=d["n"], k_true=kt,
                detected=d.get("noise_detected"), deep=int(kd), shallow=int(ks), twopencil=int(max(kd, ks)),
                deep_checked=int(kdw), shallow_checked=int(ksw), weakcheck=int(k),
                pencil="shallow" if shallow else "deep", missing_deep=miss(V, kt), missing_shallow=miss(V2, kt),
                missing_weak=miss(Vw, kt), missing_weakcheck=miss(W, k),
                detail_deep=[[r[0], num(r[1]), num(r[2])] for r in detd],
                detail_shallow=[[r[0], num(r[1]), num(r[2])] for r in dets])


def posthoc(args):
    reuse = {r["file"]: r for r in json.load(open(args.reuse))} if args.reuse else {}
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if os.path.exists(npz) and "I2" in np.load(npz).files:
                rows.append(posthoc_one(js, args.mc, reuse.get(os.path.basename(js))))
                r = rows[-1]
                print(f"{r['file']}: deep {r['deep']} shallow {r['shallow']} two-pencil {r['twopencil']} | checked "
                      f"{r['deep_checked']} {r['shallow_checked']} -> {r['weakcheck']} ({r['pencil']}; "
                      f"k_true {r['k_true']})", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| seeds | equation | noise | runs | exp78 right | exp81 right | checked right (counts) | "
              "lowered by the check | median missing at the count |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for block, lo, hi, nb in [b + (64,) for b in BLOCKS] + [("72-81, 256 trajectories", 72, 81, BIG)]:
        for pde in PDES:
            for nz in LEVELS:
                rs = sorted((r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12 and r["n"] == nb
                             and lo <= r["data_seed"] - 1000 <= hi), key=lambda r: r["data_seed"])
                if not rs:
                    continue
                kt = rs[0]["k_true"]
                e = dict(runs=len(rs), k_true=kt, detected=sum(r["detected"] is True for r in rs),
                         seeds=[r["data_seed"] - 1000 for r in rs])
                for k in ("deep", "twopencil", "weakcheck", "deep_checked", "shallow_checked"):
                    e[k] = [r[k] for r in rs]
                    e[k + "_right"] = sum(c == kt for c in e[k])
                e["missing_weakcheck"] = [r["missing_weakcheck"] for r in rs]
                e["missing_deep"] = [r["missing_deep"] for r in rs]
                e["missing_shallow"] = [r["missing_shallow"] for r in rs]
                e["missing_weak"] = [r["missing_weak"] for r in rs]
                e["lowered"] = [(r["data_seed"] - 1000, r["twopencil"], r["weakcheck"]) for r in rs
                                if r["weakcheck"] < r["twopencil"]]
                S[f"{block}|{pde}|{nz:g}"] = e
                md.append(f"| {block} | {pde} | {nz:g} | {e['runs']} | {e['deep_right']}/{e['runs']} | "
                          f"{e['twopencil_right']}/{e['runs']} | {e['weakcheck_right']}/{e['runs']} "
                          f"({''.join(map(str, e['weakcheck']))}) | "
                          + (", ".join(f"s{s} {a}->{b}" for s, a, b in e["lowered"]) or "-")
                          + f" | {np.median(e['missing_weakcheck']):.2e} |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# Two-pencil count with a weak-form check (exp82): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """TW1-TW7 as worded in README_EXPERIMENTS.md (pre-registration of 07.11). Fresh seeds 72-81: TW1-TW5 and TW7 (256
    trajectories); seeds 42-71 (not blind): TW6."""
    V = {}

    def cell(block, pde, nz):
        return S.get(f"{block}|{pde}|{nz:g}")

    fresh = [cell("72-81", p, z) for p in PDES for z in LEVELS]
    if all(e is not None and e["runs"] == 10 for e in fresh):
        others = [cell("72-81", p, z) for p in PDES for z in LEVELS if (p, z) != ("ks", 1e-2)]
        V["TW1"] = "MET" if all(e["detected"] == 10 for e in fresh) and all(
            sum(a == b for a, b in zip(e["weakcheck"], e["twopencil"])) >= 9 for e in others) else "NOT MET"
        k2 = cell("72-81", "ks", 1e-2)
        left = sum(a > 1 and b > 1 for a, b in zip(k2["twopencil"], k2["weakcheck"]))
        V["TW2"] = "MET" if k2["weakcheck_right"] >= 9 and left <= 1 else "NOT MET"
        lowered = sum(a == e["k_true"] != b for e in fresh for a, b in zip(e["twopencil"], e["weakcheck"]))
        V["TW3"] = "MET" if lowered <= 1 else "NOT MET"
        V["TW4"] = "MET" if cell("72-81", "bbm", 1e-2)["weakcheck_right"] >= 9 else "NOT MET"
        kd = cell("72-81", "kdv", 1e-2)
        V["TW5"] = "MET" if kd["weakcheck_right"] <= 3 and sum(m <= 0.2 for m in kd["missing_weak"]) >= 8 and \
            sum(m <= 0.2 for m in kd["missing_deep"]) <= 3 else "NOT MET"
    big = [cell("72-81, 256 trajectories", p, 1e-2) for p in ("kdv", "ks")]
    if all(e is not None and e["runs"] == 10 for e in big):
        V["TW7"] = "MET" if big[0]["twopencil_right"] <= 2 and big[1]["twopencil_right"] >= 9 else "NOT MET"
    old = [cell("42-71", p, z) for p in PDES for z in LEVELS]
    if all(e is not None and e["runs"] == 30 for e in old):
        k2 = cell("42-71", "ks", 1e-2)
        lowered = sum(a == e["k_true"] != b for e in old for a, b in zip(e["twopencil"], e["weakcheck"]))
        rest = [cell("42-71", p, z) for p in PDES for z in LEVELS if (p, z) != ("ks", 1e-2)]
        V["TW6"] = "MET" if k2["weakcheck_right"] >= 28 and lowered <= 2 and \
            all(sum(a == b for a, b in zip(e["weakcheck"], e["twopencil"])) >= 27 for e in rest) else "NOT MET"
    return V


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("posthoc")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--mc", type=int, default=10000, help="Monte Carlo draws of the weak-form test")
    a.add_argument("--reuse", default=None, help="exp81 posthoc json: take its deep and shallow counts (same seeds)")
    b = sub.add_parser("summary")
    b.add_argument("--posthoc", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    posthoc(args) if args.mode == "posthoc" else summary(args)


if __name__ == "__main__":
    main()
