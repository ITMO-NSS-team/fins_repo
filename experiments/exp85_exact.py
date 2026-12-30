"""Exact nulls in the count (exp85): exp82's count with the white-noise tests' Monte Carlo nulls replaced by their exact
distributions (conslaw.vr_pvalue_exact, weak_pvalue_exact: ratios of Gaussian quadratic forms by Imhof's inversion).

The count's decisions near alpha had turned on Monte Carlo error (exp84: two verdicts on one seed). posthoc scores runs
both ways (the Monte Carlo walk exactly as exp82_weakcheck.posthoc_one, the exact walk with the same rules) and keeps
every test's p; rescore recomputes the counts of an existing posthoc file (exp82, exp83, exp84) with exact nulls in the
same schema, so that experiment's own summary gives its verdicts under exact counts. README_EXPERIMENTS.md,
pre-registration of 09.11 (EX1-EX3).

Run:  python exp85_exact.py posthoc --runs <dir> [<dir> ...] --out results/conservation/exact_posthoc.json
      python exp85_exact.py summary --posthoc results/conservation/exact_posthoc.json \
          --out results/conservation/exact_summary
      python exp85_exact.py rescore --posthoc <file> --runs-dir /home/claude/fins_runs/tc_runs --out <file>
"""

import argparse
import glob
import json
import os

import numpy as np

import conslaw as C
import exp73_conservation as e73
import exp76_ablation as e76
import exp82_weakcheck as e82

PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)
M_VR = 10000


def num(x):
    return None if x is None else float(x)


def walk(z, d, exact, mc):
    """exp82's count on one run; returns the counts, the pencil that gave the checked count and every test's p."""
    lam, V, I, I2, K, seed = z["lam"], z["V"], z["I"], z["I2"], d["K"], d["data_seed"]
    N2, D2 = C.pencil_lagdiff(I2, K)
    lam2, V2 = C.solve(N2, D2)
    o = np.argsort(np.abs(lam2))
    lam2, V2 = lam2[o], V2[:, o]
    rng = np.random.default_rng
    kd, dd = C.noise_count(lam, V, I, K, rng([seed, 78]), alpha=e82.ALPHA, exact=exact)
    ks, ds = C.noise_count_shallow(lam2, V2, I2, I, K, rng([seed, 81]), alpha=e82.ALPHA,
                                   alpha_accept=e82.ALPHA_ACCEPT, g=e82.G, exact=exact)
    a = C.weak_weights(e82.WIDTH, e73.SETUPS[d["pde"]]["T"] / (I.shape[2] - 1))
    kdw, wd = C.weak_check(lam, V, kd, I2, a, rng([seed, 82]), alpha=e82.ALPHA, floor=e82.WFLOOR, M=mc, exact=exact)
    ksw, ws = C.weak_check(lam2, V2, ks, I2, a, rng([seed, 83]), alpha=e82.ALPHA, floor=e82.WFLOOR, M=mc, exact=exact)
    shallow = ksw > kdw
    tests = [("deep", r[0], num(r[3]), e82.ALPHA, M_VR) for r in dd if r[3] is not None]
    for r in ds:
        if r[3] is not None:
            tests += [("shallow", r[0], num(r[3]), e82.ALPHA, M_VR), ("shallow_clear", r[0], num(r[3]),
                                                                       e82.ALPHA_ACCEPT, M_VR)]
        if r[6] is not None:
            tests.append(("shallow_deep", r[0], num(r[6]), e82.ALPHA, M_VR))
    tests += [(tag, r[0], num(r[2]), e82.ALPHA, mc) for tag, w in (("weak_deep", wd), ("weak_shallow", ws))
              for r in w if r[2] is not None]
    return dict(deep=int(kd), shallow=int(ks), twopencil=int(max(kd, ks)), deep_checked=int(kdw),
                shallow_checked=int(ksw), weakcheck=int(max(kdw, ksw)), pencil="shallow" if shallow else "deep",
                tests=tests), (V2 if shallow else V)


def posthoc_one(js, mc):
    d = json.load(open(js))
    z = np.load(os.path.splitext(js)[0] + ".npz")
    Vt = z["Vt"]
    kt = int(Vt.shape[1])
    Dc = e76.clean_metric(d["pde"], d["data_seed"], d["n"])
    ex, W = walk(z, d, True, mc)
    mcr, _ = walk(z, d, False, mc)
    k = ex["weakcheck"]
    miss = C.missing(z["V"][:, :kt], Vt, Dc)[0]
    return dict(file=os.path.basename(js), pde=d["pde"], noise=d["noise"], data_seed=d["data_seed"], n=d["n"],
                k_true=kt, detected=d.get("noise_detected"), exact=ex, mc=mcr, missing_deep=miss,
                missing_exact=C.missing(W[:, :k], Vt, Dc)[0] if k else float(kt))


def posthoc(args):
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if not (os.path.exists(npz) and "I2" in np.load(npz).files):
                continue
            r = posthoc_one(js, args.mc)
            rows.append(r)
            print(f"{r['file']}: exact {r['exact']['weakcheck']} ({r['exact']['deep']}, {r['exact']['shallow']}) | "
                  f"Monte Carlo {r['mc']['weakcheck']} ({r['mc']['deep']}, {r['mc']['shallow']}) | k_true "
                  f"{r['k_true']}", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def flips(mc, ex):
    """Decisions the two walks take differently on the same test: [(test, index, Monte Carlo p, exact p, threshold)]."""
    e = {(t[0], t[1]): t for t in ex}
    return [(t[0], t[1], t[2], e[t[0], t[1]][2], t[3]) for t in mc
            if (t[0], t[1]) in e and (t[2] < t[3]) != (e[t[0], t[1]][2] < t[3])]


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| equation | noise | runs | exact right (counts) | Monte Carlo right (counts) | equal | "
              "median missing at the exact count |")
    md.append("|---|---|---|---|---|---|---|")
    for pde in PDES:
        for nz in LEVELS:
            rs = sorted((r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12 and r["n"] == 64),
                        key=lambda r: r["data_seed"])
            if not rs:
                continue
            kt = rs[0]["k_true"]
            e = dict(runs=len(rs), k_true=kt, seeds=[r["data_seed"] - 1000 for r in rs],
                     detected=sum(r["detected"] is True for r in rs), exact=[r["exact"]["weakcheck"] for r in rs],
                     mc=[r["mc"]["weakcheck"] for r in rs], missing=[r["missing_exact"] for r in rs])
            e["exact_right"] = sum(c == kt for c in e["exact"])
            e["mc_right"] = sum(c == kt for c in e["mc"])
            e["equal"] = sum(a == b for a, b in zip(e["exact"], e["mc"]))
            e["differ"] = [dict(seed=r["data_seed"] - 1000, exact=r["exact"]["weakcheck"], mc=r["mc"]["weakcheck"])
                           for r in rs if r["exact"]["weakcheck"] != r["mc"]["weakcheck"]]
            e["flips"] = [dict(seed=r["data_seed"] - 1000, tests=flips(r["mc"]["tests"], r["exact"]["tests"]))
                          for r in rs if flips(r["mc"]["tests"], r["exact"]["tests"])]
            S[f"{pde}|{nz:g}"] = e
            md.append(f"| {pde} | {nz:g} | {e['runs']} | {e['exact_right']}/{e['runs']} "
                      f"({''.join(map(str, e['exact']))}) | {e['mc_right']}/{e['runs']} ({''.join(map(str, e['mc']))})"
                      f" | {e['equal']}/{e['runs']} | {np.median(e['missing']):.2e} |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# Exact nulls in the count (exp85): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """EX1-EX3 as worded in README_EXPERIMENTS.md (pre-registration of 09.11); fresh seeds 102-111, 64 trajectories,
    the global cut. A cell without its 10 runs fails its prediction."""
    V = {}

    def cell(pde, nz):
        e = S.get(f"{pde}|{nz:g}")
        return e if e is not None and e["runs"] == 10 else None

    def met(ok):
        return "MET" if ok else "NOT MET"

    easy = [cell(p, z) for p, z in (("bbm", 1e-3), ("bbm", 1e-2), ("burgers", 1e-3), ("burgers", 1e-2), ("ks", 1e-3),
                                    ("ks", 1e-2), ("bo", 1e-3))]
    allc = [cell(p, z) for p in PDES for z in LEVELS]
    V["EX1"] = met(all(allc) and all(e["detected"] == 10 for e in allc) and all(e["exact_right"] >= 9 for e in easy))
    k3, b2, k2 = cell("kdv", 1e-3), cell("bo", 1e-2), cell("kdv", 1e-2)
    V["EX2"] = met(k3 is not None and b2 is not None and k2 is not None and k3["exact_right"] >= 7
                   and b2["exact_right"] >= 8 and k2["exact_right"] <= 3)
    flipped = [t for e in allc if e for x in e["flips"] for t in x["tests"]]
    V["EX3"] = met(all(allc) and sum(e["equal"] for e in allc) >= 95
                   and all(t[4] / 3 <= t[3] <= 3 * t[4] for t in flipped))
    return V


def rescore(args):
    """Exact counts for the rows of an existing posthoc file (same schema; missing at the checked count recomputed
    only where the count or its pencil changes)."""
    rows = json.load(open(args.posthoc))
    out = []
    for r in rows:
        js = os.path.join(args.runs_dir, r["file"])
        d = json.load(open(js))
        z = np.load(os.path.splitext(js)[0] + ".npz")
        ex, W = walk(z, d, True, 0)
        new = dict(r)
        for k in ("deep", "shallow", "twopencil", "deep_checked", "shallow_checked", "weakcheck", "pencil"):
            new[k] = ex[k]
        if (ex["weakcheck"], ex["pencil"]) != (r["weakcheck"], r["pencil"]):
            Vt = z["Vt"]
            k = ex["weakcheck"]
            Dc = e76.clean_metric(d["pde"], d["data_seed"], d["n"])
            new["missing_weakcheck"] = C.missing(W[:, :k], Vt, Dc)[0] if k else float(Vt.shape[1])
        new["detail_exact"] = ex["tests"]
        out.append(new)
        if (ex["deep"], ex["shallow"], ex["weakcheck"]) != (r["deep"], r["shallow"], r["weakcheck"]):
            print(f"{r['file']}: (deep, shallow, checked) Monte Carlo {(r['deep'], r['shallow'], r['weakcheck'])} "
                  f"-> exact {(ex['deep'], ex['shallow'], ex['weakcheck'])}", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", args.out, len(out), "rows")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("posthoc")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--mc", type=int, default=10000, help="Monte Carlo draws of the weak-form test (Monte Carlo walk)")
    b = sub.add_parser("summary")
    b.add_argument("--posthoc", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("rescore")
    c.add_argument("--posthoc", required=True)
    c.add_argument("--runs-dir", required=True)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    {"posthoc": posthoc, "summary": summary, "rescore": rescore}[args.mode](args)


if __name__ == "__main__":
    main()
