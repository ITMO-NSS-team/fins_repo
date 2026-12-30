"""Two-cut noise-aware count (exp80): post hoc on exp73 runs made with --auto-denoise --save-series --shallow-factor 2.

exp78's count walks the pencil's eigenvectors and stops at the first direction whose series c.I, on the data low-passed
at 10 times the noise plateau (the deep cut), fails the white-noise test; on BBM at 1e-2 that cut's truncation drift
made conserved directions fail (exp79, BB1). Here a direction that fails at the deep cut is re-tested on c.I2, the same
data low-passed at 2 times the plateau (the shallow cut: only modes where the noise power is at least the signal's are
dropped), and the pass counts only if the shallow cut raised the direction's white variance at most G times, so that
the pass is not bought with lost power (conslaw.noise_count_twocut). Pencil, eigenvectors and the deep tests are the
registered pipeline's (exp78: same series, same Monte Carlo seed), so the two-cut count is never below exp78's.
Per run: both counts, the gap rule's, missing at k_true and at each count in the clean metric (exp76's); for runs on
seeds 42-51, the pencil's identity with exp78's and exp79's registered runs. README_EXPERIMENTS.md, pre-registration of 07.11 (TC1-TC6).

Run:  python exp80_twocut.py posthoc --runs <dir> [<dir> ...] --out results/conservation/twocut_posthoc.json
      python exp80_twocut.py summary --posthoc results/conservation/twocut_posthoc.json --out results/conservation/twocut_summary
"""

import argparse
import glob
import json
import os

import numpy as np

import conslaw as C
import exp76_ablation as e76

ALPHA = 1e-3
G = 1.2
PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)
REG = "/home/claude/fins_runs"
REGISTERED = {pde: {nz: f"{'bbm_runs' if pde == 'bbm' else 'nc_runs'}/fins-auto-n{tag}_{pde}"
                    for nz, tag in ((1e-3, "1e-3"), (1e-2, "1e-2"))} for pde in PDES}


def posthoc_one(js):
    d = json.load(open(js))
    z = np.load(os.path.splitext(js)[0] + ".npz")
    lam, V, I, I2, Vt, K = z["lam"], z["V"], z["I"], z["I2"], z["Vt"], d["K"]
    kt = int(Vt.shape[1])
    Dc = e76.clean_metric(d["pde"], d["data_seed"], d["n"])
    k1, det1 = C.noise_count(lam, V, I, K, np.random.default_rng([d["data_seed"], 78]), alpha=ALPHA)
    k2, det2 = C.noise_count_twocut(lam, V, I, I2, K, np.random.default_rng([d["data_seed"], 78]), alpha=ALPHA, g=G)
    kg, _ = C.own_count(np.abs(lam), cap=min(24, len(lam) - 1))

    def miss(k):
        return C.missing(V[:, :k], Vt, Dc)[0] if k else float(kt)

    row = dict(file=os.path.basename(js), pde=d["pde"], noise=d["noise"], data_seed=d["data_seed"], k_true=kt,
               cut=d.get("lowpass_k"), cut2=d.get("lowpass_k2"), detected=d.get("noise_detected"), gap=int(kg),
               single=int(k1), twocut=int(k2), missing=miss(kt), missing_single=miss(k1), missing_twocut=miss(k2),
               detail=[[None if x is None else (int(x) if j == 0 else float(x)) for j, x in enumerate(r)] for r in det2])
    reg = REGISTERED.get(d["pde"], {}).get(d["noise"])
    s = d["data_seed"] - 1000
    if reg and 42 <= s <= 51:
        f = os.path.join(REG, f"{reg}_s{s}.npz")
        Nr = np.load(f)["N"] if os.path.exists(f) else None
        row["registered_N_rel"] = float(np.abs(z["N"] - Nr).max() / np.abs(Nr).max()) if Nr is not None else None
    return row


def posthoc(args):
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if os.path.exists(npz) and "I2" in np.load(npz).files:
                rows.append(posthoc_one(js))
                r = rows[-1]
                print(f"{r['file']}: cuts {r['cut']}/{r['cut2']} gap {r['gap']} single {r['single']} two-cut {r['twocut']}"
                      f" (k_true {r['k_true']})", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| seeds | equation | noise | runs | cuts (deep / shallow) | gap right | single right (counts) | "
              "two-cut right (counts) | median missing at k_true | rescues (index: VR, VR2, noise ratio) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for block, lo, hi in (("42-51", 42, 51), ("52-61", 52, 61)):
        for pde in PDES:
            for nz in LEVELS:
                rs = sorted((r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12
                             and lo <= r["data_seed"] - 1000 <= hi), key=lambda r: r["data_seed"])
                if not rs:
                    continue
                kt = rs[0]["k_true"]
                rescues = [(r["data_seed"] - 1000, x[0], x[2], x[4], x[6]) for r in rs for x in r["detail"]
                           if x[4] is not None and x[0] < r["twocut"]]
                e = dict(runs=len(rs), k_true=kt, single=[r["single"] for r in rs], twocut=[r["twocut"] for r in rs],
                         missing_rescued=[r["missing_twocut"] for r in rs if r["twocut"] > r["single"]],
                         gap=[r["gap"] for r in rs], missing=[r["missing"] for r in rs],
                         cuts=[(r["cut"], r["cut2"]) for r in rs], detected=sum(r["detected"] is True for r in rs),
                         registered_N_rel=[r.get("registered_N_rel") for r in rs], rescues=rescues)
                for k in ("single", "twocut", "gap"):
                    e[k + "_right"] = sum(c == kt for c in e[k])
                S[f"{block}|{pde}|{nz:g}"] = e
                cs = sorted(set(e["cuts"]))
                md.append(f"| {block} | {pde} | {nz:g} | {e['runs']} | {', '.join(f'{a}/{b}' for a, b in cs)} | "
                          f"{e['gap_right']}/{e['runs']} | {e['single_right']}/{e['runs']} ({''.join(map(str, e['single']))})"
                          f" | {e['twocut_right']}/{e['runs']} ({''.join(map(str, e['twocut']))}) | "
                          f"{np.median(e['missing']):.2e} | "
                          + ("; ".join(f"s{s} {i}: {a:.2f}, {b:.2f}, {c:.2f}" for s, i, a, b, c in rescues) or "-")
                          + " |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# Two-cut noise-aware count (exp80): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """TC1-TC6 as worded in README_EXPERIMENTS.md (pre-registration of 07.11). Fresh seeds 52-61: TC1-TC5;
    seeds 42-51 (not blind: exp79's failures motivated the rule): TC6."""
    V = {}

    def cell(block, pde, nz):
        return S.get(f"{block}|{pde}|{nz:g}")

    fresh = [cell("52-61", p, z) for p in PDES for z in LEVELS]
    reg = [cell("42-51", p, z) for p in PDES for z in LEVELS]
    if all(e is not None and e["runs"] == 10 for e in fresh):
        same = {(p, z): sum(a == b for a, b in zip(cell("52-61", p, z)["single"], cell("52-61", p, z)["twocut"]))
                for p in PDES for z in LEVELS}
        V["TC1"] = "MET" if all(e["detected"] == 10 for e in fresh) and \
            all(same[(p, z)] >= 9 for p in PDES[:4] for z in LEVELS) else "NOT MET"
        b2 = cell("52-61", "bbm", 1e-2)
        kt = b2["k_true"]
        lost = sum(a != kt and b != kt for a, b in zip(b2["single"], b2["twocut"]))
        V["TC2"] = "MET" if b2["twocut_right"] >= 9 and lost <= 1 else "NOT MET"
        V["TC3"] = "MET" if not any(b > e["k_true"] >= a for e in fresh for a, b in zip(e["single"], e["twocut"])) \
            else "NOT MET"
        b3 = cell("52-61", "bbm", 1e-3)
        V["TC4"] = "MET" if b3["single_right"] >= 9 and b3["twocut_right"] >= 9 else "NOT MET"
        V["TC5"] = "MET" if all(m <= 1e-3 for e in fresh for m in e["missing_rescued"]) else "NOT MET"
    if all(e is not None and e["runs"] == 10 for e in reg):
        ok_n = all(v is not None and v <= 1e-10 for e in reg for v in e["registered_N_rel"])
        b2 = cell("42-51", "bbm", 1e-2)
        others = [cell("42-51", p, z) for p in PDES for z in LEVELS if (p, z) != ("bbm", 1e-2)]
        V["TC6"] = "MET" if ok_n and b2["twocut_right"] >= 9 and \
            all(sum(a == b for a, b in zip(e["single"], e["twocut"])) >= 9 for e in others) else "NOT MET"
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
