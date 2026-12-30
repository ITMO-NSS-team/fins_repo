"""The method with the per-trajectory cut (exp84): exp82's count on exp73 --raised --own-plateau runs, paired with the
global cut on the same seeds.

exp83 showed that the global cut's truncation drift decides two cells at 1e-2 (it rejects BO's fifth direction and
KdV's seventh law alike), and its check found that the raised cut, compared with the global plateau, leaves the
noisiest trajectories unfiltered at the shallow cut (corrupt.py scales each trajectory's noise by its spread). Here each
trajectory's cut is raised against its own plateau (conslaw.noise_lowpass_raised(own=True)) at both cuts, and this is
the method's low-pass. Per run: exp82's counts (exp82_weakcheck.posthoc_one, unchanged); per pair (same seed, the two
cuts) the summary compares them. README_EXPERIMENTS.md, pre-registration of 09.11 (RO1-RO6).

Run:  python exp84_owncut.py posthoc --runs <dir> [<dir> ...] --out results/conservation/owncut_posthoc.json
      python exp84_owncut.py summary --posthoc results/conservation/owncut_posthoc.json \
          --out results/conservation/owncut_summary
"""

import argparse
import glob
import json
import os

import numpy as np

import exp82_weakcheck as e82

PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)


def posthoc(args):
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if not (os.path.exists(npz) and "I2" in np.load(npz).files):
                continue
            d = json.load(open(js))
            r = e82.posthoc_one(js, args.mc)
            r.update(cut="own" if d.get("own_plateau") else ("raised" if d.get("raised") else "global"),
                     raised_n=d.get("raised_n"), raised_n2=d.get("raised_n2"), lowpass_k=d.get("lowpass_k"),
                     lowpass_k2=d.get("lowpass_k2"))
            rows.append(r)
            print(f"{r['file']}: {r['cut']} deep {r['deep']} two-pencil {r['twopencil']} checked {r['weakcheck']} "
                  f"(k_true {r['k_true']}) missing deep {r['missing_deep']:.2e}", flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| trajectories | equation | noise | pairs | global right (counts) | own-plateau cut right (counts) | "
              "equal | deep missing <= 0.2: global, own | raised trajectories (median) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for nb in (64, 256):
        for pde in PDES:
            for nz in LEVELS:
                sel = [r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12 and r["n"] == nb]
                g = {r["data_seed"]: r for r in sel if r["cut"] == "global"}
                q = {r["data_seed"]: r for r in sel if r["cut"] == "own"}
                seeds = sorted(set(g) & set(q))
                if not seeds:
                    continue
                kt = g[seeds[0]]["k_true"]
                e = dict(pairs=len(seeds), k_true=kt, seeds=[s - 1000 for s in seeds],
                         detected=sum(g[s]["detected"] is True and q[s]["detected"] is True for s in seeds),
                         glob=[g[s]["weakcheck"] for s in seeds], own=[q[s]["weakcheck"] for s in seeds],
                         miss_glob=[g[s]["missing_deep"] for s in seeds],
                         miss_own=[q[s]["missing_deep"] for s in seeds], raised_n=[q[s]["raised_n"] for s in seeds])
                e["glob_right"] = sum(c == kt for c in e["glob"])
                e["own_right"] = sum(c == kt for c in e["own"])
                e["own_over"] = sum(c > kt for c in e["own"])
                e["equal"] = sum(a == b for a, b in zip(e["glob"], e["own"]))
                e["span_glob"] = sum(m <= 0.2 for m in e["miss_glob"])
                e["span_own"] = sum(m <= 0.2 for m in e["miss_own"])
                S[f"{nb}|{pde}|{nz:g}"] = e
                md.append(f"| {nb} | {pde} | {nz:g} | {e['pairs']} | {e['glob_right']}/{e['pairs']} "
                          f"({''.join(map(str, e['glob']))}) | {e['own_right']}/{e['pairs']} "
                          f"({''.join(map(str, e['own']))}) | {e['equal']}/{e['pairs']} | {e['span_glob']}, "
                          f"{e['span_own']} | {np.median(e['raised_n']):.0f} |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# The method with the per-trajectory cut (exp84): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """RO1-RO6 as worded in README_EXPERIMENTS.md (pre-registration of 09.11); fresh seeds 92-101. A cell without 10
    pairs gives NOT MET."""
    V = {}

    def cell(nb, pde, nz):
        e = S.get(f"{nb}|{pde}|{nz:g}")
        return e if e is not None and e["pairs"] == 10 else None

    def met(ok):
        return "MET" if ok else "NOT MET"

    rest = [cell(64, p, z) for p in PDES for z in LEVELS if (p, z) not in (("bo", 1e-2), ("kdv", 1e-2))]
    V["RO1"] = met(all(rest) and all(e["equal"] >= 9 and e["detected"] == 10 for e in rest))
    b = cell(64, "bo", 1e-2)
    V["RO2"] = met(b is not None and b["own_over"] >= 8 and b["glob_right"] >= 8)
    k = cell(64, "kdv", 1e-2)
    V["RO3"] = met(k is not None and k["own_right"] >= k["glob_right"] and k["span_own"] >= k["span_glob"] + 2)
    k = cell(256, "kdv", 1e-2)
    V["RO4"] = met(k is not None and k["own_right"] >= 5 and k["glob_right"] <= 2)
    b = cell(256, "bo", 1e-2)
    V["RO5"] = met(b is not None and b["own_over"] >= 7 and b["glob_right"] >= 8)
    big = [cell(256, p, 1e-2) for p in ("ks", "burgers", "bbm")]
    V["RO6"] = met(all(big) and all(e["own_right"] >= 9 and e["equal"] >= 9 for e in big))
    return V


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("posthoc")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--mc", type=int, default=10000, help="Monte Carlo draws of the weak-form test")
    b = sub.add_parser("summary")
    b.add_argument("--posthoc", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    posthoc(args) if args.mode == "posthoc" else summary(args)


if __name__ == "__main__":
    main()
