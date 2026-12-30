"""Global vs per-trajectory raised cut under exp82's count (exp83): post hoc on paired exp73 runs.

The low-pass's global cut truncates the signal of the steepest trajectories; the truncation drift of high-order
densities then decides two cells at 1e-2: it rejects KdV's seventh law and BO's fifth, non-conserved direction alike.
conslaw.noise_lowpass_raised raises each trajectory's cut to its own factor x plateau point (exp73 --raised, at both
cuts). Per run: exp82's counts (exp82_weakcheck.posthoc_one, unchanged); per pair (same seed, the two cuts) the summary
compares them. For BO at 1e-2 under the global cut, the deep pencil's first non-conserved direction is split on clean
data: its lag-K drift over spread unfiltered (the dynamics) and low-passed at the run's cut (dynamics and truncation).
README_EXPERIMENTS.md, pre-registration of 08.11 (RC1-RC6).

Run:  python exp83_raised.py posthoc --runs <dir> [<dir> ...] --out results/conservation/raised_posthoc.json
      python exp83_raised.py summary --posthoc results/conservation/raised_posthoc.json \
          --out results/conservation/raised_summary
"""

import argparse
import glob
import json
import os

import numpy as np

import exp73_conservation as e73
import exp82_weakcheck as e82

PDES = ("kdv", "bo", "ks", "burgers", "bbm")
LEVELS = (1e-3, 1e-2)


def drift_ratio(c, I, K):
    y = np.einsum("p,pbt->bt", c, I)
    d = y[:, K:] - y[:, :-K]
    return float((d ** 2).sum() / ((y - y.mean()) ** 2).sum())


def split_drift(js, d):
    """Drift of the deep pencil's direction k_true on clean data: unfiltered and at the run's global cut."""
    z = np.load(os.path.splitext(js)[0] + ".npz")
    st = e73.SETUPS[d["pde"]]
    cls = e73.make_class(d["pde"], st, argparse.Namespace(weight=None, rmax=None, degree=None, order=None))
    c = z["V"][:, z["Vt"].shape[1]]
    uc = e73.evaluation_data(d["pde"], st, d["n"], d["data_seed"])
    kk = np.abs(np.fft.fftfreq(uc.shape[1], 1.0 / uc.shape[1]))
    ul = np.real(np.fft.ifft(np.fft.fft(uc, axis=1) * (kk < d["lowpass_k"])[None, :, None], axis=1))
    clean = drift_ratio(c, cls.functionals(np.moveaxis(uc, 2, 1)), d["K"])
    cut = drift_ratio(c, cls.functionals(np.moveaxis(ul, 2, 1)), d["K"])
    return dict(clean=clean, cut=cut, ratio=cut / clean)


def posthoc(args):
    rows = []
    for dr in args.runs:
        for js in sorted(glob.glob(os.path.join(dr, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if not (os.path.exists(npz) and "I2" in np.load(npz).files):
                continue
            d = json.load(open(js))
            r = e82.posthoc_one(js, args.mc)
            r.update(cut="raised" if d.get("raised") else "global", raised_n=d.get("raised_n"),
                     raised_n2=d.get("raised_n2"), lowpass_k=d.get("lowpass_k"))
            if d["pde"] == "bo" and abs(d["noise"] - 1e-2) < 1e-12 and not d.get("raised"):
                r["split"] = split_drift(js, d)
            rows.append(r)
            print(f"{r['file']}: {r['cut']} deep {r['deep']} two-pencil {r['twopencil']} checked {r['weakcheck']} "
                  f"(k_true {r['k_true']}) missing deep {r['missing_deep']:.2e}"
                  + (f" split {r['split']['ratio']:.2f}" if "split" in r else ""), flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, md = {}, []
    md.append("| trajectories | equation | noise | pairs | global right (counts) | raised right (counts) | equal | "
              "deep missing <= 0.2: global, raised | raised trajectories (median) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for nb in (64, 256):
        for pde in PDES:
            for nz in LEVELS:
                sel = [r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12 and r["n"] == nb]
                g = {r["data_seed"]: r for r in sel if r["cut"] == "global"}
                q = {r["data_seed"]: r for r in sel if r["cut"] == "raised"}
                seeds = sorted(set(g) & set(q))
                if not seeds:
                    continue
                kt = g[seeds[0]]["k_true"]
                e = dict(pairs=len(seeds), k_true=kt, seeds=[s - 1000 for s in seeds],
                         detected=sum(g[s]["detected"] is True and q[s]["detected"] is True for s in seeds),
                         glob=[g[s]["weakcheck"] for s in seeds], raised=[q[s]["weakcheck"] for s in seeds],
                         miss_glob=[g[s]["missing_deep"] for s in seeds],
                         miss_raised=[q[s]["missing_deep"] for s in seeds], raised_n=[q[s]["raised_n"] for s in seeds])
                e["glob_right"] = sum(c == kt for c in e["glob"])
                e["raised_right"] = sum(c == kt for c in e["raised"])
                e["equal"] = sum(a == b for a, b in zip(e["glob"], e["raised"]))
                e["span_glob"] = sum(m <= 0.2 for m in e["miss_glob"])
                e["span_raised"] = sum(m <= 0.2 for m in e["miss_raised"])
                if pde == "bo" and nz == 1e-2:
                    e["split"] = [g[s]["split"]["ratio"] for s in seeds if "split" in g[s]]
                S[f"{nb}|{pde}|{nz:g}"] = e
                md.append(f"| {nb} | {pde} | {nz:g} | {e['pairs']} | {e['glob_right']}/{e['pairs']} "
                          f"({''.join(map(str, e['glob']))}) | {e['raised_right']}/{e['pairs']} "
                          f"({''.join(map(str, e['raised']))}) | {e['equal']}/{e['pairs']} | {e['span_glob']}, "
                          f"{e['span_raised']} | {np.median(e['raised_n']):.0f} |")
    S["verdicts"] = verdicts(S)
    md.insert(0, "# Global vs raised cut under exp82's count (exp83): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in S["verdicts"].items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    """RC1-RC6 as worded in README_EXPERIMENTS.md (pre-registration of 08.11); fresh seeds 82-91."""
    V = {}

    def cell(nb, pde, nz):
        e = S.get(f"{nb}|{pde}|{nz:g}")
        return e if e is not None and e["pairs"] == 10 else None

    def over(e):
        return sum(c > e["k_true"] for c in e["raised"])

    b64, b256 = cell(64, "bo", 1e-2), cell(256, "bo", 1e-2)
    if b64:
        V["RC1"] = "MET" if over(b64) >= 8 and b64["glob_right"] >= 9 else "NOT MET"
    if b256:
        V["RC2"] = "MET" if over(b256) >= 8 and b256["glob_right"] >= 8 else "NOT MET"
    k256 = cell(256, "kdv", 1e-2)
    if k256:
        V["RC3"] = "MET" if k256["raised_right"] >= 6 and k256["glob_right"] <= 2 else "NOT MET"
    k64 = cell(64, "kdv", 1e-2)
    if k64:
        V["RC4"] = "MET" if k64["span_raised"] >= 5 and k64["span_glob"] <= 3 and \
            k64["raised_right"] >= k64["glob_right"] else "NOT MET"
    rest = [cell(64, p, z) for p in PDES for z in LEVELS if (p, z) not in (("bo", 1e-2), ("kdv", 1e-2))]
    if all(rest):
        V["RC5"] = "MET" if all(e["equal"] >= 9 and e["detected"] == 10 for e in rest) else "NOT MET"
    if b64 and len(b64.get("split", [])) == 10:
        sp = b64["split"]
        V["RC6"] = "MET" if np.median(sp) >= 1.5 and sum(x > 1 for x in sp) >= 7 else "NOT MET"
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
