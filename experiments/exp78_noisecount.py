"""Noise-aware count (exp78): post hoc on exp73 runs made with --auto-denoise --save-series.

The count walks the eigenvectors in the pencil's order; a direction counts as conserved if |lambda| <= 1e-6 or the
variance ratio of c.I (lag K over lag 1, conslaw.variance_ratio) is consistent with white noise at level alpha
(conslaw.noise_count, Monte Carlo null with per-trajectory lag-1 variances); the count stops at the first failure.
Per run: the pipeline's own pencil (clean: increments from the frozen starts; noise detected: low-pass and lag-difference
pencil) and, on noisy runs, the weak-form pencil rebuilt from the saved series (conslaw.pencil_weak, W 65, p 1); both
counts, the gap rule's, and missing at k_true and at the noise-aware count in the clean metric (exp76's).
Also checks that the automatic pipeline reproduced the registered pencils. README_EXPERIMENTS.md, pre-registration of
06.11 (NC1-NC7).

Run:  python exp78_noisecount.py posthoc --runs <dir> --out results/conservation/noisecount_posthoc.json
      python exp78_noisecount.py summary --posthoc results/conservation/noisecount_posthoc.json \
          --out results/conservation/noisecount_summary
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
WEAK = (65, 1)
REG = "/home/claude/fins_runs"
REGISTERED = {(0.0, "kdv"): "cons_runs/clean/fins_kdv", (0.0, "bo"): "cons_runs/clean/fins_bo",
              (0.0, "ks"): "cons_runs/clean/fins_ks", (0.0, "burgers"): "cons_runs/clean/fins_burgers",
              (1e-3, "kdv"): "cons_runs/n1e-3/fins-dn_kdv", (1e-2, "kdv"): "cons_runs/n1e-2/fins-dn_kdv",
              (1e-3, "bo"): "ablation_runs/noisecomp/fins-dn-n1e-3_bo", (1e-2, "bo"): "cons_runs/n1e-2/fins-dn_bo",
              (1e-3, "ks"): "ablation_runs/noisecomp/fins-dn-n1e-3_ks",
              (1e-2, "ks"): "ablation_runs/noisecomp/fins-dn-n1e-2_ks",
              (1e-3, "burgers"): "ablation_runs/noisecomp/fins-dn-n1e-3_burgers",
              (1e-2, "burgers"): "ablation_runs/noisecomp/fins-dn-n1e-2_burgers"}


def score(lam, V, I, K, Vt, Dc, rng):
    kt = Vt.shape[1]
    kg, _ = C.own_count(np.abs(lam), cap=min(24, len(lam) - 1))
    kn, detail = C.noise_count(lam, V, I, K, rng, alpha=ALPHA)
    return dict(gap=int(kg), count=int(kn), missing=C.missing(V[:, :kt], Vt, Dc)[0],
                missing_count=C.missing(V[:, :kn], Vt, Dc)[0] if kn else float(kt),
                detail=[[int(i), l, vr, pv] for i, l, vr, pv in detail])


def posthoc_one(js):
    d = json.load(open(js))
    z = np.load(os.path.splitext(js)[0] + ".npz")
    I, Vt, K = z["I"], z["Vt"], d["K"]
    Dc = e76.clean_metric(d["pde"], d["data_seed"], d["n"])
    rng = np.random.default_rng([d["data_seed"], 78])
    row = dict(file=os.path.basename(js), pde=d["pde"], noise=d["noise"], data_seed=d["data_seed"],
               k_true=int(Vt.shape[1]), detected=d.get("noise_detected"), plateau=d.get("plateau_ratio"),
               pipeline=score(z["lam"], z["V"], I, K, Vt, Dc, rng))
    reg = REGISTERED.get((d["noise"], d["pde"]))
    if reg:
        f = os.path.join(REG, f"{reg}_s{d['data_seed'] - 1000}.npz")
        Nr = np.load(f)["N"] if os.path.exists(f) else None
        row["registered_N_rel"] = float(np.abs(z["N"] - Nr).max() / np.abs(Nr).max()) if Nr is not None else None
    if d.get("noise_detected"):
        Nt = I.shape[2]
        Nw, Dw = C.pencil_weak(I, WEAK[0], e73.SETUPS[d["pde"]]["T"] / (Nt - 1), WEAK[1])
        lam, V = C.solve(Nw, Dw)
        o = np.argsort(np.abs(lam))
        row["weak"] = score(lam[o], V[:, o], I, K, Vt, Dc, rng)
    return row


def posthoc(args):
    rows = []
    for d in args.runs:
        for js in sorted(glob.glob(os.path.join(d, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if os.path.exists(npz) and "I" in np.load(npz).files:
                rows.append(posthoc_one(js))
                r = rows[-1]
                print(f"{r['file']}: detected {r['detected']} gap {r['pipeline']['gap']} count {r['pipeline']['count']}"
                      + (f" | weak {r['weak']['count']}" if "weak" in r else ""), flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("saved", args.out)


def summary(args):
    rows = json.load(open(args.posthoc))
    S, V, md = {}, {}, []
    md.append("| equation | noise | runs | detected | gap right | noise-aware right (counts) | median missing at k_true | "
              "median missing at the count | weak: gap right | weak: noise-aware right (counts) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for pde in ("kdv", "bo", "ks", "burgers"):
        for nz in (0.0, 1e-3, 1e-2):
            rs = sorted((r for r in rows if r["pde"] == pde and abs(r["noise"] - nz) < 1e-12),
                        key=lambda r: r["data_seed"])
            if not rs:
                continue
            kt = rs[0]["k_true"]
            e = dict(runs=len(rs), k_true=kt, detected=sum(r["detected"] is True for r in rs),
                     undetected=sum(r["detected"] is False for r in rs),
                     gap=[r["pipeline"]["gap"] for r in rs], count=[r["pipeline"]["count"] for r in rs],
                     missing=[r["pipeline"]["missing"] for r in rs],
                     missing_count=[r["pipeline"]["missing_count"] for r in rs],
                     registered_N_rel=[r.get("registered_N_rel") for r in rs])
            e["gap_right"] = sum(k == kt for k in e["gap"])
            e["right"] = sum(k == kt for k in e["count"])
            if all("weak" in r for r in rs):
                e["weak_gap"] = [r["weak"]["gap"] for r in rs]
                e["weak_count"] = [r["weak"]["count"] for r in rs]
                e["weak_gap_right"] = sum(k == kt for k in e["weak_gap"])
                e["weak_right"] = sum(k == kt for k in e["weak_count"])
            S[f"{pde}|{nz:g}"] = e
            wk = (f"{e['weak_gap_right']}/{e['runs']} | {e['weak_right']}/{e['runs']} ({', '.join(map(str, e['weak_count']))})"
                  if "weak_count" in e else "- | -")
            md.append(f"| {pde} | {nz:g} | {e['runs']} | {e['detected']} | {e['gap_right']}/{e['runs']} | {e['right']}/{e['runs']}"
                      f" ({', '.join(map(str, e['count']))}) | {np.median(e['missing']):.2e} | "
                      f"{np.median(e['missing_count']):.2e} | {wk} |")
    lv = ("0", "0.001", "0.01")
    full = all(S[f"{p}|{z}"]["runs"] == 10 for p in ("kdv", "bo", "ks", "burgers") for z in lv)
    det = all((S[f"{p}|{z}"]["undetected"] if z == "0" else S[f"{p}|{z}"]["detected"]) == 10
              for p in ("kdv", "bo", "ks", "burgers") for z in lv)
    same = all(v is not None and v <= 1e-10 for p in ("kdv", "bo", "ks", "burgers") for z in lv
               for v in S[f"{p}|{z}"]["registered_N_rel"])
    V["NC1"] = "MET" if full and det and same else "NOT MET"
    V["NC2"] = "MET" if all(S[f"{p}|0"]["right"] == 10 for p in ("kdv", "bo", "ks", "burgers")) else "NOT MET"
    V["NC3"] = "MET" if S["kdv|0.001"]["right"] >= 8 else "NOT MET"
    V["NC4"] = "MET" if S["bo|0.001"]["right"] >= 8 and S["bo|0.01"]["right"] >= 9 else "NOT MET"
    V["NC5"] = "MET" if all(S[f"{p}|{z}"]["right"] >= (8 if (p, z) == ("ks", "0.01") else 9)
                            for p in ("ks", "burgers") for z in ("0.001", "0.01")) else "NOT MET"
    k2 = S["kdv|0.01"]
    V["NC6"] = "MET" if 1 <= k2["right"] <= 5 and max(k2["count"]) <= 7 else "NOT MET"
    V["NC7"] = "MET" if S["kdv|0.001"]["weak_right"] >= 5 and S["kdv|0.01"]["weak_right"] <= 4 and \
        S["bo|0.001"]["weak_right"] >= 8 and S["bo|0.01"]["weak_right"] >= 6 else "NOT MET"
    S["verdicts"] = V
    md.insert(0, "# Noise-aware count (exp78): summary\n\nVerdicts: " + ", ".join(f"{k} {v}" for k, v in V.items()) + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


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
