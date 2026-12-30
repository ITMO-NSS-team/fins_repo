"""BBM, an equation outside the symbolic-regression library (exp79): tables and verdicts BB1-BB7 (README_EXPERIMENTS.md,
pre-registration of 06.11) from the pencil runs scored by exp78 (automatic pipeline, noise-aware count, clean metric),
the two-stage runs (exp75, reference and oracle libraries) and the equation-free baselines scored by exp76 posthoc; BB8
(addendum) from exp79_lead.py's runs (Tang et al.'s leading-term fit with a degree filtration) in <runs>/lead.

Run:  python exp79_summary.py --runs /home/claude/fins_runs/bbm_runs --nc results/conservation/bbm_noisecount_posthoc.json \
          --base results/conservation/bbm_posthoc.json --out results/conservation/bbm_summary
"""

import argparse
import glob
import json
import os

import numpy as np

LEVELS = (0.0, 1e-3, 1e-2)


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def verdict(ok):
    return "MET" if ok else "NOT MET"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--nc", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead", default=None, help="exp79_lead.py outputs (default <runs>/lead)")
    args = ap.parse_args()
    nc = [r for r in json.load(open(args.nc)) if r["pde"] == "bbm"]
    base = [r for r in json.load(open(args.base)) if r.get("baseline") and r["pde"] == "bbm"]
    ts = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.runs, "bbm-*_s*.json")))]
    lj = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.lead or os.path.join(args.runs, "lead"),
                                                                     "lead*_s*.json")))]
    S, V, md = {}, {}, []
    md.append("| method | noise | runs | count right (counts) | median missing [range] |")
    md.append("|---|---|---|---|---|")

    def row(name, nz, counts, missing, kt):
        e = dict(runs=len(counts), counts=counts, right=sum(c == kt for c in counts), missing=missing,
                 median=med(missing))
        S[f"{name}|{nz:g}"] = e
        rng = f"[{min(missing):.1e}, {max(missing):.1e}]" if missing else "-"
        md.append(f"| {name} | {nz:g} | {len(counts)} | {e['right']}/{len(counts)} ({', '.join(map(str, counts))}) | "
                  f"{e['median']:.2e} {rng} |")
        return e

    for nz in LEVELS:
        rs = sorted((r for r in nc if abs(r["noise"] - nz) < 1e-12), key=lambda r: r["data_seed"])
        kt = rs[0]["k_true"] if rs else 3
        row("pencil, noise-aware count", nz, [r["pipeline"]["count"] for r in rs],
            [r["pipeline"]["missing"] for r in rs], kt)
        row("pencil, gap rule", nz, [r["pipeline"]["gap"] for r in rs], [r["pipeline"]["missing"] for r in rs], kt)
        for lib in ("reference", "oracle"):
            t = sorted((d for d in ts if d["library"] == lib and abs(d["noise"] - nz) < 1e-12), key=lambda d: d["data_seed"])
            row(f"two-stage, {lib} library", nz, [d["hard"]["own_count"] for d in t], [d["hard"]["missing"] for d in t], kt)
        for m in ("dt", "sid", "zhan"):
            b = sorted((r for r in base if r["method"] == m and abs(r["noise"] - nz) < 1e-12), key=lambda r: r["data_seed"])
            row(f"{m}" + (" (u_t by differences)" if m in ("dt", "sid") else ""), nz, [r["count"] for r in b],
                [r["missing"] for r in b], kt)
        for lp in ((False, True) if nz else (False,)):
            t = sorted((d for d in lj if d["denoise"] == lp and abs(d["noise"] - nz) < 1e-12), key=lambda d: d["data_seed"])
            e = row("lead, degree filtration" + (", low-passed" if lp else ""), nz, [d["count"] for d in t],
                    [d["missing"] for d in t], kt)
            e["missing_all"] = [d["missing_all"] for d in t]
            e["median_all"] = med(e["missing_all"])
    S["reference_equations"] = {f"{d['noise']:g}|{d['data_seed']}": d["equation"] for d in ts if d["library"] == "reference"}
    S["reference_residuals"] = {f"{d['noise']:g}|{d['data_seed']}": d["wsindy"].get("resid") for d in ts
                                if d["library"] == "reference"}
    S["oracle_residuals"] = {f"{d['noise']:g}|{d['data_seed']}": d["wsindy"].get("resid") for d in ts
                             if d["library"] == "oracle"}
    md.append("\nLeading-term fits of every degree, without the threshold: median missing [range]")
    for nz in LEVELS:
        for lp in ((False, True) if nz else (False,)):
            e = S[f"lead, degree filtration{', low-passed' if lp else ''}|{nz:g}"]
            r = e["missing_all"]
            md.append(f"- {'low-passed' if lp else 'plain'}, noise {nz:g}: {e['median_all']:.2e}"
                      + (f" [{min(r):.1e}, {max(r):.1e}]" if r else ""))
    md.append("\nWeak SINDy's relative residual, range over the runs:")
    for lib in ("reference", "oracle"):
        for nz in LEVELS:
            r = [d["wsindy"]["resid"] for d in ts if d["library"] == lib and abs(d["noise"] - nz) < 1e-12]
            md.append(f"- {lib} library, noise {nz:g}: " + (f"{min(r):.2e} to {max(r):.2e}" if r else "-"))

    def g(name, nz):
        return S[f"{name}|{nz:g}"]

    full = all(g(n, z)["runs"] == 10 for n in ("pencil, noise-aware count", "two-stage, reference library",
                                               "two-stage, oracle library") for z in LEVELS)
    pen = "pencil, noise-aware count"
    det = S["detection"] = dict(clean_undetected=sum(r["detected"] is False for r in nc if r["noise"] == 0),
                                noisy_detected=sum(r["detected"] is True for r in nc if r["noise"] > 0))
    md.append(f"\nNoise detection: clean runs undetected {det['clean_undetected']}, noisy runs detected "
              f"{det['noisy_detected']}.")
    V["BB1"] = verdict(full and det["clean_undetected"] == 10 and det["noisy_detected"] == 20
                       and g(pen, 0.0)["right"] >= 9 and g(pen, 1e-3)["right"] >= 9 and g(pen, 1e-2)["right"] >= 8
                       and g(pen, 0.0)["median"] <= 1e-10 and g(pen, 1e-3)["median"] <= 1e-6
                       and g(pen, 1e-2)["median"] <= 1e-4)
    ref, ora = "two-stage, reference library", "two-stage, oracle library"
    res_ref, res_ora = list(S["reference_residuals"].values()), list(S["oracle_residuals"].values())
    V["BB2"] = verdict(full and all(sum(c != 3 or m >= 0.1 for c, m in zip(g(ref, z)["counts"], g(ref, z)["missing"]))
                                    >= 9 for z in LEVELS) and min(res_ref) >= 0.02)
    V["BB3"] = verdict(full and all(g(ora, z)["right"] >= 9 and g(ora, z)["median"] <= 1e-6 for z in LEVELS)
                       and max(res_ora) <= 5e-3)
    V["BB4"] = verdict(full and all(g(pen, z)["median"] * 100 <= g(ref, z)["median"] for z in LEVELS))
    zh, dt, sid = "zhan", "dt (u_t by differences)", "sid (u_t by differences)"
    V["BB5"] = verdict(all(g(zh, z)["runs"] == 10 and g(zh, z)["right"] >= 8
                           and g(zh, z)["median"] <= 10 * g(pen, z)["median"] + 1e-14 for z in LEVELS))
    V["BB6"] = verdict(all(g(dt, z)["runs"] == 10 and g(dt, z)["median"] >= 100 * g(pen, z)["median"] for z in LEVELS)
                       and g(dt, 0.0)["right"] >= 8 and g(dt, 1e-3)["right"] >= 8 and g(dt, 1e-2)["right"] <= 2)
    V["BB7"] = verdict(all(g(sid, z)["runs"] == 10 and g(sid, z)["right"] <= 1 for z in LEVELS))
    la, lb = "lead, degree filtration", "lead, degree filtration, low-passed"
    lfull = all(g(la, z)["runs"] == 10 for z in LEVELS) and all(g(lb, z)["runs"] == 10 for z in LEVELS[1:])
    V["BB8"] = verdict(lfull and g(la, 0.0)["right"] >= 9 and all(g(n, 1e-3)["right"] >= 8 for n in (la, lb))
                       and all(g(n, 1e-2)["right"] <= 2 and g(n, 1e-2)["median_all"] <= 10 * g(pen, 1e-2)["median"]
                               for n in (la, lb))
                       and all(3 * g(pen, 1e-3)["median"] <= g(n, 1e-3)["median"] for n in (la, lb)))
    S["verdicts"] = V
    md.insert(0, "# BBM, outside the library (exp79): summary\n\nVerdicts: " + ", ".join(f"{k} {v}" for k, v in V.items())
              + "\n")
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
