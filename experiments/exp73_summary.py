"""Summary and verdicts of exp73 / exp74 (CL1-CL8, MU1-MU3; README_EXPERIMENTS.md, pre-registration of 05.11).

Reads <runs>/<cond>/<method>_<pde>_s<seed>.json (exp73) and <runs>/mult/exp74_s<seed>.json; writes summary.json and
summary.md to --out. Per row: own count (the counts as published for sid, zhan, lead), missing at k_true, and from the
saved pencil the Rayleigh quotient of every true density (drift over spread under the operator).

Run:  python exp73_summary.py --runs <cons_runs> --out results/conservation
      python exp73_summary.py --learned <dir of nb15's outputs> --out results/conservation
"""

import argparse
import glob
import json
import os
import re

import numpy as np

import conslaw as C

SEEDS = list(range(42, 52))


def load(runs, cond, name, pde):
    out = {}
    for s in SEEDS:
        f = os.path.join(runs, cond, f"{name}_{pde}_s{s}.json")
        if os.path.exists(f):
            with open(f) as h:
                out[s] = json.load(h)
            z = os.path.splitext(f)[0] + ".npz"
            if os.path.exists(z):
                d = np.load(z)
                N, D, Vt, V = d["N"], d["D"], d["Vt"], d["V"]
                out[s]["truth_rq"] = [float(v @ N @ v / (v @ D @ v)) for v in Vt.T]
                out[s]["missing_scaled"] = C.missing(V[:, :Vt.shape[1]], Vt, D)[0]
    return out


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def rng(v):
    return f"{np.min(v):.1e} .. {np.max(v):.1e}" if len(v) else "-"


def learned(dirname, out):
    """LA1-LA4 from <dir>/fins-stepper_kdv_s{s}.json/.npz and <dir>/exp74-stepper_s{s}.json, s = 42-44."""
    rows, v = {}, {}
    for s in (42, 43, 44):
        f73 = os.path.join(dirname, f"fins-stepper_kdv_s{s}.json")
        f74 = os.path.join(dirname, f"exp74-stepper_s{s}.json")
        if not (os.path.exists(f73) and os.path.exists(f74)):
            continue
        with open(f73) as h:
            d73 = json.load(h)
        with open(f74) as h:
            d74 = json.load(h)
        z = np.load(os.path.splitext(f73)[0] + ".npz")
        N, D, Vt, V = z["N"], z["D"], z["Vt"], z["V"]
        rq = [float(t @ N @ t / (t @ D @ t)) for t in Vt.T]
        miss5 = C.missing(V[:, :5], Vt[:, :5], D)[0]
        err = {int(round(g["rank"])): g.get("coef_error") for g in d74["graded"]}
        rows[s] = dict(count73=d73["own_count"], missing5=miss5, rq=rq, count74=d74["own_count"], coef74=err,
                       rollout=d73.get("rollout_error"))
    if rows:
        v["LA1"] = (sum(r["missing5"] <= 0.05 for r in rows.values()) == 3 and sum(r["count73"] == 5 for r in rows.values()) >= 2,
                    "missing of ranks 2-10 in the five lowest " + ", ".join(f"{r['missing5']:.3f}" for r in rows.values())
                    + "; counts " + ", ".join(str(r["count73"]) for r in rows.values()))
        v["LA2"] = (all(max(r["rq"][:5]) <= 1e-2 and min(r["rq"][5:7]) >= 1e-2 for r in rows.values()),
                    "; ".join(" ".join(f"{q:.1e}" for q in r["rq"]) for r in rows.values()))
        ok3 = [r["count74"] == 3 for r in rows.values()]
        okc = [all(r["coef74"].get(R) is not None and r["coef74"][R] <= tol for R, tol in ((0, 1e-3), (2, 1e-3), (4, 5e-2)))
               for r in rows.values()]
        v["LA3"] = (sum(ok3) >= 2 and all(okc), "counts " + ", ".join(str(r["count74"]) for r in rows.values())
                    + "; coefficient errors " + "; ".join(str(r["coef74"]) for r in rows.values()))
        v["LA4"] = (all(r["count74"] < r["count73"] for r in rows.values()),
                    ", ".join(f"{r['count74']} < {r['count73']}" for r in rows.values()))
    res = dict(rows=rows, verdicts={k: dict(met=bool(a), detail=b) for k, (a, b) in v.items()})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "learned_summary.json"), "w") as h:
        json.dump(res, h, indent=1)
    lines = ["# exp73 / exp74 through learned KdV steppers (seeds 42-44)", ""]
    lines += [f"- {k}: {'MET' if a else 'NOT MET'} -- {b}" for k, (a, b) in v.items()]
    with open(os.path.join(out, "learned_summary.md"), "w") as h:
        h.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def verdicts(summ, mult, runs, mk):
    """CL1-CL8, MU1-MU3 with the missing values under key mk ('missing': registered, 'missing_scaled')."""
    v = {}
    g = summ.get
    kd = g("clean/fins/kdv")
    if kd:
        ce = kd.get("coef_error_max_by_rank", {})
        d = load(runs, "clean", "fins", "kdv")
        ok_coef = sum(all((gg["coef_error"] is not None and gg["coef_error"] <= (1e-3 if round(gg["rank"]) == 14 else 1e-4))
                          for gg in d[s]["graded"]) and len(d[s]["graded"]) == 7 for s in d)
        v["CL1"] = (kd["count_ok"] >= 9 and sum(m <= 1e-4 for m in kd[mk]) == 10 and ok_coef >= 9,
                    f"count 7 on {kd['count_ok']}/10, missing <= 1e-4 on {sum(m <= 1e-4 for m in kd[mk])}/10, "
                    f"coefficients on {ok_coef}/10 (max by rank {ce})")
        fe = kd.get("flux_error_by_rank", {})
        okf = [sum(e <= 1e-4 for e in fe.get(R, [])) for R in (2, 4, 6)]
        v["CL4"] = (all(n == 10 for n in okf) and sum(e <= 1e-3 for e in fe.get(8, [])) == 10
                    and sum(e <= 1e-2 for e in fe.get(10, [])) >= 8,
                    f"ranks 2/4/6 <= 1e-4 on {okf}, rank 8 <= 1e-3 on {sum(e <= 1e-3 for e in fe.get(8, []))}, "
                    f"rank 10 <= 1e-2 on {sum(e <= 1e-2 for e in fe.get(10, []))} (of {len(fe.get(2, []))})")
    b = g("clean/fins/bo")
    if b:
        okb = sum(c == 4 and m <= 1e-8 for c, m in zip(b["counts"], b[mk]))
        v["CL2"] = (okb >= 9, f"count 4 and missing <= 1e-8 on {okb}/10")
    ks, bu = g("clean/fins/ks"), g("clean/fins/burgers")
    if ks and bu:
        okk = sum(c == 1 and m <= 1e-8 for c, m in zip(ks["counts"], ks[mk]))
        okg = sum(c == 1 and m <= 1e-8 for c, m in zip(bu["counts"], bu[mk]))
        v["CL3"] = (okk == 10 and okg == 10, f"KS {okk}/10, Burgers {okg}/10")
    dtf, dte = g("clean/dt-fd/kdv"), g("clean/dt-eq/kdv")
    if dtf and dte:
        a, c = sum(m >= 0.5 for m in dtf[mk]), sum(m <= 1e-5 for m in dte[mk])
        v["CL5"] = (a >= 8 and c == 10, f"FD missing >= 0.5 on {a}/10; equation's u_t <= 1e-5 on {c}/10")
    se, zh, le = g("clean/sid-eq/kdv"), g("clean/zhan/kdv"), g("clean/lead/kdv")
    if se and zh and le:
        a = sum(c != 7 for c in se["counts"])
        z = sum(c != 7 for c in zh["counts"])
        l_ = sum(c == 7 and m <= 1e-4 for c, m in zip(le["counts"], le[mk]))
        v["CL6"] = (a >= 8 and z >= 8 and l_ >= 9, f"sid count != 7 on {a}/10, zhan on {z}/10, lead 7 and <= 1e-4 on {l_}/10")
    n3, n3d, n2d = g("n1e-3/fins/kdv"), g("n1e-3/fins-dn/kdv"), g("n1e-2/fins-dn/kdv")
    if n3 and n3d and n2d:
        a = sum(m >= 0.5 for m in n3[mk])
        c = sum(m <= 0.05 for m in n3d[mk])
        e = sum(m <= 0.2 for m in n2d[mk])
        v["CL7"] = (a >= 8 and c >= 8 and e >= 8, f"plain 1e-3 >= 0.5 on {a}/10; --denoise 1e-3 <= 0.05 on {c}/10, "
                                                   f"1e-2 <= 0.2 on {e}/10")
    bd, bn = g("clean/dt-fd/bo"), g("n1e-2/fins-dn/bo")
    if b and bd and bn:
        a = sum(x < y for x, y in zip(b[mk], bd[mk]))
        c = sum(m <= 0.1 for m in bn[mk])
        v["CL8"] = (a == 10 and c >= 8, f"fins below dt on {a}/10; --denoise 1e-2 <= 0.1 on {c}/10")
    if mult:
        m1 = sum(x["own_count"] == 5 for x in mult.values())
        m2 = sum(x[mk] <= 1e-4 for x in mult.values())
        m3 = sum(all(h is None or h <= 1e-4 for h in [gg.get("helmholtz_rel") for gg in x["graded"]]) for x in mult.values())
        v["MU1"] = (m1 >= 9 and m2 == 10 and m3 >= 9, f"count 5 on {m1}/10, missing <= 1e-4 on {m2}/10, Helmholtz on {m3}/10")
        pairs = [p for x in mult.values() for p in x["pairing"]]
        sh = [e["share"] for p in pairs for e in p["noether"] if e["rank"] in (2, 4, 6) and e["share"] is not None]
        zero = all(any(e["rank"] == 0 and e["image"] == "0" for e in p["noether"]) for p in pairs)
        okp = sum(all(e["share"] is not None and e["share"] >= 0.9999 for e in p["noether"] if e["rank"] in (2, 4, 6))
                  and sum(e["rank"] in (2, 4, 6) for e in p["noether"]) == 3 for p in pairs)
        v["MU2"] = (okp == len(pairs) == 30 and zero, f"{okp}/{len(pairs)} pairs, min share {min(sh) if sh else float('nan'):.6f}, "
                                                     f"Casimir {zero}")
        ok3 = 0
        for p in pairs:
            w1 = [o for o in p["operators"] if o["weight"] == 1][0]
            w3 = [o for o in p["operators"] if o["weight"] == 3][0]
            coef = dict((t.split(" ", 1)[1], float(t.split(" ", 1)[0])) for t in re.findall(r"[+-][0-9.e+-]+ [^+-]+?(?= [+-]|$)", w3["operator"]))
            want = {"D^3": 0.25, "u D^1": 1.0, "u_x 1": 0.5}
            close = all(abs(coef.get(k, 0.0) - val) <= 1e-3 for k, val in want.items())
            ok3 += int(close and len(w3["lam"]) > 1 and w3["lam"][1] >= 0.1 and w1["operator"].strip() == "+1 D^1")
        v["MU3"] = (ok3 == len(pairs) == 30, f"{ok3}/{len(pairs)}")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--learned", default=None, help="directory of the learned-arm outputs (notebook nb15)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.learned:
        learned(args.learned, args.out)
        return
    os.makedirs(args.out, exist_ok=True)
    rows, table = {}, []
    for f in sorted(glob.glob(os.path.join(args.runs, "*", "*_s*.json"))):
        m = re.match(r"(.+)_([a-z]+)_s(\d+)\.json$", os.path.basename(f))
        cond = os.path.basename(os.path.dirname(f))
        if not m or cond == "mult":
            continue
        rows.setdefault((cond, m.group(1), m.group(2)), None)
    summ = {}
    for (cond, name, pde) in sorted(rows):
        d = load(args.runs, cond, name, pde)
        if not d:
            continue
        kt = next(iter(d.values()))["k_true"]
        counts = [d[s]["own_count"] for s in sorted(d)]
        miss = [d[s]["missing"] for s in sorted(d)]
        miss_s = [d[s].get("missing_scaled", float("nan")) for s in sorted(d)]
        e = dict(n=len(d), k_true=kt, counts=counts, missing=miss, missing_scaled=miss_s,
                 count_ok=int(sum(c == kt for c in counts)), missing_median=med(miss), missing_scaled_median=med(miss_s))
        if "graded" in next(iter(d.values())):
            per = {}
            for s in d:
                for g in d[s].get("graded", []):
                    if g["coef_error"] is not None:
                        per.setdefault(int(round(g["rank"])), []).append(g["coef_error"])
            e["coef_error_max_by_rank"] = {R: float(np.max(v)) for R, v in sorted(per.items())}
        if "fluxes" in next(iter(d.values())):
            fl = {}
            for s in d:
                for g in d[s].get("fluxes", []):
                    fl.setdefault(g["rank"], []).append(g["coef_error"])
            e["flux_error_by_rank"] = {R: sorted(v) for R, v in sorted(fl.items())}
        tr = [d[s]["truth_rq"] for s in d if "truth_rq" in d[s]]
        if tr:
            e["truth_rq_max"] = np.max(np.abs(np.array(tr)), 0).tolist()
        summ[f"{cond}/{name}/{pde}"] = e
        table.append(f"| {pde} | {cond} | {name} | {kt} | {e['count_ok']}/{e['n']} ({', '.join(map(str, counts))}) | "
                     f"{e['missing_median']:.1e} [{rng(miss)}] | {e['missing_scaled_median']:.1e} [{rng(miss_s)}] |")
    mult = {}
    for s in SEEDS:
        f = os.path.join(args.runs, "mult", f"exp74_s{s}.json")
        if os.path.exists(f):
            with open(f) as h:
                mult[s] = json.load(h)
            z = np.load(os.path.splitext(f)[0] + ".npz")
            mult[s]["missing_scaled"] = C.missing(z["V"][:, :z["Vt"].shape[1]], z["Vt"], z["D"])[0]
    summ["mult"] = {str(s): dict(own_count=v["own_count"], missing=v["missing"], missing_scaled=v["missing_scaled"],
                                 helmholtz=[g.get("helmholtz_rel") for g in v["graded"]],
                                 coef_error=[g.get("coef_error") for g in v["graded"]],
                                 pairing=v.get("pairing")) for s, v in mult.items()}

    v = verdicts(summ, mult, args.runs, "missing")
    vs = verdicts(summ, mult, args.runs, "missing_scaled")
    summ["verdicts"] = {k: dict(met=bool(a), detail=b) for k, (a, b) in v.items()}
    summ["verdicts_scaled"] = {k: dict(met=bool(a), detail=b) for k, (a, b) in vs.items()}
    with open(os.path.join(args.out, "summary.json"), "w") as h:
        json.dump(summ, h, indent=1)
    md = ["# exp73 / exp74: conserved densities and multipliers (seeds 42-51, data seed 1000 + s)", "",
          "| pde | condition | method | true | count = true (counts) | missing (registered computation), median [range] | "
          "missing (scaled metric), median [range] |", "|---|---|---|---|---|---|---|"]
    md += table
    md += ["", "## Verdicts (registered computation of missing)", ""]
    md += [f"- {k}: {'MET' if a else 'NOT MET'} -- {b}" for k, (a, b) in v.items()]
    md += ["", "## Verdicts with missing in the scaled metric (post hoc)", ""]
    md += [f"- {k}: {'MET' if a else 'NOT MET'} -- {b}" for k, (a, b) in vs.items()]
    with open(os.path.join(args.out, "summary.md"), "w") as h:
        h.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
