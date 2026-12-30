"""Summary and verdicts of exp75 (two-stage route) and exp76 (ablations), registered as TS1-TS4 and AB1-AB8 in
README_EXPERIMENTS.md (06.11). Missing in the clean metric throughout (exp76 posthoc).

Run:  python exp76_summary.py --posthoc ablation_posthoc.json --two-stage <dir> --raw <dir> --out results/conservation/ablation_summary
"""

import argparse
import glob
import json
import os

import numpy as np

TRUE_TERMS = {"kdv": {(1, 3, -1), (2, 1, -1)}, "ks": {(1, 2, -1), (1, 4, -1), (2, 1, -1)},
              "burgers": {(1, 2, -1), (2, 1, -1)}, "bo": {(1, 0, 0), (2, 1, -1)}}
LEVELS = (0.0, 1e-3, 1e-2)
TAUS = ("1e-10", "1e-08", "1e-06", "0.0001", "0.01")


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def load_two_stage(root):
    out = {}
    for f in glob.glob(os.path.join(root, "n*", "*.json")):
        d = json.load(open(f))
        out.setdefault((d["pde"], d["library"], float(d["noise"])), []).append(d)
    audit = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "stepper", "*.json")))]
    return out, audit


def terms_of(d):
    return {(int(j), int(k), 0 if mi >= 0 else -1) for j, k, mi, _ in d["terms"]}


def select(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def fins_rows(post, pde, noise, variant):
    """The pencil's rows in the clean metric: variant 'exact' (clean), 'denoised' or 'plain'."""
    if noise == 0:
        return [r for r in post if not r.get("baseline") and r["dir"] == "clean" and r["pde"] == pde]
    tag = {1e-3: "1e-3", 1e-2: "1e-2"}[noise]
    out = []
    for r in post:
        if r.get("baseline") or r["pde"] != pde or abs(r["noise"] - noise) > 1e-12 or r["K"] != 64:
            continue
        name = r["file"]
        if variant == "denoised" and r.get("denoise") and not r.get("no_lowpass") and not r.get("no_lagdiff") \
                and r["dir"] in (f"n{tag}", "noisecomp"):
            out.append(r)
        if variant == "plain" and not r.get("denoise") and r["dir"] in (f"n{tag}", "noisecomp") \
                and (name.startswith("fins_") or name.startswith("fins-plain")):
            out.append(r)
    return out


def verdict(ok):
    return "MET" if ok else "NOT MET"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posthoc", required=True)
    ap.add_argument("--two-stage", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    post = json.load(open(args.posthoc))
    ts, audit = load_two_stage(args.two_stage)
    raw = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.raw, "*.json")))]
    S, V, md = {}, {}, []

    # ---- two-stage table
    md.append("## Two-stage route (exp75) against the pencil; missing in the clean metric\n")
    md.append("| equation, library | noise | true terms | hard count right | hard missing (median, max) | "
              "pencil reading count right | pencil reading missing | the pencil (denoised): count right, missing |")
    md.append("|---|---|---|---|---|---|---|---|")
    tab = {}
    for (pde, lib) in (("kdv", "reference"), ("ks", "reference"), ("burgers", "reference"), ("bo", "oracle"),
                       ("bo", "reference")):
        for nz in LEVELS:
            rs = ts.get((pde, lib, nz), [])
            if not rs:
                continue
            kt = rs[0]["k_true"]
            tt = sum(terms_of(r) == TRUE_TERMS[pde] for r in rs)
            hr = sum(r["hard"]["own_count"] == kt for r in rs)
            hm = [r["hard"]["missing"] for r in rs]
            pr = sum(r["pencil"]["own_count"] == kt for r in rs)
            pm = [r["pencil"]["missing"] for r in rs]
            fr = fins_rows(post, pde, nz, "exact" if nz == 0 else "denoised")
            fc = sum(r["spread"]["count"] == kt for r in fr)
            fm = [r["spread"]["missing"] for r in fr]
            tab[(pde, lib, nz)] = dict(n=len(rs), true_terms=tt, hard_right=hr, hard_missing_median=med(hm),
                                       hard_missing_max=float(np.max(hm)), hard_missing=hm, pencil_reading_right=pr,
                                       pencil_reading_missing_median=med(pm), fins_n=len(fr), fins_right=fc,
                                       fins_missing_median=med(fm), fins_missing=fm)
            md.append(f"| {pde}, {lib} | {nz:g} | {tt}/{len(rs)} | {hr}/{len(rs)} | {med(hm):.1e}, {np.max(hm):.1e} | "
                      f"{pr}/{len(rs)} | {med(pm):.1e} | {fc}/{len(fr)}, {med(fm):.1e} |")
    S["two_stage"] = {f"{p}|{l}|{n:g}": v for (p, l, n), v in tab.items()}
    t1 = all(tab[(p, l, 0.0)]["n"] == 10 and sum((r["hard"]["own_count"] == r["k_true"] and r["hard"]["missing"] <= 1e-6)
                                                  for r in ts[(p, l, 0.0)]) >= 9
             for p, l in (("kdv", "reference"), ("ks", "reference"), ("burgers", "reference"), ("bo", "oracle")))
    V["TS1"] = verdict(t1)
    t2a = all(tab[(p, l, nz)]["hard_right"] >= 8 for p, l in (("kdv", "reference"), ("ks", "reference"),
                                                               ("burgers", "reference"), ("bo", "oracle"))
              for nz in (1e-3, 1e-2))
    t2b = all(tab[(p, l, nz)]["hard_missing_median"] < tab[(p, l, nz)]["fins_missing_median"]
              for p, l in (("kdv", "reference"), ("bo", "oracle")) for nz in (1e-3, 1e-2))
    V["TS2"] = verdict(t2a and t2b)
    t3 = all(sum(m >= 0.1 for m in tab[("bo", "reference", nz)]["hard_missing"]) >= 9 for nz in LEVELS) and \
        all(m <= 1e-10 for m in tab[("bo", "oracle", 0.0)]["fins_missing"]) and tab[("bo", "oracle", 0.0)]["fins_n"] == 10
    V["TS3"] = verdict(t3)

    # ---- audit
    md.append("\n## Audit of the learned steppers by the two-stage route (exp75 --op stepper)\n")
    md.append("| stepper | identified equation | hard count | one-step drift over spread, ranks 2-14: stepper | "
              "identified equation | the pencil through the rollouts (K 64) |")
    md.append("|---|---|---|---|---|---|")
    au = []
    for d in audit:
        a = d["audit"]
        md.append(f"| s{d['seed']} | {d['equation']} | {d['hard']['own_count']} | "
                  + " ".join(f"{v:.1e}" for v in a["one_step_stepper"]) + " | "
                  + " ".join(f"{v:.1e}" for v in a["one_step_two_stage"]) + " | "
                  + " ".join(f"{v:.1e}" for v in a["rollout_rq"]) + " |")
        r = dict(zip(a["ranks"], zip(a["one_step_stepper"], a["one_step_two_stage"])))
        au.append(dict(seed=d["seed"], equation=d["equation"], terms_true=terms_of(d) == TRUE_TERMS["kdv"],
                       hard=d["hard"]["own_count"], ratio14=r[14.0][0] / max(r[14.0][1], 1e-300),
                       ratio12=r[12.0][0] / max(r[12.0][1], 1e-300)))
    S["audit"] = au
    V["TS4"] = verdict(len(au) == 3 and sum(a["terms_true"] for a in au) >= 2 and sum(a["hard"] == 7 for a in au) >= 2
                       and all(a["ratio14"] >= 1e6 and a["ratio12"] >= 1e3 for a in au))

    # ---- normaliser, count rule, readout
    fins = [r for r in post if not r.get("baseline")]
    clean = [r for r in fins if r["dir"] == "clean"]
    den = [r for r in fins if r.get("denoise") and not r.get("no_lowpass") and not r.get("no_lagdiff") and r["K"] == 64]
    learned = [r for r in fins if r["op"] == "stepper"]
    md.append("\n## Normaliser (exp76 posthoc): own count right / median missing at k_true\n")
    md.append("| setting | runs | D | diag(D) | identity | diag(D) count above D's |")
    md.append("|---|---|---|---|---|---|")
    settings = [(f"{p} exact clean", [r for r in clean if r["pde"] == p]) for p in ("kdv", "bo", "ks", "burgers")]
    settings += [(f"{p} denoised {nz:g}", [r for r in den if r["pde"] == p and abs(r["noise"] - nz) < 1e-12])
                 for p in ("kdv", "bo", "ks", "burgers") for nz in (1e-3, 1e-2)]
    settings += [("kdv learned", learned)]
    norm = {}
    for name, rs in settings:
        if not rs:
            continue
        kt = rs[0]["k_true"]
        row = {v: (sum(r[v]["count"] == kt for r in rs), med([r[v]["missing"] for r in rs])) for v in ("spread", "diag", "none")}
        above = sum(r["diag"]["count"] > r["spread"]["count"] for r in rs)
        norm[name] = dict(runs=len(rs), above=above, **{v: list(x) for v, x in row.items()})
        md.append(f"| {name} | {len(rs)} | " + " | ".join(f"{row[v][0]}/{len(rs)}, {row[v][1]:.1e}" for v in
                                                          ("spread", "diag", "none")) + f" | {above}/{len(rs)} |")
    S["normaliser"] = norm
    ck = lambda rs, v: sum(r[v]["count"] != r["k_true"] for r in rs)
    kc, bc = [r for r in clean if r["pde"] == "kdv"], [r for r in clean if r["pde"] == "bo"]
    nl = [r for r in den if r["pde"] in ("kdv", "bo")] + learned
    a1 = ck(kc, "diag") >= 7 and ck(bc, "diag") >= 7 and \
        sum(r["diag"]["count"] > r["spread"]["count"] for r in nl) >= 0.8 * len(nl) and ck(kc, "none") >= 7
    V["AB1"] = verdict(a1)
    S["AB1_detail"] = dict(kdv_clean_diag_wrong=ck(kc, "diag"), bo_clean_diag_wrong=ck(bc, "diag"),
                           kdv_clean_identity_wrong=ck(kc, "none"), pooled_runs=len(nl),
                           pooled_diag_above=sum(r["diag"]["count"] > r["spread"]["count"] for r in nl))
    d2 = [r for r in den if (r["pde"] == "kdv") or (r["pde"] == "bo" and abs(r["noise"] - 1e-2) < 1e-12)]
    a2 = sum(r["diag"]["missing"] > r["spread"]["missing"] for r in d2) >= 0.8 * len(d2) and \
        all(r["spread"]["missing"] <= 1e-10 and r["diag"]["missing"] <= 1e-10 for r in clean)
    V["AB2"] = verdict(a2)
    S["AB2_counts"] = dict(denoised_runs=len(d2), diag_above=sum(r["diag"]["missing"] > r["spread"]["missing"] for r in d2),
                           clean_max_spread=max(r["spread"]["missing"] for r in clean),
                           clean_max_diag=max(r["diag"]["missing"] for r in clean))
    md.append("\n## Count rule (exp76 posthoc): runs counted right, fixed thresholds on |lambda| and the gap rule\n")
    md.append("| setting | runs | " + " | ".join(f"tau {t}" for t in TAUS) + " | gap |")
    md.append("|---|---|" + "---|" * (len(TAUS) + 1))
    rule = {}
    for name, rs in settings + [(f"K {K} {p}", [r for r in fins if r["dir"] == "ksweep" and r["K"] == K and r["pde"] == p
                                                and not r["noise"]]) for p in ("kdv", "bo") for K in (1, 2, 4, 8, 16, 32)]:
        if not rs:
            continue
        kt = rs[0]["k_true"]
        c = {t: sum(r["thresholds"][t] == kt for r in rs) for t in TAUS}
        g = sum(r["spread"]["count"] == kt for r in rs)
        rule[name] = dict(runs=len(rs), gap=g, **c)
        md.append(f"| {name} | {len(rs)} | " + " | ".join(str(c[t]) for t in TAUS) + f" | {g} |")
    S["count_rule"] = rule
    a3a = all(sum(r["thresholds"][t] == r["k_true"] for r in clean) >= 38 for t in TAUS[:4]) and \
        sum(r["spread"]["count"] == r["k_true"] for r in clean) >= 38 and len(clean) == 40 and \
        sum(r["thresholds"]["0.01"] > 4 for r in bc) >= 5
    gap_right = [r for r in fins if r["spread"]["count"] == r["k_true"]]
    a3b = all(any(r["thresholds"][t] != r["k_true"] for r in gap_right) for t in TAUS)
    V["AB3"] = verdict(a3a and a3b)
    S["AB3_detail"] = dict(clean_runs=len(clean), gap_right_runs=len(gap_right),
                           clean_right={**{t: sum(r["thresholds"][t] == r["k_true"] for r in clean) for t in TAUS},
                                        "gap": sum(r["spread"]["count"] == r["k_true"] for r in clean)},
                           bo_clean_tau_0_01_overcount=sum(r["thresholds"]["0.01"] > 4 for r in bc),
                           clean_wrong_at={t: [(r["file"], r["thresholds"][t], r["spread"]["lowest"][:r["k_true"] + 1])
                                               for r in clean if r["thresholds"][t] != r["k_true"]] for t in TAUS[:4]},
                           tau_failing_where_gap_right={t: sum(r["thresholds"][t] != r["k_true"] for r in gap_right)
                                                        for t in TAUS})
    md.append("\n## Readout (exp76 posthoc): median coefficient error per run, raw eigenvectors / graded readout\n")
    md.append("| setting | runs | raw (median over runs) | graded (median over runs) | graded below raw |")
    md.append("|---|---|---|---|---|")
    ro = {}
    for name, rs in settings:
        rs = [r for r in rs if "readout" in r]
        if not rs:
            continue
        rw = [med(r["readout"]["raw"]) for r in rs]
        gr = [med(r["readout"]["graded"]) for r in rs]
        below = sum(g < w for g, w in zip(gr, rw))
        ro[name] = dict(runs=len(rs), k_true=rs[0]["k_true"], raw=rw, graded=gr, below=below)
        md.append(f"| {name} | {len(rs)} | {med(rw):.1e} | {med(gr):.1e} | {below}/{len(rs)} |")
    S["readout"] = ro
    md.append("\nKS and Burgers runs record no readout (one density: exp73 stores no ranks for them).")
    a4a = all(sum(g <= 1e-6 for g in ro[f"{p} exact clean"]["graded"]) == 10 and
              sum(w >= 1 for w in ro[f"{p} exact clean"]["raw"]) >= 9 for p in ("kdv", "bo"))
    noisy = {k: v for k, v in ro.items() if "denoised" in k or "learned" in k}
    a4b = all(v["below"] >= 2 / 3 * v["runs"] for v in noisy.values())
    V["AB4"] = verdict(a4a and a4b)
    S["AB4_detail"] = dict(clean_clause=a4a, settings_scored=sorted(noisy))

    # ---- no quotient
    md.append("\n## Class without the quotient (exp76 raw, KdV, 134 monomials)\n")
    md.append("| arm | count (runs right) | counts | median missing |")
    md.append("|---|---|---|---|")
    rq = {}
    for arm in ("fins_plain", "fins_range", "dt_eq_plain", "dt_eq_range", "zhan", "sid_eq"):
        cs = [r[arm]["count"] for r in raw]
        ms = [r[arm]["missing"] for r in raw]
        rq[arm] = dict(counts=cs, missing=ms)
        md.append(f"| {arm} | {sum(c == 7 for c in cs)}/{len(raw)} | {min(cs)}-{max(cs)} | {med(ms):.1e} |")
    S["raw"] = rq
    a5 = len(raw) == 10 and all(r["fins_range"]["count"] == 7 and r["fins_range"]["missing"] <= 1e-10 and
                                r["fins_range"]["removed"] == 100 and r["fins_plain"]["count"] != 7 and
                                r["dt_eq_plain"]["count"] != 7 and r["dt_eq_range"]["count"] == 7 and
                                r["zhan"]["count"] >= 50 and r["sid_eq"]["count"] >= 50 for r in raw)
    V["AB5"] = verdict(a5)

    # ---- horizon
    md.append("\n## Horizon K (exp73 --K, posthoc): own count right / median missing\n")
    md.append("| setting | " + " | ".join(f"K {K}" for K in (1, 2, 4, 8, 16, 32, 64)) + " |")
    md.append("|---|" + "---|" * 7)
    hz = {}
    for p, nz, lab in (("kdv", 0, "kdv clean"), ("bo", 0, "bo clean"), ("kdv", 1e-2, "kdv 1e-2 denoised")):
        cells, hz[lab] = [], {}
        for K in (1, 2, 4, 8, 16, 32, 64):
            if K == 64:
                rs = [r for r in (clean if nz == 0 else den) if r["pde"] == p and abs(r["noise"] - nz) < 1e-12
                      and r["dir"] in ("clean", "n1e-2")]
            else:
                rs = [r for r in fins if r["dir"] == "ksweep" and r["K"] == K and r["pde"] == p
                      and abs(r["noise"] - nz) < 1e-12]
            if not rs:
                cells.append("-")
                continue
            kt = rs[0]["k_true"]
            c, m = sum(r["spread"]["count"] == kt for r in rs), med([r["spread"]["missing"] for r in rs])
            hz[lab][K] = dict(runs=len(rs), right=c, missing=m, max_missing=max(r["spread"]["missing"] for r in rs))
            cells.append(f"{c}/{len(rs)}, {m:.1e}")
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    S["horizon"] = {k: {str(K): v for K, v in d.items()} for k, d in hz.items()}
    a6 = all(hz["kdv clean"][K]["right"] >= 9 for K in hz["kdv clean"]) and \
        hz["bo clean"][1]["right"] <= 3 and hz["bo clean"][2]["right"] <= 3 and hz["bo clean"][32]["right"] >= 9 and \
        all(v["max_missing"] <= 1e-10 for lab in ("kdv clean", "bo clean") for v in hz[lab].values()) and \
        all(hz["kdv 1e-2 denoised"][64]["missing"] < hz["kdv 1e-2 denoised"][K]["missing"] for K in (2, 4, 8, 16, 32))
    V["AB6"] = verdict(a6)

    # ---- noise components
    md.append("\n## Noise handling (exp73, posthoc): own count right / median missing\n")
    md.append("| equation | noise | plain | low-pass only | lag only | both |")
    md.append("|---|---|---|---|---|---|")
    nc = {}
    for p in ("kdv", "bo", "ks", "burgers"):
        for nz in (1e-3, 1e-2):
            tag = {1e-3: "1e-3", 1e-2: "1e-2"}[nz]
            groups = dict(plain=fins_rows(post, p, nz, "plain"), both=fins_rows(post, p, nz, "denoised"),
                          lowpass=[r for r in fins if r["dir"] == "noisecomp" and r["pde"] == p and r.get("no_lagdiff")
                                   and abs(r["noise"] - nz) < 1e-12],
                          lag=[r for r in fins if r["dir"] == "noisecomp" and r["pde"] == p and r.get("no_lowpass")
                               and abs(r["noise"] - nz) < 1e-12])
            row = {}
            for g, rs in groups.items():
                if rs:
                    kt = rs[0]["k_true"]
                    row[g] = dict(runs=len(rs), right=sum(r["spread"]["count"] == kt for r in rs),
                                  missing=med([r["spread"]["missing"] for r in rs]),
                                  missing_data_metric=med([r["spread"]["missing_data_metric"] for r in rs]))
            nc[f"{p}|{tag}"] = row
            md.append(f"| {p} | {tag} | " + " | ".join(
                (f"{row[g]['right']}/{row[g]['runs']}, {row[g]['missing']:.1e}" if g in row else "-")
                for g in ("plain", "lowpass", "lag", "both")) + " |")
    S["noise_components"] = nc
    a7 = all(nc[f"kdv|{t}"]["both"]["missing"] < min(nc[f"kdv|{t}"][g]["missing"] for g in ("plain", "lowpass", "lag"))
             for t in ("1e-3", "1e-2")) and \
        all(nc["kdv|1e-3"][g]["missing"] >= 10 * nc["kdv|1e-3"]["both"]["missing"] for g in ("plain", "lowpass", "lag")) and \
        all(nc[f"bo|{t}"]["plain"]["right"] >= 7 for t in ("1e-3", "1e-2"))
    V["AB7"] = verdict(a7)

    # ---- baselines under noise
    base = [r for r in post if r.get("baseline") and r["dir"] == "basenoise"]
    md.append("\n## Ported baselines under noise (exp73, clean metric): own count right / median missing at k_true\n")
    md.append("| equation | noise | method | plain | low-passed | the pencil (denoised) |")
    md.append("|---|---|---|---|---|---|")
    bn = {}
    for p in ("kdv", "bo"):
        for nz in (1e-3, 1e-2):
            fr = fins_rows(post, p, nz, "denoised")
            fm = med([r["spread"]["missing"] for r in fr])
            for m in ("zhan", "lead", "sid", "dt"):
                cells = {}
                for lp in (False, True):
                    rs = [r for r in base if r["pde"] == p and r["method"] == m and abs(r["noise"] - nz) < 1e-12
                          and bool(r.get("denoise")) == lp]
                    if rs:
                        kt = rs[0]["k_true"]
                        cells[lp] = dict(runs=len(rs), right=sum(r["count"] == kt for r in rs),
                                         missing=med([r["missing"] for r in rs]))
                bn[f"{p}|{nz:g}|{m}"] = dict(plain=cells.get(False), lowpass=cells.get(True), fins_missing=fm)
                md.append(f"| {p} | {nz:g} | {m} | " + " | ".join(
                    (f"{cells[lp]['right']}/{cells[lp]['runs']}, {cells[lp]['missing']:.1e}" if lp in cells else "-")
                    for lp in (False, True)) + f" | {fm:.1e} |")
    S["baselines_noise"] = bn
    ok = True
    for m in ("zhan", "lead", "sid", "dt"):
        for nz in (1e-3, 1e-2):
            e = bn[f"kdv|{nz:g}|{m}"]
            for v in ("plain", "lowpass"):
                c = e[v]
                ok &= c["runs"] - c["right"] >= 9
                ok &= c["missing"] >= 10 * e["fins_missing"] if nz == 1e-3 else c["missing"] > e["fins_missing"]
    for v in ("plain", "lowpass"):
        e = bn["bo|0.001|lead"]
        ok &= e[v]["right"] >= 7 and e[v]["missing"] < e["fins_missing"]
        ok &= bn["bo|0.01|lead"][v]["runs"] - bn["bo|0.01|lead"][v]["right"] >= 7
        for nz in (1e-3, 1e-2):
            ok &= bn[f"bo|{nz:g}|zhan"][v]["runs"] - bn[f"bo|{nz:g}|zhan"][v]["right"] >= 9
            for p in ("kdv", "bo"):
                for m in ("sid", "dt"):
                    ok &= bn[f"{p}|{nz:g}|{m}"][v]["runs"] - bn[f"{p}|{nz:g}|{m}"][v]["right"] >= 9
    V["AB8"] = verdict(ok)

    # ---- re-scoring of the registered noise rows
    md.append("\n## Registered noise rows re-scored: median missing in the clean metric and in the data metric (where "
              "they were registered; conslaw.missing as fixed on 06.11)\n")
    md.append("| row | runs | count right | clean metric | data metric |")
    md.append("|---|---|---|---|---|")
    rs_ = {}
    for d_, p, lab in (("n1e-3", "kdv", "fins_kdv"), ("n1e-3", "kdv", "fins-dn_kdv"), ("n1e-2", "kdv", "fins_kdv"),
                       ("n1e-2", "kdv", "fins-dn_kdv"), ("n1e-2", "bo", "fins-dn_bo")):
        rr = [r for r in fins if r["dir"] == d_ and r["file"].startswith(lab + "_s")]
        if not rr:
            continue
        kt = rr[0]["k_true"]
        rs_[f"{d_}|{lab}"] = dict(runs=len(rr), right=sum(r["spread"]["count"] == kt for r in rr),
                                  clean=med([r["spread"]["missing"] for r in rr]),
                                  data=med([r["spread"]["missing_data_metric"] for r in rr]))
        e = rs_[f"{d_}|{lab}"]
        md.append(f"| {d_} {lab} | {e['runs']} | {e['right']} | {e['clean']:.2e} | {e['data']:.2e} |")
    S["rescored"] = rs_
    S["verdicts"] = V
    md.insert(0, "# Two-stage route and ablations of the conservation pencil (exp75, exp76): summary\n\nVerdicts: "
              + ", ".join(f"{k} {v}" for k, v in V.items()) + "\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(S, f, indent=1, default=float)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
