"""Experiment 74 -- equal-access two-stage rows for the tracer in a hidden flow (README_EXPERIMENTS.md, entries of
05.11.2026; request 1 of the 12.10 reviews).

Data of exp69 (16 trajectories of data seed 4000 + s at 128^2 in float64, q and c; exp69's cache). Arms:
  qc   -- weak SINDy on (q, c) with q observed, the access FINS's simulator arm has: q_t on the reference library in q plus
          exp61_wsindy's quasi-geostrophic completion (d_x(u q), d_y(v q), psi, psi_x, psi_y; psi = Lap^-1 q, u = -psi_y,
          v = psi_x); c_t on the reference library in c plus the transport columns d_x(u c), d_y(v c) with the same
          velocity. The identified system in local form (Lap psi_t = F_q, c_t = F_c) and its point symmetries in the
          degree-two class in (x, y, t, psi, c) (exp73): the number of singular values of the fitted system's
          determining rows below the registered tolerance (in scaled variables), and the exact algebra of the system with
          its coefficients rounded to three significant digits: its dimension, the projection onto (x, y, t, c), and the
          projection of the part that keeps a decaying psi, compared with the observed algebra.
  crot -- weak SINDy on c alone with a rotation-invariant library: Lap^n (c^j), n <= 2, j = 1..3, and a constant; the
          identified equation's algebra in exp69's class (exp69.determining2d, tolerance 1e-8) against the observed
          algebra and the seven fields H the hidden flow breaks.
  gate -- the residual gate: a closure whose relative weak residual exceeds GATE reports no algebra (applied to exp69's
          reference closure, read from its saved run, to crot and to qc).

Run:  python exp74_two_stage_qc.py regress --seed 7 --save <stem>
      python exp74_two_stage_qc.py run --runs <dir> --seeds 42,43,44,45,46,47,48,49,50,51 --threads 1
      python exp74_two_stage_qc.py summary --runs <dir> --seeds 42,...,51  (run also runs exp69 regress per seed)
      python exp74_two_stage_qc.py exact --runs <dir> --seeds 42,...,51    (post hoc: the unrounded fit's exact algebra)
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp45_neural_2d as e45                               # noqa: E402
import exp51_noise_weak as e51                             # noqa: E402
import exp61_wsindy as e61w                                # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402
import exp73_projected_algebra as e73                      # noqa: E402
import method_wsindy2d as mw2                              # noqa: E402

GATE = 0.1                      # relative weak residual above which a closure reports no algebra
TOL = 1e-8                      # relative singular value below which a direction of the determining rows is a symmetry
SIG = 3                         # significant digits of the rounded system
ADV = (("adv_x", 1, 0), ("adv_y", 0, 1))


def round_sig(v, n=SIG):
    """v rounded to n significant digits, as an exact rational of its decimal form."""
    if v == 0:
        return sp.Integer(0)
    return sp.nsimplify(float(f"{v:.{n}g}"), rational=True)


def c_transport_cols(w, Uq, Uc, KX, KY):
    """Weak columns of d_x(u c) and d_y(v c) on c's test functions, scaled as exp61_wsindy's completion (u c over
    sigma_q sigma_c), and their scales."""
    p = w.prep
    sq = float(np.std(Uq))
    cols = [[], []]
    for uq, uc in zip(Uq, Uc):
        psi, _, _ = e61w.qg_fields(KX, KY, uq, 0.0)
        ph = np.fft.fft2(psi, axes=(0, 1))
        u = np.real(np.fft.ifft2(-1j * KY[:, :, None] * ph, axes=(0, 1)))
        v = np.real(np.fft.ifft2(1j * KX[:, :, None] * ph, axes=(0, 1)))
        for i, (f, (_, px, qy)) in enumerate(zip((u * uc, v * uc), ADV)):
            cols[i].append(mw2.conv_nd(f / (sq * p["su"]), (p["Cx"][px], p["Cy"][qy], p["Ct"][0]), p["s"]).ravel())
    G = np.stack([np.concatenate(c) for c in cols], 1)
    M = np.array([(sq * p["su"]) ** -1 * p["sx"] ** -px * p["sy"] ** -qy for _, px, qy in ADV])
    return G, M


def fit_c(Uq, Uc, x, t, transport=True):
    """Weak SINDy on c: the reference library (and the transport columns): terms [(kind, key, coef)], resid, lam."""
    w = mw2.WSINDy2D(e61w.POLYS, e61w.MAX_D)
    b, Mlhs = w.prepare(Uc, x, x, t)
    local = list(w.terms)
    G, M = w.columns(Uc, [(j, p, q, -1) for j, p, q in local])
    names = [("loc", (j, p, q)) for j, p, q in local]
    if transport:
        k = 2 * np.pi * np.fft.fftfreq(Uc.shape[1], d=x[1] - x[0])
        KX, KY = np.meshgrid(k, k, indexing="ij")
        Ga, Ma = c_transport_cols(w, Uq, Uc, KX, KY)
        G, M = np.concatenate([G, Ga], 1), np.concatenate([M, Ma])
        names += [(n, None) for n, _, _ in ADV]
    W, lam, resid = w.mstls(G, b, M / Mlhs)
    terms = [(kind, key, float(cc)) for (kind, key), cc in zip(names, W) if cc != 0]
    return terms, float(resid), float(lam), dict(w.info)


def fit_c_rot(Uc, x, t):
    """Weak SINDy on c with the rotation-invariant library Lap^n (c^j), n <= 2, j = 1..3, and a constant."""
    w = mw2.WSINDy2D(e61w.POLYS, e61w.MAX_D)
    b, Mlhs = w.prepare(Uc, x, x, t)
    local = list(w.terms)
    G, M = w.columns(Uc, [(j, p, q, -1) for j, p, q in local])
    ix = {k: i for i, k in enumerate(local)}
    ops = {0: {(0, 0): 1}, 1: {(2, 0): 1, (0, 2): 1}, 2: {(4, 0): 1, (2, 2): 2, (0, 4): 1}}
    cols, scales, names = [G[:, ix[(0, 0, 0)]]], [M[ix[(0, 0, 0)]]], [(0, 0)]
    for j in (1, 2, 3):
        for n, op in ops.items():
            lead = ix[(j,) + next(iter(op))]
            phys = sum(cf * G[:, ix[(j,) + pq]] / M[ix[(j,) + pq]] for pq, cf in op.items())
            cols.append(phys * M[lead])
            scales.append(M[lead])
            names.append((j, n))
    W, lam, resid = w.mstls(np.stack(cols, 1), b, np.array(scales) / Mlhs)
    terms = []
    for (j, n), cc in zip(names, W):
        if cc != 0:
            for pq, cf in (ops[n] if j else {(0, 0): 1}).items():
                terms.append(((j,) + pq, float(cc) * cf))
    named = [f"{float(cc):+.4g} " + ("1" if j == 0 else f"Lap^{n}(c^{j})") for (j, n), cc in zip(names, W) if cc != 0]
    return terms, " ".join(named), float(resid), float(lam), dict(w.info)


def lie_qc(q_terms, c_terms, scales):
    """exp73 on the identified (q, c) system: the singular values of the fitted system's determining rows (scaled
    variables, exact rationals of the fitted floats so that identities cancel exactly, rows normalised as in
    exp69.determining2d) and the rounded system's exact algebra with its analysis."""
    t0 = time.time()
    fit = e73.compute(e73.rhs_from_terms(q_terms, c_terms, scales, exact=True), True, progress=False)
    A = np.array([[float(v) for v in row] for row in fit["M"]])
    nrm = np.linalg.norm(A, axis=1)
    A = A[nrm > 0] / nrm[nrm > 0, None]
    smax = np.linalg.svd(A, compute_uv=False).max()
    ref = reference_spans()
    breaking = {}
    for name, row in zip(ref["names"], ref["basis"]):
        v = scaled_vec(row, fit["cols"], scales)
        breaking[name] = float(np.linalg.norm(A @ v) / np.linalg.norm(v) / smax)
    obs_in_fit = [k for k in OBSERVED if breaking[k] < TOL]
    t1 = time.time()
    rq = [(k, key, float(round_sig(cf))) for k, key, cf in q_terms]
    rc = [(k, key, float(round_sig(cf))) for k, key, cf in c_terms]
    rnd = e73.compute(e73.rhs_from_terms([(k, key, round_sig(cf)) for k, key, cf in q_terms],
                                         [(k, key, round_sig(cf)) for k, key, cf in c_terms], None, exact=True),
                      True, progress=False)
    _, out, an = e73.report(rnd, True, "rounded")
    out.update(fit_count=int((fit["sv"] < TOL).sum()), fit_sv=[float(v) for v in fit["sv"][:30]],
               fit_breaking=breaking, fit_observed_in=obs_in_fit,
               rounded_q=rq, rounded_c=rc, seconds=[t1 - t0, time.time() - t1],
               proj_equals_f=same_span(an["proj_rows"], ref["proj"]),
               decay_equals_observed=same_span(an["proj_decay_rows"], ref["decay"]))
    return out


REF = {}
TRUE_NAMES = ("d_x", "S", "rotation", "boost_x", "frame", "accel_x", "d_y", "boost_y", "accel_y", "d_t", "d_psi",
              "t d_psi", "t^2 d_psi", "d_c", "c d_c")     # exp73's echelon basis of case f, in its order
OBSERVED = ("d_x", "d_y", "d_t", "rotation", "S", "d_c", "c d_c")


def reference_spans():
    """The true system's algebra (exp73, case f; its echelon basis, named) and the projections of all its projectable
    fields and of those keeping a decaying psi, computed once."""
    if not REF:
        cfg = e73.CASES["f"]
        res = e73.compute(e73.bve_rhs(cfg["nu"], cfg["kappa"], cfg["beta"], True), True, progress=False)
        an = e73.analyse(res["N"], res["cols"], True)
        if len(res["N"]) != len(TRUE_NAMES):
            raise RuntimeError("exp73 case f: unexpected dimension")
        REF.update(proj=an["proj_rows"], decay=an["proj_decay_rows"], basis=res["N"], names=TRUE_NAMES)
    return REF


def scaled_vec(row, cols, scales):
    """Coefficients of a field given in physical (x, y, t, psi, c) in the scaled variables of rhs_from_terms."""
    Lx, Tm, sp_, sc = (float(v) for v in scales)
    s = (Lx, Lx, Tm, sp_, sc)
    return np.array([float(a) * np.prod([s[i] ** e for i, e in enumerate(m)]) / s[comp]
                     for a, (comp, m) in zip(row, cols)])


def same_span(A, B):
    if not A or not B:
        return bool(not A and not B)
    ra, rb = e73.rank(A), e73.rank(B)
    return bool(ra == rb == e73.rank(A + B))


def term_name(kind, key, coef):
    if kind == "loc":
        j, p, q = key
        d = "".join(f"d{ax}^{n}" if n > 1 else f"d{ax}" for ax, n in (("x", p), ("y", q)) if n)
        return f"{coef:+.6g} {d}(f^{j})" if j else f"{coef:+.6g}"
    return f"{coef:+.6g} {kind}"


def regress(args):
    s = args.seed
    g = e69.grid_of(args)
    q = e69.load(args, args.n_train, 4000 + s, "q", np.float64)
    c = e69.load(args, args.n_train, 4000 + s, "c", np.float64)
    Uq, Uc = (a.numpy().transpose(0, 2, 3, 1) for a in (q, c))
    x, t = g.x.numpy(), args.dt * np.arange(args.nt)
    out = dict(config=vars(args))

    # qc: q with exp61's completion at kd2 = 0, c with the transport columns
    t0 = time.time()
    lib = e61w.QGLib(Uq, x, t)
    qt, q_resid, q_lam = lib.fit(0.0)
    q_terms = [(d["kind"], tuple(d["key"][1:]) if d["kind"] == "loc" else None, d["c"]) for d in qt]
    c_terms, c_resid, c_lam, c_info = fit_c(Uq, Uc, x, t, transport=True)
    psi_rms = float(np.sqrt(np.mean([e61w.qg_fields(lib.KX, lib.KY, u, 0.0)[0] ** 2 for u in Uq[:4]])))
    d = e45.Data(g, c, args.dt)
    scales = (d.s["Lx"], d.s["T"], psi_rms, d.s["sigma"])
    qn = " ".join(term_name(*tm).replace("f^", "q^") for tm in q_terms)
    cn = " ".join(term_name(*tm).replace("f^", "c^") for tm in c_terms)
    print(f"[qc s{s}] q_t = {qn} (resid {q_resid:.3g}); c_t = {cn} (resid {c_resid:.3g}) ({time.time() - t0:.0f} s)",
          flush=True)
    gate_qc = max(q_resid, c_resid) <= GATE
    lie = lie_qc(q_terms, c_terms, scales)
    print(f"  fitted system: {lie['fit_count']} singular values below {TOL:g} (smallest "
          + " ".join(f"{v:.1e}" for v in lie["fit_sv"][:18]) + "); the true algebra's fields broken by "
          + ", ".join(f"{k} {v:.1e}" for k, v in lie["fit_breaking"].items())
          + f"; observed algebra in it: {', '.join(lie['fit_observed_in'])}\n"
          f"  rounded system: dimension {lie['dim']}, "
          f"projection onto (x, y, t, c) of rank {lie['proj_rank']} (equals the true system's: "
          f"{lie['proj_equals_f']}), decaying part's projection of rank {lie['proj_decay_rank']} (equals the observed "
          f"algebra: {lie['decay_equals_observed']}); gate {'passed' if gate_qc else 'failed'} "
          f"({lie['seconds'][0]:.0f} + {lie['seconds'][1]:.0f} s)", flush=True)
    out["qc"] = dict(q_terms=[[k, key, cf] for k, key, cf in q_terms], c_terms=[[k, key, cf] for k, key, cf in c_terms],
                     q_names=qn, c_names=cn, q_resid=q_resid, c_resid=c_resid, q_lam=q_lam, c_lam=c_lam,
                     scales=scales, gate=bool(gate_qc), lie=lie, c_wsindy={k: float(v) for k, v in c_info.items()})

    # crot: rotation-invariant library on c alone
    t0 = time.time()
    terms, name, resid, lam, info = fit_c_rot(Uc, x, t)
    Mdet = e69.determining2d(terms, d.s)
    sv, V = e69.algebra_of(Mdet, args.tol)
    rep = e69.algebra_report(V, d.s, args.kappa)
    gate_rot = resid <= GATE
    print(f"[crot s{s}] c_t = {name} (resid {resid:.3g}); algebra {rep}; gate {'passed' if gate_rot else 'failed'} "
          f"({time.time() - t0:.0f} s)", flush=True)
    out["crot"] = dict(terms=[[list(k), v] for k, v in terms], names=name, resid=resid, lam=lam, sv=sv[:30].tolist(),
                       algebra=rep, gate=bool(gate_rot), wsindy={k: float(v) for k, v in info.items()})
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save + ".json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"  saved {args.save}.json")


def jobs(args):
    """Per seed: this script's arms, and exp69's reference closure (weak SINDy on c alone) for the gate."""
    out = []
    for s in args.seeds.split(","):
        stem = os.path.join(args.runs, f"qc_s{s}")
        out.append((stem + ".json", ["exp74_two_stage_qc.py", "regress", "--seed", s, "--cache", args.cache,
                                     "--save", stem, "--threads", str(max(args.threads, 1))]))
        stem = os.path.join(args.runs, f"regress_s{s}")
        out.append((stem + ".json", ["exp69_hidden_tracer.py", "regress", "--seed", s, "--cache", args.cache,
                                     "--save", stem, "--threads", str(max(args.threads, 1))]))
    return out


def summary(args):
    rows = []
    for s in args.seeds.split(","):
        p = os.path.join(args.runs, f"qc_s{s}.json")
        if not os.path.exists(p):
            print(f"  missing {p}")
            continue
        with open(p) as f:
            r = json.load(f)
        qc, cr = r["qc"], r["crot"]
        ref = None
        pr = os.path.join(args.ref_runs or args.runs, f"regress_s{s}.json")
        if os.path.exists(pr):
            with open(pr) as f:
                ref = json.load(f)
        rows.append(dict(seed=int(s), q=qc["q_names"], c=qc["c_names"], q_resid=qc["q_resid"], c_resid=qc["c_resid"],
                         gate_qc=qc["gate"], fit_count=qc["lie"]["fit_count"],
                         fit_obs=len(qc["lie"]["fit_observed_in"]), fit_obs_names=qc["lie"]["fit_observed_in"],
                         dim=qc["lie"]["dim"],
                         proj=qc["lie"]["proj_rank"], decay=qc["lie"]["proj_decay_rank"],
                         proj_ok=qc["lie"]["proj_equals_f"], decay_ok=qc["lie"]["decay_equals_observed"],
                         crot=cr["names"], crot_resid=cr["resid"], crot_alg=cr["algebra"], gate_rot=cr["gate"],
                         ref_resid=None if ref is None else ref["resid"],
                         gate_ref=None if ref is None else bool(ref["resid"] <= GATE)))
    with open(os.path.join(args.runs, "summary.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| seed | q_t (qc) | c_t (qc) | resid q, c | fitted count (observed in) | rounded dim | projection | "
             "decaying | c_t (crot) | resid | crot algebra (dim, observed in, in H) | ref resid |", "|" + "---|" * 12]
    for r in rows:
        a = r["crot_alg"]
        lines.append(f"| {r['seed']} | {r['q']} | {r['c']} | {r['q_resid']:.2g}, {r['c_resid']:.2g} | {r['fit_count']} "
                     f"({r['fit_obs']}/7) | "
                     f"{r['dim']} | {r['proj']} ({'=' if r['proj_ok'] else '!='} true) | {r['decay']} "
                     f"({'=' if r['decay_ok'] else '!='} observed) | {r['crot']} | {r['crot_resid']:.2g} | "
                     f"{a['dim']}, {a['observed_in']}, {a['in_H']} | "
                     + ("-" if r["ref_resid"] is None else f"{r['ref_resid']:.2g}") + " |")
    ver = verdicts(args, rows)
    lines += ["", "Verdicts: " + "; ".join(f"{k} {'MET' if v[0] else 'NOT MET'} ({v[1]})" for k, v in ver.items())]
    text = "\n".join(lines)
    with open(os.path.join(args.runs, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


def exact(args):
    """Post hoc (not registered): the exact algebra of the unrounded fitted system, from the saved qc runs (exp73 on the
    exact rationals of the fitted floats): dimension, projection rank, decaying rank and the named fields it contains."""
    rows = []
    for s in args.seeds.split(","):
        p = os.path.join(args.runs, f"qc_s{s}.json")
        if not os.path.exists(p):
            print(f"  missing {p}")
            continue
        with open(p) as f:
            qc = json.load(f)["qc"]
        qt = [(k, tuple(key) if key else None, cf) for k, key, cf in qc["q_terms"]]
        ct = [(k, tuple(key) if key else None, cf) for k, key, cf in qc["c_terms"]]
        t0 = time.time()
        fit = e73.compute(e73.rhs_from_terms(qt, ct, qc["scales"], exact=True), True, progress=False)
        _, out, _ = e73.report(fit, True, "fitted, exact")
        kept = [k for k, v in out["named"].items() if v]
        rows.append(dict(seed=int(s), dim=out["dim"], projectable=out["projectable"], vertical=out["vertical"],
                         proj=out["proj_rank"], decay=out["proj_decay_rank"], kept=kept, basis=out["basis"],
                         seconds=time.time() - t0))
        print(f"  seed {s}: exact dimension {out['dim']}, projection {out['proj_rank']}, decaying "
              f"{out['proj_decay_rank']} ({time.time() - t0:.0f} s); kept: {', '.join(kept)}", flush=True)
    with open(os.path.join(args.runs, "exact.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| seed | exact dim | projectable | vertical | projection | decaying | named fields kept |",
             "|" + "---|" * 7]
    lines += [f"| {r['seed']} | {r['dim']} | {r['projectable']} | {r['vertical']} | {r['proj']} | {r['decay']} | "
              f"{', '.join(r['kept'])} |" for r in rows]
    text = "\n".join(lines)
    with open(os.path.join(args.runs, "exact.md"), "w") as f:
        f.write(text + "\n")
    print(text)


def verdicts(args, rows):
    """QC1-QC4, CR1 and G1 as registered on 05.11.2026 (README_EXPERIMENTS.md)."""
    n = len(rows)
    qc1 = qc2 = qc3 = qc4 = cr1 = cr1_ok = g1 = 0
    for r in rows:
        with open(os.path.join(args.runs, f"qc_s{r['seed']}.json")) as f:
            j = json.load(f)
        ct = {(k, tuple(key) if key else None): cf for k, key, cf in j["qc"]["c_terms"]}
        qt = {(k, tuple(key) if key else None): cf for k, key, cf in j["qc"]["q_terms"]}
        cset = {("adv_x", None), ("adv_y", None), ("loc", (1, 2, 0)), ("loc", (1, 0, 2))}
        qc1 += bool(set(ct) == cset and all(abs(ct[(a, None)] + 1) <= 1e-3 for a in ("adv_x", "adv_y"))
                    and all(abs(ct[("loc", k)] - 0.05) <= 1e-3 for k in ((1, 2, 0), (1, 0, 2))))
        qc2 += bool(set(qt) == {("adv_x", None), ("adv_y", None)} and all(abs(v + 1) <= 0.02 for v in qt.values()))
        qc3 += bool(r["dim"] == 15 and r["proj_ok"] and r["decay_ok"] and r["proj"] == 12 and r["decay"] == 7)
        qc4 += bool("rotation" not in r["fit_obs_names"])
        crt = j["crot"]["terms"]
        lap_only = (sorted(tuple(k) for k, _ in crt) == [(1, 0, 2), (1, 2, 0)]
                    and abs(crt[0][1] - crt[1][1]) == 0 and 0.035 <= crt[0][1] <= 0.06)
        if lap_only:
            cr1 += 1
            a = j["crot"]["algebra"]
            cr1_ok += bool(a["dim"] == 14 and a["in_H"] == 7 and a["contains"]["rotation"])
        g1 += bool(r["ref_resid"] is not None and r["ref_resid"] > GATE and r["crot_resid"] > GATE
                   and r["q_resid"] <= GATE and r["c_resid"] <= GATE)
    return {"QC1": (qc1 >= 9, f"{qc1}/{n}"), "QC2": (qc2 >= 9, f"{qc2}/{n}"), "QC3": (qc3 >= 9, f"{qc3}/{n}"),
            "QC4": (qc4 >= 9, f"{qc4}/{n}"),
            "CR1": (cr1 >= 8 and cr1_ok == cr1, f"Laplacian alone {cr1}/{n}, algebra as predicted on {cr1_ok}"),
            "G1": (g1 == n == 10, f"{g1}/{n}")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["regress", "run", "summary", "exact"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--runs", default=os.path.join(e69.RESULTS, "tracer_qc_runs"))
    ap.add_argument("--ref-runs", default=None, help="exp69's runs (regress_s<seed>.json); default --runs")
    ap.add_argument("--cache", default=os.path.join(e69.RESULTS, "tracer_cache"))
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--score", type=float, default=4.5)
    ap.add_argument("--nt", type=int, default=51)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.what == "run":
        e51.run(args, jobs(args))
    else:
        {"regress": regress, "summary": summary, "exact": exact}[args.what](args)


if __name__ == "__main__":
    main()
