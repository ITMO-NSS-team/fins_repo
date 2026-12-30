"""Experiment 76 -- ablations of the conservation pencil (exp73): which component carries which property.

posthoc  on saved exp73 pencils (N, D and the truth in the npz next to each json; baseline runs are only rescored in
         the clean metric at their own count); every score (missing, containment)
         in one metric per data seed: the D of the clean evaluation states at exp73's frozen starts (K 64, every 32),
         so noisy runs and other horizons are scored like the clean ones (the data's own D, exp73's registered metric,
         is kept as missing_data_metric for the method's row):
  normaliser  D (spread over the start states, the method) against diag(D) (each functional scaled by its spread,
              correlations dropped: unit coefficient norm in standardised coordinates, the SVD baselines' scaling) and
              none (unit coefficient norm in the raw coordinates); own count (FINS's gap rule) and missing at k_true;
  count rule  fixed thresholds on the method's |lambda| (count = #|lambda| < tau) against the gap rule;
  readout     per true density, the best single eigenvector of the k_true lowest (largest D-metric containment) against
              the best vector of the graded readout (conslaw.grade_readout); coefficient error relative to the true
              density after scaling both to the true density's leading coefficient, over the whole class, coordinates
              scaled by the spread (mixing with other ranks counts as error).
raw      the quotient by total derivatives removed (KdV, ranks 1..R_max, every monomial): the pencil as is (0/0
         directions regularised by the ridge), the pencil restricted to the range of D (directions whose functional
         varies across the states, D scaled by each density field's rms over the states and the grid; relative cut
         --range-tol), exp73's dt row with the equation's u_t (plain and restricted), Zhan and SID (the equation's u_t);
         scored by the functionals' values on the evaluation states against the quotient class's truth.

Run:  python exp76_ablation.py posthoc --runs <dir> [<dir> ...] --out ablation_posthoc.json
      python exp76_ablation.py raw --data-seed 1007 --out raw_s7.json
"""

import argparse
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import exp73_conservation as e73                           # noqa: E402
import exp75_two_stage as e75                              # noqa: E402
import jets as J                                           # noqa: E402

THRESHOLDS = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
CLASSES, CLEAN_D = {}, {}


# ---------------------------------------------------------------------------------------------------------------------
# posthoc

def ordered(lam, V, by_modulus):
    if by_modulus:
        o = np.argsort(np.abs(lam))
        return lam[o], V[:, o]
    return lam, V


def best_errors(Vc, Vt, D):
    """Per true density: (index of the best column of Vc by D-metric containment, its containment, the coefficient
    error after scaling both to the true density's leading coefficient, coordinates scaled by the spread)."""
    s = np.sqrt(np.clip(np.diag(D), 1e-300, None))
    out = []
    for j in range(Vt.shape[1]):
        t = Vt[:, j]
        cont = [C.containment(Vc[:, [i]], t, D) for i in range(Vc.shape[1])]
        i = int(np.argmax(cont))
        lead = int(np.argmax(np.abs(t * s)))
        v = Vc[:, i]
        if v[lead] == 0:
            out.append((i, cont[i], float("inf")))
            continue
        tn, vn = t / t[lead] * s, v / v[lead] * s
        out.append((i, float(cont[i]), float(np.linalg.norm(vn - tn) / np.linalg.norm(tn))))
    return out


def clean_metric(pde, data_seed, n):
    """D of the clean evaluation states at exp73's frozen starts, for scoring."""
    key = (pde, data_seed, n)
    if key not in CLEAN_D:
        st = e73.SETUPS[pde]
        if pde not in CLASSES:
            ns = SimpleNamespace(weight=None, rmax=None, degree=None, order=None)
            CLASSES[pde] = e73.make_class(pde, st, ns)
        u = e73.evaluation_data(pde, st, n, data_seed)
        c = CLASSES[pde].functionals(np.concatenate([u[:, :, j] for j in range(0, u.shape[2] - 64, 32)]))
        c = c - c.mean(1, keepdims=True)
        CLEAN_D[key] = c @ c.T
    return CLEAN_D[key]


def posthoc_one(npz, js):
    z = np.load(npz)
    with open(js) as f:
        d = json.load(f)
    N, D, Vt = z["N"], z["D"], z["Vt"]
    Dsc = clean_metric(d["pde"], d["data_seed"], d["n"])
    kt, p = Vt.shape[1], N.shape[0]
    lag = (bool(d.get("denoise")) or bool(d.get("weak"))) and d.get("method") == "fins" and d.get("op") == "exact" \
        and not d.get("no_lagdiff")
    cap = min(24, p - 1)
    res = dict(file=os.path.basename(js), pde=d["pde"], op=d["op"], noise=d["noise"], denoise=d.get("denoise"),
               no_lowpass=d.get("no_lowpass"), no_lagdiff=d.get("no_lagdiff"), weak=d.get("weak", 0), K=d["K"],
               seed=d.get("seed"),
               data_seed=d["data_seed"], k_true=kt)
    for name, Dn in (("spread", D), ("diag", np.diag(np.diag(D))), ("none", np.eye(p))):
        lam, V = ordered(*C.solve(N, Dn), lag)
        k, ratio = C.own_count(np.abs(lam), cap=cap)
        res[name] = dict(count=k, ratio=ratio, missing=C.missing(V[:, :kt], Vt, Dsc)[0],
                         missing_own=C.missing(V[:, :k], Vt, Dsc)[0] if k else float(kt),
                         lowest=[float(v) for v in lam[:kt + 3]])
        if name == "spread":
            res[name]["missing_data_metric"] = C.missing(V[:, :kt], Vt, D)[0]
            a = np.abs(lam)
            res["thresholds"] = {f"{tau:g}": int(np.sum(a < tau)) for tau in THRESHOLDS}
            if d.get("ranks") and kt:
                raw = best_errors(V[:, :kt], Vt, Dsc)
                _, W, _ = C.grade_readout(V[:, :kt], d["ranks"], D)
                gr = best_errors(W, Vt, Dsc)
                tr = [float(np.dot(d["ranks"], np.abs(Vt[:, j]) > 0) / (np.abs(Vt[:, j]) > 0).sum())
                      for j in range(kt)]
                res["readout"] = dict(ranks=tr, raw=[e for _, _, e in raw], raw_containment=[c for _, c, _ in raw],
                                      graded=[e for _, _, e in gr], graded_containment=[c for _, c, _ in gr])
    return res


def baseline_one(npz, js):
    """A baseline run (dt, sid, zhan, lead) scored in the clean metric: its own count and its vectors."""
    z = np.load(npz)
    with open(js) as f:
        d = json.load(f)
    V, Vt = z["V"], z["Vt"]
    kt, k = Vt.shape[1], int(d["own_count"])
    Dsc = clean_metric(d["pde"], d["data_seed"], d["n"])
    return dict(file=os.path.basename(js), baseline=True, method=d["method"], ut=d.get("ut"), pde=d["pde"],
                op=d["op"], noise=d["noise"], denoise=d.get("denoise"), K=d["K"], data_seed=d["data_seed"], k_true=kt,
                count=k, missing=C.missing(V[:, :kt], Vt, Dsc)[0],
                missing_own=C.missing(V[:, :k], Vt, Dsc)[0] if k else float(kt),
                missing_data_metric=C.missing(V[:, :kt], Vt, z["D"])[0])


def posthoc(args):
    rows = []
    for r in args.runs:
        for js in sorted(glob.glob(os.path.join(r, "*.json"))):
            npz = os.path.splitext(js)[0] + ".npz"
            if not os.path.exists(npz):
                continue
            with open(js) as f:
                d = json.load(f)
            tag = os.path.basename(os.path.normpath(r))
            if d.get("method") in ("dt", "sid", "zhan", "lead"):
                rows.append(dict(baseline_one(npz, js), dir=tag))
                e = rows[-1]
                print(f"{r}/{e['file']}: k {e['k_true']}; count {e['count']}, missing (clean metric) {e['missing']:.2e}, "
                      f"at the count {e['missing_own']:.2e}")
                continue
            if d.get("method") != "fins":
                continue
            rows.append(dict(posthoc_one(npz, js), dir=tag))
            e = rows[-1]
            print(f"{r}/{e['file']}: k {e['k_true']}; counts spread {e['spread']['count']}, diag {e['diag']['count']}, "
                  f"none {e['none']['count']}; missing (clean metric) spread {e['spread']['missing']:.2e} (data "
                  f"metric {e['spread']['missing_data_metric']:.2e}), diag {e['diag']['missing']:.2e}; thresholds "
                  + " ".join(f"{k}:{v}" for k, v in e["thresholds"].items())
                  + (f"; readout median error raw {np.median(e['readout']['raw']):.1e}, graded "
                     f"{np.median(e['readout']['graded']):.1e}" if "readout" in e else ""))
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"saved {args.out}")


# ---------------------------------------------------------------------------------------------------------------------
# raw: no quotient by total derivatives

def range_solve(N, D, s_field, tol):
    """The pencil on the range of D: coordinates scaled by the density fields' rms, directions of D below tol x its
    largest eigenvalue removed (functionals that do not vary across the states: total derivatives), then exp73's
    solve; eigenvectors back in the original coordinates. Returns (lam, V, dimension removed)."""
    Ds = D / np.outer(s_field, s_field)
    Ns = N / np.outer(s_field, s_field)
    w, Q = np.linalg.eigh(Ds)
    keep = w > tol * w.max()
    P = Q[:, keep]
    lam, Vr = C.solve(P.T @ Ns @ P, P.T @ Ds @ P)
    return lam, (P @ Vr) / s_field[:, None], int((~keep).sum())


def raw(args):
    st = e73.SETUPS["kdv"]
    t0 = time.time()
    cls = e73.LocalClass(st, SimpleNamespace(weight=None, rmax=None, degree=None, order=None))
    basis = []
    for R in range(1, st["rmax"] + 1):
        basis += J.monomials_of_rank(R, st["weight"])
    index = {b: i for i, b in enumerate(basis)}
    Vt = np.zeros((len(basis), cls.Vt.shape[1]))
    for i, b in enumerate(cls.basis):
        Vt[index[b]] = cls.Vt[i]
    kt = Vt.shape[1]
    u = e73.evaluation_data("kdv", st, args.n, args.data_seed)
    Nt = u.shape[2]
    starts = list(range(0, Nt - args.K, args.every))
    I = C.functionals(np.moveaxis(u, 2, 1), st["L"], basis)                    # [p, B, Nt]
    N, D, _, c0 = C.pencil_series(I, starts, args.K)
    states = np.concatenate([u[:, :, j] for j in starts])
    fields = C.local_fields(basis, st["L"])(states)
    s_field = np.sqrt((fields ** 2).mean(axis=(1, 2)))
    del fields
    ut = e73.equation_ut("kdv", states, st)
    Rt = C.functional_rates(states, ut, st["L"], basis)                         # [p, S]
    Ndt = Rt @ Rt.T
    spread = np.sqrt(np.diag(D) / c0.shape[1])
    Yt = Vt.T @ c0

    def scored(lam, V, k):
        return dict(count=k, missing=e75.values_missing(V[:, :kt].T @ c0, Yt),
                    missing_own=e75.values_missing(V[:, :k].T @ c0, Yt) if k else float(kt),
                    lowest=[float(v) for v in lam[:kt + 6]])

    res = dict(data_seed=args.data_seed, p_raw=len(basis), p_quotient=len(cls.basis), k_true=kt,
               field_scale_range=[float(s_field.min()), float(s_field.max())])
    cap = min(40, len(basis) - 1)
    for name, Nm in (("fins", N), ("dt_eq", Ndt)):
        lam, V = C.solve(Nm, D)
        res[f"{name}_plain"] = scored(lam, V, C.own_count(lam, cap=cap)[0])
        lam, V, removed = range_solve(Nm, D, s_field, args.range_tol)
        res[f"{name}_range"] = scored(lam, V, C.own_count(lam, cap=min(cap, len(lam) - 1))[0])
        res[f"{name}_range"]["removed"] = removed
    sv, Vz, kz = e73.zhan_count(I, spread)
    res["zhan"] = scored(sv, Vz, kz)
    sn, Vs, ks = e73.sid_count(Rt, spread)
    res["sid_eq"] = scored(sn, Vs, ks)
    w = np.linalg.eigvalsh(D / np.outer(s_field, s_field))
    res["D_scaled_spectrum_low"] = [float(v) for v in np.sort(w)[:len(basis) - len(cls.basis) + 4] / w.max()]
    res["seconds"] = time.time() - t0
    print(f"[kdv raw] data seed {args.data_seed}: {len(basis)} monomials ({len(cls.basis)} in the quotient), {kt} laws")
    for name in ("fins_plain", "fins_range", "dt_eq_plain", "dt_eq_range", "zhan", "sid_eq"):
        e = res[name]
        print(f"  {name}: count {e['count']}, missing {e['missing']:.2e}, at the count {e['missing_own']:.2e}"
              + (f", removed {e['removed']}" if "removed" in e else "") + "; lowest "
              + " ".join(f"{v:.1e}" for v in e["lowest"][:kt + 3]))
    print("  scaled D, lowest relative eigenvalues: " + " ".join(f"{v:.1e}" for v in res["D_scaled_spectrum_low"]))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"  saved {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("posthoc")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("raw")
    b.add_argument("--data-seed", type=int, default=1007)
    b.add_argument("--n", type=int, default=64)
    b.add_argument("--K", type=int, default=64)
    b.add_argument("--every", type=int, default=32)
    b.add_argument("--range-tol", type=float, default=1e-12)
    b.add_argument("--out", default=None)
    args = ap.parse_args()
    posthoc(args) if args.cmd == "posthoc" else raw(args)


if __name__ == "__main__":
    main()
