"""Post hoc analyses of exp89 (D89), written after the registered runs (12.11.2026); not registered.

(1) bo: A81's refinement count with its round-off floor raised from 1e-14 to 1e-13 -- MixKlass reduces to 150
    monomials at weight 5, four times A81's class, and its round-off reaches 5.7e-14 on the registered runs -- and the
    Noether pairing at that count, for the two seeds whose registered count stopped at 3 (125, 131).
(2) fkdv: the multiplier count with two equation-free checks of the graded readout added (a direction counts only if
    its graded weight is invariant, residual < 1e-2, and its Helmholtz defect is < 1e-6), from the registered json for
    every seed; and the pairing recomputed without the rejected directions where the registered own count took a
    fourth one (127, 131).

  python exp89_posthoc.py bo --seed 125 --out d89_posthoc/bo_s125.json
  python exp89_posthoc.py fkdv --seed 127 --sym-runs d89_sym --out d89_posthoc/fkdv_s127.json
  python exp89_posthoc.py count --runs d89_runs --seeds 122,123,124,125,126,127,128,129,130,131
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp81_nonlocal_jets as e81                          # noqa: E402
import exp88_noether as e88                                # noqa: E402
import exp89_deep_bo as e89                                # noqa: E402

FLOOR_POST = 1e-13
INV_OK, HELM_OK = 1e-2, 1e-6


def dump(out, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def bo(args):
    e81.FLOOR = FLOOR_POST                     # A81's classify reads the module's floor when called
    setup = e89.SETUP["bo"]
    n = e81.PDES["bo"]["n"]
    m = e89.multipliers("bo", args.seed, setup)
    s = e89.symmetries("bo", args.seed, setup)
    shares, op = e89.pair(m, s["Q"], s["states"], 1.0, n, setup["wsym"])
    out = dict(pde="bo", seed=args.seed, floor=FLOOR_POST, rstar=s["rstar"], classes=s["classes"],
               lam_base=s["lam_base"], lam_fine=s["lam_fine"], multipliers=m["k"],
               weights_read=[float(x) for x in m["weights_read"]], shares=shares, operator=op)
    sh = ", ".join("w%.0f %s" % (x["weight"], "1 - %.1e" % (1 - x["share"]) if x["share"] is not None else x["note"])
                   for x in shares)
    ops = (" ".join("%+.2e" % b for b in op["operator"]) + ", next %.2f" % op["lam"][1]) if op else None
    print(f"bo s{args.seed}, floor {FLOOR_POST:g}: r* {s['rstar']} ({', '.join(s['classes'][:6])}); shares {sh}; "
          f"operator {ops}", flush=True)
    dump(out, args.out)


def fkdv(args):
    setup = e89.SETUP["fkdv"]
    n = e81.PDES["fkdv"]["n"]
    m = e89.multipliers("fkdv", args.seed, setup)
    checks = []
    for j, c in enumerate(m["coefs"]):
        h = e88.helmholtz(c, m["klass"], m["scale"], m["u"].reshape(-1, n)[::7], n, args.seed)
        checks.append(dict(weight=float(m["weights_read"][j]), invariance=float(m["inv"][j]), helmholtz=h,
                           kept=bool(m["inv"][j] < INV_OK and h < HELM_OK)))
    keep = [j for j, c in enumerate(checks) if c["kept"]]
    m2 = dict(m, coefs=[m["coefs"][j] for j in keep], weights_read=[m["weights_read"][j] for j in keep],
              k=len(keep))
    sp_ = e88.sym_span("fkdv", args.seed, args.sym_runs)
    shares, op = e89.pair(m2, sp_["Q"], sp_["states"], 1.5, n, e81.wstar_of("fkdv"))
    out = dict(pde="fkdv", seed=args.seed, own_count=m["k"], checks=checks, count=len(keep), shares=shares,
               operator=op, rstar=sp_["rstar"])
    rej = ", ".join("w%.2f (invariance %.1e, Helmholtz %.1e)" % (c["weight"], c["invariance"], c["helmholtz"])
                    for c in checks if not c["kept"])
    ops = " ".join("%+.2e" % b for b in op["operator"]) if op else None
    print(f"fkdv s{args.seed}: own count {m['k']}, after the checks {len(keep)} at "
          f"{[round(c['weight'], 2) for c in checks if c['kept']]}; rejected: {rej or 'none'}; operator {ops}",
          flush=True)
    dump(out, args.out)


def count(args):
    """The checked count from the registered json (graded weight's invariance and Helmholtz defect per direction)."""
    for pde in ("bo", "bob", "fkdv"):
        res = []
        for s in [int(x) for x in args.seeds.split(",")]:
            d = json.load(open(os.path.join(args.runs, f"{pde}_s{s}.json")))
            g = d["mult"]["graded"]
            kept = [x for x in g if x["invariance"] < INV_OK and x["helmholtz"] < HELM_OK]
            res.append((s, d["mult"]["own_count"], len(kept), [round(x["weight"], 2) for x in kept]))
        print(pde + ": " + "; ".join(f"s{s} own {a} checked {b}" for s, a, b, _ in res), flush=True)
        print("   weights after the checks: " + str(sorted(set(tuple(w) for *_, w in res))), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bo")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fkdv")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sym-runs", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("count")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    {"bo": bo, "fkdv": fkdv, "count": count}[args.cmd](args)


if __name__ == "__main__":
    main()
