"""A102 -- robustness of A101's tracer conservation/balance pencils to noise and temporal thinning.

One simulation per (flow, seed) produces all five acquisition conditions: clean, noise 1e-3, noise 1e-2,
thin 2 and thin 4. Gaussian noise is i.i.d. in space and time, scaled by each clean trajectory's standard deviation;
the same standardised draw is used at both noise levels and at every flow for that seed. No filtering or noise
correction is applied: this is a robustness test of A101's raw pencil, not another noise-reduction method.

Thinning preserves the physical window and start spacing: K and every are divided by the thinning factor while dt is
multiplied by it. Scores include the usual own count and both the condition's own D metric and the clean D metric;
the latter prevents acquisition noise from hiding a contaminated span by changing the scoring metric.

Run: python exp102_balance_robust.py run --flow 1 --seed 47 --save balance102/reg/a1_s47
     python exp102_balance_robust.py summary --runs balance102/reg --seeds 47,48,49,50,51 --save balance102/summary102
Development: use seeds 1003-1004 and optionally --n 64 --n-traj 16 --nt 65 --K 16 --every 8.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import exp101_tracer_balance as E

CONDITIONS = ("clean", "noise1e-3", "noise1e-2", "thin2", "thin4")
NOISES = (("noise1e-3", 1e-3), ("noise1e-2", 1e-2))
FLOWS = E.FLOWS
MISS_OK, GAP_OK, DOSE_OK = E.MISS_OK, E.GAP_OK, E.DOSE_OK
NOISE_ORDER_OK = 10.0


def condition_series(I, S, dt, name):
    """Return functional series, effective dt, K and every in A101's physical units."""
    if name.startswith("noise") or name == "clean":
        thin = 1
    else:
        thin = int(name[4:])
    return I[:, :, ::thin].copy(), S[:, :, ::thin].copy(), dt * thin, thin


def score_series(I, S, dt, thin, cls, args, flow):
    """Compute the raw A101 pencils and scores for one acquisition condition."""
    K, every = args.K // thin, args.every // thin
    P = E.pencils(I, S, cls, dt, K, every)
    lc, Vc = E.solve(P["Nc"], P["Dc"])
    lb, Vb = E.solve(P["Nb"], P["Db"])
    T = E.truth(cls, args.kappa, flow)
    k = T.shape[1]
    own_b, gap_b = E.own_count(lb)
    own_c, gap_c = E.own_count(lc)
    Tdp = np.linalg.pinv(cls["Td"])
    mass = Tdp[:, [E.DENS.index((0,))]]
    out = dict(own_cons=own_c, gap_cons=gap_c, own_bal=own_b, gap_bal=gap_b, truth_rank=k,
               missing=E.missing(Vb[:, :k], T, P["Db"]),
               missing_cons=E.missing(Vc[:, :1], mass, P["Dc"]),
               lam_cons=lc.tolist(), lam_bal=lb[:24].tolist(), K=K, every=every, dt=dt, thin=thin,
               n_windows=I.shape[1] * len(range(0, I.shape[2] - K, every)))
    return out, P, Vb, Vc, T, mass


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    g = E.e69.Grid(args.n, args.L, args.score, torch.float64, "cpu", args.kappa)
    cls = E.classes(g, args.kappa)
    print(f"[a {args.flow:g} s{args.seed}] classes {cls['rd']} densities, {cls['rp']} productions; "
          f"simulating {args.n_traj} trajectories once for all {len(CONDITIONS)} conditions", flush=True)

    # The arrays hold clean and two noisy versions of the functional series. Fields are processed batch by batch.
    series = {name: (np.zeros((len(E.DENS), args.n_traj, args.nt)),
                     np.zeros((len(E.PROD), args.n_traj, args.nt))) for name in ("clean", "noise1e-3", "noise1e-2")}
    E.e69.VORT["amp"] = tuple(args.flow * x for x in E.AMP)
    q0, c0 = E.e69.initial(g, args.n_traj, np.random.default_rng(6100 + args.seed))
    if args.filter == "none":
        g.filtr = torch.ones_like(g.filtr)
    elif args.filter == "dealias":
        g.filtr = g.mask.clone()
        c0 = torch.fft.irfft2(g.mask * torch.fft.rfft2(c0), s=(g.n, g.n))

    with torch.no_grad():
        for i in range(0, args.n_traj, args.batch):
            q, c = q0[i:i + args.batch], c0[i:i + args.batch]
            b = slice(i, i + len(c))
            cb = torch.empty((len(c), args.nt, g.n, g.n), dtype=torch.float64)
            for j in range(args.nt):
                if j:
                    for _ in range(args.nsub):
                        q, c = E.e69.step(g, q, c, args.dt / args.nsub)
                cb[:, j] = c
            # A trajectory's clean scale is shared by both noise levels and by all flows for the same seed.
            scale = cb.std(dim=(1, 2, 3))
            rng = np.random.default_rng(910000 + args.seed + i)
            Z = torch.tensor(rng.standard_normal(cb.shape), dtype=cb.dtype)
            for j in range(args.nt):
                cj = cb[:, j]
                F = E.factor_fields(g, cj)
                series["clean"][0][:, b, j] = E.values(F, E.DENS)
                series["clean"][1][:, b, j] = E.values(F, E.PROD)
                for name, sigma in NOISES:
                    cn = cj + sigma * scale[:, None, None] * Z[:, j]
                    Fn = E.factor_fields(g, cn)
                    series[name][0][:, b, j] = E.values(Fn, E.DENS)
                    series[name][1][:, b, j] = E.values(Fn, E.PROD)
            print(f"  batch {i // args.batch + 1}/{int(np.ceil(args.n_traj / args.batch))}: "
                  f"{time.time() - t0:.0f} s", flush=True)

    clean_scores, clean_P = {}, None
    for name in CONDITIONS:
        Iall, Sall = series["clean" if name.startswith("thin") else name]
        I, S, dt, thin = condition_series(Iall, Sall, args.dt, name)
        out, P, Vb, Vc, T, mass = score_series(I, S, dt, thin, cls, args, args.flow)
        if name == "clean":
            clean_P = P
        out["missing_clean"] = E.missing(Vb[:, :T.shape[1]], T, clean_P["Db"])
        out["missing_cons_clean"] = E.missing(Vc[:, :1], mass, clean_P["Dc"])
        out.update(flow=args.flow, seed=args.seed, condition=name, rd=cls["rd"], rp=cls["rp"],
                   heat_resid=cls["heat_resid"].tolist(), n=args.n, ntraj=args.n_traj,
                   seconds=time.time() - t0)
        clean_scores[name] = out
        stem = args.save if os.path.isabs(args.save) else os.path.join(E.RESULTS, args.save)
        os.makedirs(stem, exist_ok=True)
        with open(os.path.join(stem, name + ".json"), "w") as f:
            json.dump(out, f, indent=1)
        if args.save_series:
            np.savez_compressed(os.path.join(stem, name + ".npz"), I=I, S=S)
        print(f"  {name:9s}: cons {out['own_cons']}, balance {out['own_bal']}/{out['truth_rank']}; "
              f"missing clean {out['missing_clean']:.3e}; lam4/lam3 "
              f"{out['lam_bal'][3] / max(out['lam_bal'][2], E.OWN_FLOOR):.3e}", flush=True)
    with open(os.path.join(stem, "complete.json"), "w") as f:
        json.dump(dict(flow=args.flow, seed=args.seed, conditions=CONDITIONS, seconds=time.time() - t0), f, indent=1)
    print(f"saved {stem}; total {time.time() - t0:.0f} s", flush=True)


def load_rows(runs, seeds):
    rows = {}
    for s in seeds:
        for a in FLOWS:
            for cond in CONDITIONS:
                f = os.path.join(runs, f"a{a:g}_s{s}", cond + ".json")
                if os.path.exists(f):
                    rows[a, s, cond] = json.load(open(f))
    return rows


def base_checks(d):
    """A101's clean registered checks, expressed for one row."""
    k = d["truth_rank"]
    gap = True if d["flow"] == 0 else d["lam_bal"][3] / max(d["lam_bal"][2], E.OWN_FLOOR) >= GAP_OK
    return dict(cons=d["own_cons"] == 1 and d["missing_cons_clean"] < MISS_OK,
                bal=d["own_bal"] == k and d["missing_clean"] < MISS_OK, gap=gap)


def summary(args):
    runs = args.runs if os.path.isabs(args.runs) else os.path.join(E.RESULTS, args.runs)
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = load_rows(runs, seeds)
    ver = {}
    def have(test, cond, flows=FLOWS):
        return sum(bool(test(rows[a, s, cond])) for a in flows for s in seeds if (a, s, cond) in rows)
    def detail(test, cond, flows=FLOWS):
        return sum(bool(test(rows[a, s, cond])) for a in flows for s in seeds if (a, s, cond) in rows)
    ver["R0"] = dict(text="fresh clean data reproduce A101: mass at every a; 13 balances at a=0; 3 at a>0; "
                          "missing in the clean metric < 1e-3; lam4/lam3 >= 1e4",
                     met=have(lambda d: all(base_checks(d).values()), "clean") == 4 * len(seeds),
                     detail=have(lambda d: all(base_checks(d).values()), "clean"))
    dose = {}
    for cond in CONDITIONS:
        for s in seeds:
            if all((a, s, cond) in rows for a in FLOWS[1:]):
                l4 = [rows[a, s, cond]["lam_bal"][3] for a in FLOWS[1:]]
                dose[cond, s] = dict(lam4=l4, ok=bool(l4[0] < l4[1] < l4[2]))
    dose_ok = lambda cond: sum(v["ok"] for k, v in dose.items() if k[0] == cond) >= int(np.ceil(.8 * len(seeds)))
    # Thinning tests physical content, not the fragile clean gap count. Development showed that the count can fail
    # while the span and amplitude response survive; the registered span tolerance is 0.05 and the separation is >10.
    thin = lambda d: d["missing_clean"] < .05 and d["missing_cons_clean"] < .05 and \
                     (d["flow"] == 0 or d["lam_bal"][3] / max(d["lam_bal"][2], 1e-300) > 10)
    for cond in ("thin2", "thin4"):
        ok = have(thin, cond) == 4 * len(seeds) and dose_ok(cond)
        ver["T" + cond[-1]] = dict(text=f"{cond}: clean-metric spans < 0.05, lam4/lam3 > 10 at a>0, and "
                                        f"lam4 strictly increases with a on >=4/5 seeds; no count requirement",
                                   met=ok, detail={"rows": have(thin, cond), "dose": dose_ok(cond)})
    # Noise tests separate the amplitude signal from recovery of the actual balance laws. The 1% span/count is
    # descriptive; there is no claim that the raw pencil is noise-robust.
    ver["N1"] = dict(text="at both noise levels lam4 strictly increases with a on >=4/5 seeds",
                     met=all(dose_ok(c) for c in ("noise1e-3", "noise1e-2")),
                     detail={c: dose_ok(c) for c in ("noise1e-3", "noise1e-2")})
    noflow = [rows[0, s, "noise1e-3"]["missing_clean"] < .05 for s in seeds if (0, s, "noise1e-3") in rows]
    mass = [rows[a, s, c]["missing_cons_clean"] < .05 for a in FLOWS for s in seeds for c in ("noise1e-3", "noise1e-2")
            if (a, s, c) in rows]
    ver["N2"] = dict(text="0.1% noise: no-flow balance span missing < 0.05 on >=4/5; mass span < 0.05 at every a "
                          "and both noise levels",
                     met=len(noflow) == len(seeds) and sum(noflow) >= int(np.ceil(.8 * len(seeds))) and
                         len(mass) == 8 * len(seeds) and all(mass),
                     detail={"noflow": sum(noflow), "mass": sum(mass), "mass_total": len(mass)})
    flowspan = [rows[a, s, "noise1e-3"]["missing_clean"] < .2 for a in FLOWS[1:] for s in seeds
                if (a, s, "noise1e-3") in rows]
    ver["N3"] = dict(text="span test at 0.1% noise: the three with-flow balances have clean-metric missing < 0.2 "
                          "on every a>0 and seed (development predicts this may fail)",
                     met=len(flowspan) == 3 * len(seeds) and all(flowspan),
                     detail={"passed": sum(flowspan), "total": len(flowspan)})
    print("D92-independent A102 robustness summary; noise counts and spans at 1% are reported descriptively.")
    for cond in CONDITIONS:
        print("\n", cond)
        for a in FLOWS:
            rr = [rows[a, s, cond] for s in seeds if (a, s, cond) in rows]
            if not rr:
                continue
            print(f" a={a:g}: n={len(rr)}; cons counts {[r['own_cons'] for r in rr]}; "
                  f"balance counts {[r['own_bal'] for r in rr]}; median missing clean "
                  f"{np.median([r['missing_clean'] for r in rr]):.3e}; lam4/lam3 "
                  f"{[round(r['lam_bal'][3] / max(r['lam_bal'][2], 1e-300), 3) for r in rr]}")
    for k, v in ver.items():
        print(f"{k}: {'MET' if v['met'] else 'NOT MET'} ({v.get('detail', '')}) -- {v['text']}", flush=True)
    if args.save:
        stem = args.save if os.path.isabs(args.save) else os.path.join(E.RESULTS, args.save)
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        slim = {f"a{a:g}_s{s}_{c}": {k: d[k] for k in ("own_cons", "own_bal", "truth_rank", "missing",
                        "missing_clean", "missing_cons_clean", "lam_cons", "lam_bal", "K", "dt")}
                for (a, s, c), d in rows.items()}
        with open(stem + ".json", "w") as f:
            json.dump(dict(rows=slim, verdicts=ver, dose={f"{c}_s{s}": v for (c, s), v in dose.items()}), f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--flow", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--score", type=float, default=4.5)
    p.add_argument("--kappa", type=float, default=0.05)
    p.add_argument("--nt", type=int, default=129)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--nsub", type=int, default=2)
    p.add_argument("--n-traj", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--K", type=int, default=32)
    p.add_argument("--every", type=int, default=16)
    p.add_argument("--filter", default="dealias", choices=["pyqg", "dealias", "none"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--save", required=True)
    p.add_argument("--save-series", action="store_true")
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", default="47,48,49,50,51")
    p.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.cmd == "run" and min(args.K // 4, args.every // 4) < 1:
        raise ValueError("K and every must be divisible by four for the thinning design")
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
