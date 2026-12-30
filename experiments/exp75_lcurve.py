"""Experiment 75 -- the L-curve of the best hidden lift for the tracer in a hidden flow (README_EXPERIMENTS.md, entries of
05.11.2026; request 4 of the 12.10 mock reviews).

exp69's best hidden lift (exp69.observability): for each candidate field and pair (trajectory r, start j), the minimum
over a perturbation dq0 of the hidden vorticity at the start of the mismatch of c over K snapshots, by CGLS on the full
system's tangent from the scalar lift Qq0. Here the CGLS path is followed for --cg-iters iterations and recorded at
log-spaced iterations: the leftover (summed over pairs, over the scalar lift's pencil denominator: exp69's quotient)
against the size of the hidden adjustment, ||dq0 - Qq0|| over ||q0|| and the stream function's ||Lap^-1 (dq0 - Qq0)||
over ||psi0|| (whole box; root of the sums over pairs). CGLS iterates are an iterative regularisation, so the leftover
against the adjustment's size is an L-curve; budget(b) is the lowest leftover recorded with the psi adjustment at most b
times psi0. One job per (seed, pair), so that a run can resume; summary combines the pairs of a seed.

Run:  python exp75_lcurve.py pair --seed 42 --pair 0 --save <stem>
      python exp75_lcurve.py run --runs <dir> --seeds 42,43,44 --threads 2;  python exp75_lcurve.py summary --runs <dir>
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp45_neural_2d as e45                               # noqa: E402
import exp51_noise_weak as e51                             # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402
import qg2d                                                # noqa: E402

BUDGETS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
CANDS = "d_x,rotation,S,boost_x,boost_y,sup_x,sup_y,sup_xy,sup_x2-y2,sup_r2"


def record_points(n):
    pts = {0, 1, 2, 5}
    k = 10
    while k <= n:
        pts.update({k, 2 * k, 5 * k})
        k *= 10
    pts.add(n)
    return sorted(p for p in pts if p <= n)


def psi_of(g, q):
    return qg2d.irfft(g, g.a * torch.fft.rfft2(q))


def pair(args):
    """One pair (trajectory r = --pair, start 10 or 26 as exp69's TR8 pairs): raw sums along the CGLS path."""
    s, r = args.seed, args.pair
    j = 10 + 16 * (r % 2)
    g = e69.grid_of(args)
    c = e69.load(args, args.n_train, 4000 + s, "c", np.float64)
    q = e69.load(args, args.n_train, 4000 + s, "q", np.float64)
    dc, dq = e45.Data(g, c, args.dt), e45.Data(g, q, args.dt)
    cand = e69.candidates(dc.s, args.kappa)
    names = args.cands.split(",")
    V = torch.tensor(e69.vecs([cand[k] for k in names], [(-2.0 if k == "S" else 0.0) for k in names]))
    sl, K = g.sl, args.K
    pts = record_points(args.cg_iters)
    m = len(names)
    R, Aq, Ap = (np.zeros((len(pts), m)) for _ in range(3))
    t0 = time.time()
    rr, jj = torch.tensor([r]), torch.tensor([j])
    Qc0 = torch.einsum("fm,fhw->mhw", V, e69.chars_obs(dc, rr, jj, slice(None))[0])
    Qq0 = torch.einsum("fm,fhw->mhw", V, e69.chars_lift(dc, dq, rr, jj, slice(None))[0])
    jk = j + torch.arange(1, K + 1)
    Qk = torch.einsum("fm,kfhw->mkhw", V, e69.chars_obs(dc, torch.full((K,), r), jk, sl))
    base = e69.chars_obs(dc, rr, jj, sl)[0, :4 * e69.NM]
    trBB = float(((e69.chars_obs(dc, torch.full((K,), r), jk, sl)[:, :4 * e69.NM] - base) ** 2).sum())
    trG0 = K * float((base ** 2).sum())
    q0, c0 = dq.u[r, j][None], dc.u[r, j][None]
    q0n, p0n = float((q0 ** 2).sum()), float((psi_of(g, q0) ** 2).sum())
    zero = torch.zeros_like(Qc0)
    Op = (lambda x: e69.c_response(g, q0, c0, x, zero, K, args.dt, args.nsub, sl))

    def OpT(y):
        x = torch.zeros_like(Qq0, requires_grad=True)
        return torch.autograd.grad((Op(x) * y).sum(), x)[0]

    with torch.no_grad():
        b = e69.c_response(g, q0, c0, zero, Qc0, K, args.dt, args.nsub, sl) - Qk
    x = Qq0.clone()
    with torch.no_grad():
        res = -(b + Op(x))

    def rec(i):
        d = x - Qq0
        R[i] = (res ** 2).sum((1, 2, 3)).numpy()
        Aq[i] = (d ** 2).sum((1, 2)).numpy()
        Ap[i] = (psi_of(g, d) ** 2).sum((1, 2)).numpy()

    rec(0)
    sv = OpT(res)
    p_, gam = sv.clone(), (sv ** 2).sum((1, 2))
    for it in range(1, args.cg_iters + 1):
        with torch.no_grad():
            qv = Op(p_)
            al = gam / (qv ** 2).sum((1, 2, 3)).clamp_min(1e-300)
            x = x + al[:, None, None] * p_
            res = res - al[:, None, None, None] * qv
        sv = OpT(res)
        gn = (sv ** 2).sum((1, 2))
        p_ = sv + (gn / gam.clamp_min(1e-300))[:, None, None] * p_
        gam = gn
        if it in pts:
            rec(pts.index(it))
        if args.log_every and it % args.log_every == 0:
            print(f"  pair ({r}, {j}) iteration {it} ({time.time() - t0:.0f} s)", flush=True)
    with torch.no_grad():
        A = e69.c_response(g, q0, c0, Qq0, Qc0, K, args.dt, args.nsub, sl) - Qc0[:, None][..., sl, sl]
        B = Qk - Qc0[:, None][..., sl, sl]
    den = ((A ** 2).sum((1, 2, 3)) + (B ** 2).sum((1, 2, 3))).numpy()
    Qn = (K * (Qc0[..., sl, sl] ** 2).sum((1, 2))).numpy()
    out = dict(config=vars(args), seed=s, pair=[r, j], names=names, iterations=pts, R=R.tolist(), Aq=Aq.tolist(),
               Ap=Ap.tolist(), den=den.tolist(), Qn=Qn.tolist(), trBB=trBB, trG0=trG0, q0n=q0n, p0n=p0n,
               seconds=time.time() - t0)
    print(f"[lcurve s{s} pair ({r}, {j})] {args.cg_iters} iterations ({time.time() - t0:.0f} s); leftover over the "
          f"scalar lift's at the end: " + ", ".join(f"{k} {R[-1, i] / R[0, i]:.2g}" for i, k in enumerate(names)),
          flush=True)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save + ".json", "w") as f:
            json.dump(out, f)
        print(f"  saved {args.save}.json")


def combine(parts, mu=1.0):
    """Leftover and adjustment sizes of one seed from its pairs (exp69's quotient: sums over pairs)."""
    names, pts = parts[0]["names"], parts[0]["iterations"]
    R, Aq, Ap = (sum(np.array(p[k]) for p in parts) for k in ("R", "Aq", "Ap"))
    den, Qn = sum(np.array(p["den"]) for p in parts), sum(np.array(p["Qn"]) for p in parts)
    cmu = sum(p["trBB"] for p in parts) / sum(p["trG0"] for p in parts)
    D = den + mu * cmu * Qn
    q0n, p0n = sum(p["q0n"] for p in parts), sum(p["p0n"] for p in parts)
    out = {}
    for i, k in enumerate(names):
        left = R[:, i] / D[i]
        lq, lp = np.sqrt(Aq[:, i] / q0n), np.sqrt(Ap[:, i] / p0n)
        bud = {str(bv): float(left[lp <= bv].min()) if np.any(lp <= bv) else None for bv in BUDGETS}
        out[k] = dict(leftover=left.tolist(), dq_rel=lq.tolist(), dpsi_rel=lp.tolist(), budget=bud,
                      scalar=float(left[0]), final=float(left[-1]))
    return dict(iterations=pts, curves=out, pairs=[p["pair"] for p in parts])


def jobs(args):
    out = []
    for s in args.seeds.split(","):
        for r in range(args.obs_pairs):
            stem = os.path.join(args.runs, f"lc_s{s}_p{r}")
            out.append((stem + ".json", ["exp75_lcurve.py", "pair", "--seed", s, "--pair", str(r), "--cache",
                                         args.cache, "--cg-iters", str(args.cg_iters), "--cands", args.cands,
                                         "--save", stem, "--threads", str(max(args.threads, 1))]))
    return out


def summary(args):
    res = {}
    for s in args.seeds.split(","):
        parts = []
        for r in range(args.obs_pairs):
            p = os.path.join(args.runs, f"lc_s{s}_p{r}.json")
            if os.path.exists(p):
                with open(p) as f:
                    parts.append(json.load(f))
        if len(parts) < args.obs_pairs:
            print(f"  seed {s}: {len(parts)} of {args.obs_pairs} pairs")
            continue
        res[s] = combine(parts, args.mu)
    with open(os.path.join(args.runs, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = ["| seed | field | scalar lift | final | final dpsi / psi0 | budget " + " | ".join(f"{b:g}" for b in BUDGETS)
             + " |", "|" + "---|" * (5 + len(BUDGETS))]
    for s, r in res.items():
        for k, o in r["curves"].items():
            lines.append(f"| {s} | {k} | {o['scalar']:.2e} | {o['final']:.2e} | {o['dpsi_rel'][-1]:.2g} | "
                         + " | ".join("-" if v is None else f"{v:.1e}" for v in o["budget"].values()) + " |")
    if res:
        lines += ["", "Verdicts (registered 05.11.2026): " + "; ".join(
            f"{k} {'MET' if v == len(res) == 3 else 'NOT MET'} ({v}/{len(res)})" for k, v in verdicts(res).items())]
    text = "\n".join(lines)
    with open(os.path.join(args.runs, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


HEAT = ("boost_x", "boost_y", "sup_x", "sup_y", "sup_xy", "sup_x2-y2", "sup_r2")


def verdicts(res):
    """LC1-LC3 (README_EXPERIMENTS.md, 05.11.2026): seeds meeting each."""
    out = {"LC1": 0, "LC2a": 0, "LC2b": 0, "LC3": 0}
    for r in res.values():
        c, its = r["curves"], r["iterations"]
        b = {k: c[k]["budget"]["0.3"] for k in c}
        obs = max(b["rotation"], b["S"])
        out["LC1"] += bool(obs <= 1e-11)
        out["LC2a"] += bool(all(b[k] >= 0.3 * c[k]["scalar"] for k in HEAT))
        out["LC2b"] += bool(min(b[k] for k in HEAT) >= 1e4 * obs)
        i200 = its.index(200)
        out["LC3"] += bool(all(c[k]["final"] >= 0.7 * c[k]["leftover"][i200] for k in ("boost_x", "boost_y")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pair", "run", "summary"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pair", type=int, default=0)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--runs", default=os.path.join(e69.RESULTS, "tracer_lcurve_runs"))
    ap.add_argument("--cache", default=os.path.join(e69.RESULTS, "tracer_cache"))
    ap.add_argument("--cands", default=CANDS)
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--score", type=float, default=4.5)
    ap.add_argument("--nt", type=int, default=51)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--obs-pairs", type=int, default=4)
    ap.add_argument("--cg-iters", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.what == "run":
        e51.run(args, jobs(args))
    else:
        {"pair": pair, "summary": summary}[args.what](args)


if __name__ == "__main__":
    main()
