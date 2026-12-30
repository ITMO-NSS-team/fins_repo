"""Experiment 78 -- negative control for the latent readout (request 3 of the 12.10 reviews). exp70's model of c alone with
a learned hidden field z (LatentModel), trained on exp69's tracer with the hidden vorticity scaled by a (a = 1: exp69's
and exp70's data; a = 0: no flow, c_t = kappa Lap c, and the heat closure's fourteen fields are exact symmetries of c's
dynamics). FINS through the model on the data arm (c from the data, z from the encoder on each window), three readouts:
  plane -- exp70's published readout: each candidate lifted to z as a point field with its best z d_z weight;
  fixed -- weights only on the rotation, S and c d_c (their plane values); every other field with the scalar lift (z d_z
           weight 0);
  enc   -- the encoder-consistent pencil: the window of c is perturbed by the field's characteristic at its w snapshots,
           z's perturbation is the encoder's tangent along it, and (z, c) is transported by G's tangent; the lift is the
           model's own, not a point field.
Separation: the smallest of the heat closure's seven over the largest of the observed algebra and S.

  python exp78_latent_control.py train --flow 0 --seed 42
  python exp78_latent_control.py fins --flow 0 --seed 42 --save <stem>      (plane and fixed: exp70.fins, arm data)
  python exp78_latent_control.py enc --flow 0 --seed 42 --save <stem>
  python exp78_latent_control.py summary --runs <dir>;  python exp78_latent_control.py verdicts --runs <dir>
Development (seed 7, 64^2): --n 64 --modes 20 --n-traj 512 --steps 3000 --batch 16.
"""

import argparse
import copy
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp45_neural_2d as e45                              # noqa: E402
import exp61_pyqg as e61                                   # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402
import exp70_learned_hidden as e70                         # noqa: E402

RESULTS = e69.RESULTS
NM = e69.NM
AMP = tuple(e69.VORT["amp"])
OBS7 = e69.TRUE6 + ("S",)
WEIGHTED = ("rotation", "S", "c_dc")


def setup(args):
    """The flow's scale a: q0's amplitudes times a; caches and checkpoints of a != 1 apart (a = 1: exp69's and exp70's)."""
    e69.VORT["amp"] = tuple(args.flow * x for x in AMP)
    if args.flow != 1.0:
        args.cache = os.path.join(args.cache, f"flow{args.flow:g}")
        args.tag = f"_a{args.flow:g}" + args.tag
    args.emu, args.arm = "latent", "data"


def enc_terms(model, op, d, r, j0, K):
    """exp69.window_terms through the latent model: the window's perturbation is Q at its w snapshots, z's is the
    encoder's tangent along it, G's tangent transports (z, c); c's part is compared with Q(t0 + k)."""
    sl, dv, w = d.g.sl, d.u.device, model.w
    r, j0 = r.to(dv), j0.to(dv)
    jw = j0[:, None] + torch.arange(1 - w, 1, device=dv)
    rw = r[:, None].expand_as(jw)
    Qw = e45.chars_poly(d, rw, jw, slice(None))                                         # [P, w, m, n, n]
    win = d.u[rw, jw]
    z, dz = model.enc.body_tangent(win, Qw.movedim(1, 2))
    x = torch.stack([z, win[:, -1]], 1)
    dl = op.transport(x, torch.stack([dz, Qw[:, -1]], 2), K)[:, :, :, 1][..., sl, sl]
    jk = j0[:, None] + torch.arange(1, K + 1, device=dv)
    Qk = e45.chars_poly(d, r[:, None].expand_as(jk), jk, sl)
    return e69.sums(dl, Qw[:, -1][..., sl, sl][:, None], Qk, K)


def enc(args):
    """The encoder-consistent pencil on the data arm (exp70.fins's data, pairs and readouts over c's 60 fields)."""
    s = args.seed
    g = e69.grid_of(args)
    t0 = time.time()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if (dev == "cpu" or args.fp64) else torch.float32
    ctr = e69.load(args, args.n_train, 4000 + s, "c", np.float64)
    cev = e69.load(args, args.n_eval, 5000 + s, "c", np.float64)
    m = copy.deepcopy(e70.load_emulator(args)).to(dtype).to(dev)
    out = dict(config=vars(args), dtype=str(dtype))
    e1, eK = e70.latent_errors(m, cev.to(dtype).to(dev), args.K, g.sl)
    out.update(error_one=e1, error_K=eK)
    print(f"[latent model a {args.flow:g} s{s}] held-out error of c relative to the increment: one step {e1:.4f}, "
          f"{args.K} steps {eK:.4f}", flush=True)
    dtr = e45.Data(g, ctr, args.dt)
    dev_d = e45.Data(g, cev, args.dt, dtr.s)
    d_ev = dtr if (dev == "cpu" and dtype == torch.float64) else dtr.cast(dtype, dev)
    op = e70.StateOp(m.G)
    pairs = e45.pairs_of(args.n_train, args.nt, args.K, args.every, first=args.w + 1)
    print(f"  data {time.time() - t0:.0f} s; {len(pairs)} pairs", flush=True)
    t0 = time.time()
    N, DA, G0, trBB = e69.accumulate(lambda r, j: enc_terms(m, op, d_ev, r, j, args.K), pairs, args.chunk)
    cmu = trBB / np.trace(G0)
    D = DA + args.mu * cmu * G0
    r, C = e69.readouts(N, D, dtr.s, args.kappa, e45.Probe(dev_d), False)
    out.update(r, cmu=cmu, scale=dtr.s, pencil_time=time.time() - t0)
    print(f"  pencil {time.time() - t0:.0f} s; relative change over K {np.sqrt(cmu):.2e}", flush=True)
    e69.show(r, f"enc a {args.flow:g}")
    e70.save(args, out, dict(C=C[:, :24], N=N, D=D))


def readouts(runs, a, s, kappa):
    """{readout: {candidate: quotient}} and the one-step error from exp78's plane and enc runs of (a, s), or None."""
    pj, pn, ej = (os.path.join(runs, f"ex78_{k}_a{a:g}_s{s}.{x}") for k, x in (("plane", "json"), ("plane", "npz"),
                                                                              ("enc", "json")))
    out = {}
    if os.path.exists(pj) and os.path.exists(pn):
        with open(pj) as f:
            r = json.load(f)
        z = np.load(pn)
        N, D = z["N"], z["D"]
        cand = e69.candidates(r["scale"], kappa)
        out["plane"] = {k: v["lam"] for k, v in r["plane"].items()}
        out["fixed"] = {k: (out["plane"][k] if k in WEIGHTED else e61.quotient(N, D, e69.vecs([cand[k]], [0.0])[:, 0]))
                        for k in cand}
        out["error_one"] = r["error_one"]
    if os.path.exists(ej):
        with open(ej) as f:
            r = json.load(f)
        out["enc"] = r["quotients"]
        out.setdefault("error_one", r["error_one"])
    return out or None


def separation(q):
    obs = max(q[k] for k in OBS7)
    return dict(largest_obs=obs, largest_obs_at=max(OBS7, key=lambda k: q[k]), boosts=[q["boost_x"] / obs, q["boost_y"] / obs],
                sups=[q[k] / obs for k in e69.HEAT_FALSE[2:]], sep=min(q[k] for k in e69.HEAT_FALSE) / obs)


def summary(args):
    """Per (a, seed) and readout: the largest of the observed algebra and S, the boosts and superpositions over it, and the
    separation."""
    flows = [float(x) for x in args.flows.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    res, rows = {}, []
    for a in flows:
        for s in seeds:
            q = readouts(args.runs, a, s, args.kappa)
            if q is None:
                continue
            o = dict(error_one=q["error_one"])
            for rd in ("plane", "fixed", "enc"):
                if rd in q:
                    o[rd] = dict(separation(q[rd]), quotients=q[rd])
                    x = o[rd]
                    rows.append(f"| {a:g} | {s} | {rd} | {q['error_one']:.4f} | {x['largest_obs']:.1e} ({x['largest_obs_at']}) | "
                                + ", ".join(f"{v:.2f}" for v in x["boosts"]) + " | "
                                + ", ".join(f"{v:.2f}" for v in x["sups"]) + f" | {x['sep']:.2f} |")
            res[f"{a:g}_{s}"] = o
    md = ("| a | seed | readout | one-step error | observed algebra and S, largest | boosts / largest | superpositions x, y, "
          "xy, x^2 - y^2, r^2 / largest | separation |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    print(md)
    if args.save:
        with open(args.save + ".json", "w") as f:
            json.dump(res, f, indent=1)
        with open(args.save + ".md", "w") as f:
            f.write(md + "\n")
        print(f"saved {args.save}.json and .md")
    return res


def tally(name, vals, rule, need):
    """MET when at least need of vals hold, NOT MET when that can no longer happen, PENDING otherwise (None = missing)."""
    have = [v for v in vals if v is not None]
    ok = sum(bool(v) for v in have)
    st = "MET" if ok >= need else ("NOT MET" if ok + len(vals) - len(have) < need else "PENDING")
    print(f"- {name} {st} ({ok}/{len(vals)}, {len(vals) - len(have)} missing): {rule}")
    return st


def verdicts(args):
    """The registered predictions NC0-NC6 (README_EXPERIMENTS.md, exp78's pre-registration) from summary's numbers."""
    res = summary(args)
    seeds = [int(x) for x in args.seeds.split(",")]
    two3 = -(-2 * len(seeds) // 3)

    def rd(a, s, r):
        return res.get(f"{a:g}_{s}", {}).get(r)

    def per_seed(f, *keys):
        return [None if any(rd(a, s, r) is None for a, r in keys) else f(s) for s in seeds]

    v = {}
    v["NC0"] = tally("NC0", [None if f"0_{s}" not in res else res[f"0_{s}"]["error_one"] <= 0.02 for s in seeds],
                     "a = 0: held-out one-step error of c at most 0.02, on every seed", len(seeds))
    v["NC1"] = tally("NC1", per_seed(lambda s: max(rd(0, s, "plane")["boosts"]) <= 2.0, (0, "plane")),
                     "a = 0, plane: both boosts at most 2 times the largest of the observed algebra and S", two3)
    v["NC2"] = tally("NC2", per_seed(lambda s: all(x1 >= 5.0 * x0 for x0, x1 in zip(rd(0, s, "plane")["boosts"],
                                                                                   rd(1, s, "plane")["boosts"])),
                                     (0, "plane"), (1, "plane")),
                     "plane: both boosts over the largest at a = 1 at least 5 times the same at a = 0", two3)
    v["NC3"] = tally("NC3", per_seed(lambda s: max(rd(0, s, "enc")["boosts"]) <= 0.1, (0, "enc")),
                     "a = 0, enc: both boosts at most 0.1 of the largest", two3)
    v["NC4"] = tally("NC4", per_seed(lambda s: max(rd(1, s, "enc")["boosts"]) <= 0.3, (1, "enc")),
                     "a = 1, enc: both boosts at most 0.3 of the largest", two3)
    if 42 in seeds:
        qs = [rd(a, 42, "plane") for a in (0.0, 0.5, 1.0, 2.0)]
        mono = None if any(q is None for q in qs) else all(
            qs[i]["quotients"][b] < qs[i + 1]["quotients"][b] for i in range(3) for b in ("boost_x", "boost_y"))
        v["NC5"] = tally("NC5", [mono], "seed 42, plane: both boosts' quotients increase with a over 0, 0.5, 1, 2", 1)
    runs = [(a, s) for a in (0.0, 1.0) for s in seeds] + ([(0.5, 42), (2.0, 42)] if 42 in seeds else [])
    v["NC6"] = tally("NC6", [None if rd(a, s, "fixed") is None else all(
        1 / 1.5 <= f / p <= 1.5 for f, p in zip(rd(a, s, "fixed")["boosts"], rd(a, s, "plane")["boosts"]))
        for a, s in runs], "fixed: both boosts within a factor 1.5 of plane's, on every run", len(runs))
    if args.save:
        with open(args.save + "_verdicts.json", "w") as f:
            json.dump(v, f, indent=1)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "train", "fins", "enc", "summary", "verdicts"])
    ap.add_argument("--flow", type=float, default=0.0, help="the hidden vorticity's scale a")
    ap.add_argument("--flows", default="0,0.5,1,2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--runs", default=os.path.join(RESULTS, "tracer78_runs"))
    ap.add_argument("--cache", default=os.path.join(RESULTS, "tracer_cache"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--roll", type=int, default=4)
    ap.add_argument("--z-inc", type=float, default=0.01)
    ap.add_argument("--n-traj", type=int, default=1024)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=40)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--score", type=float, default=4.5)
    ap.add_argument("--nt", type=int, default=51)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--fp64", action="store_true", help="arms in float64 on the GPU (always on the CPU)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.what in ("summary", "verdicts"):
        (summary if args.what == "summary" else verdicts)(args)
        return
    setup(args)
    if args.what == "data":
        e69.load(args, args.n_traj, 6000 + args.seed)
        for sd, nn_ in ((4000, args.n_train), (5000, args.n_eval)):
            e69.load(args, nn_, sd + args.seed, "c", np.float64)
    elif args.what == "train":
        e70.train(args)
    elif args.what == "fins":
        e70.fins(args)
    else:
        enc(args)


if __name__ == "__main__":
    main()
