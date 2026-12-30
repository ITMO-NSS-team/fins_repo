"""Experiment 80 -- a passive latent model with a parsimonious hidden field (equation-free). exp70's model of c alone
with a learned hidden field z, changed by two structural priors and no equation:
  passive      -- z evolves on its own, z_{k+1} = Gz(z_k); c_{k+1} = Gc(z_k, c_k) (c does not act on z);
  parsimonious -- an information bottleneck on z: during training z = mu + sigma * eps with a fixed sigma and the penalty
                  lambda * mean(mu^2) / 2 (a Gaussian prior's KL up to constants); the readouts use mu.
With no flow c's dynamics is closed and the bottleneck should leave z empty, so that a point lift on z cannot invent a
breaking (exp78: the plane readout breaks the no-flow model's exact boosts 6-8 times). FINS through the model on the
data arm with exp70's plane readout and exp78's encoder-consistent readout; zdiag: z's size and how much of it a linear
map of the true hidden fields explains (the truth is used for diagnosis only).

  python exp80_passive_latent.py train --flow 0 --seed 7 <dev settings>
  python exp80_passive_latent.py zdiag --flow 0 --seed 7 <dev settings>
  python exp80_passive_latent.py fins --flow 0 --seed 7 <dev settings> --save <stem>
  python exp80_passive_latent.py enc --flow 0 --seed 7 <dev settings> --save <stem>
  python exp80_passive_latent.py summary --runs <dir> --seeds 7
Development (seed 7, 64^2): --n 64 --modes 20 --n-traj 512 --steps 3000 --batch 16.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as tcp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp68_emulator_pairs as e68                         # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402
import exp70_learned_hidden as e70                         # noqa: E402
import exp78_latent_control as e78                         # noqa: E402

RESULTS = e69.RESULTS
ORACLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tracer", "summary.json")


class PassiveG(nn.Module):
    """(z, c) -> (Gz(z), Gc(z, c)): two exp70 StateFNO2d bodies, Gz on z alone, Gc on (z, c) keeping its c output."""

    def __init__(self, width=32, modes=20, layers=4):
        super().__init__()
        self.Gz = e70.StateFNO2d(1, width, modes, layers)
        self.Gc = e70.StateFNO2d(2, width, modes, layers)

    def forward(self, x):
        return torch.cat([self.Gz(x[:, :1]), self.Gc(x)[:, 1:]], 1)

    def tangent(self, x, d):
        """As StateFNO2d.tangent: x [P, 2, n, n], d [P, m, 2, n, n]."""
        oz, dz = self.Gz.tangent(x[:, :1], d[:, :, :1])
        oc, dc = self.Gc.tangent(x, d)
        return torch.cat([oz, oc[:, 1:]], 1), torch.cat([dz, dc[:, :, 1:]], 2)


class PassiveLatent(nn.Module):
    """exp70's LatentModel interface (w, enc, G, start) with the passive G; z = enc.body(window) is the bottleneck's mean."""

    def __init__(self, w=4, width=32, modes=20, layers=4):
        super().__init__()
        self.w = w
        self.enc = e69.WindowFNO2d(w, width, modes, layers)
        self.G = PassiveG(width, modes, layers)

    def start(self, win):
        return torch.cat([self.enc.body(win)[:, None], win[:, -1:]], 1)


def setup(args):
    """exp78's flow scaling and caches; the checkpoint name carries the priors."""
    args.tag = f"_pass_ib{args.ib:g}_sg{args.sigma:g}" + ("_rel" if args.loss == "rel" else "") + args.tag
    e78.setup(args)


def ckpt_path(args):
    path = os.path.join(RESULTS, "tracer", f"passive_n{args.n}_k{args.kappa:g}_m{args.modes}_w{args.w}_r{args.roll}_"
                        f"s{args.seed}{args.tag}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def load_model(args):
    ck = torch.load(ckpt_path(args), map_location="cpu", weights_only=False)
    model = PassiveLatent(**ck["cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def train(args):
    """exp70's latent recipe (c alone, z from the first w snapshots of a window, loss on c over roll steps) with the
    passive G and the bottleneck; Adam, cosine; resumable from <checkpoint>.partial. --roll-warmup ramps the rollout
    from 4 steps to --roll; --loss rel divides step k's error by (k inc)^2; --grad-ckpt recomputes each step in the
    backward pass."""
    path = ckpt_path(args)
    if os.path.exists(path):
        print(f"exists: {path}")
        return
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    c = e69.load(args, args.n_traj, 6000 + args.seed)
    mean, std, inc = e69.moments(c, dev)
    X = c.to(dev)
    del c
    model = PassiveLatent(args.w, args.width, args.modes, args.layers)
    model.enc.norm.copy_(torch.tensor([mean, std, inc]))
    for k, v in (("mean", [0.0]), ("std", [1.0]), ("inc", [args.z_inc])):
        getattr(model.G.Gz, k).copy_(torch.tensor(v))
    for k, v in (("mean", [0.0, mean]), ("std", [1.0, std]), ("inc", [args.z_inc, inc])):
        getattr(model.G.Gc, k).copy_(torch.tensor(v))
    model = model.to(dev)
    B, T = X.shape[:2]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen, gnoise = torch.Generator(device=dev), torch.Generator(device=dev)
    gen.manual_seed(1000 + args.seed)
    gnoise.manual_seed(3000 + args.seed)
    start, log = 0, []
    part = path + ".partial"
    ck = e68.read_partial(part, dev)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        gnoise.set_state(ck["gnoise"].cpu())
        start, log = ck["step"], ck["log"]
        print(f"resumed from {part} at step {start}", flush=True)
    print(f"training PassiveLatent (w {args.w}, roll {args.roll} (warm-up {args.roll_warmup}), loss {args.loss}, bottleneck "
          f"lambda {args.ib:g}, sigma {args.sigma:g}, gradient checkpointing {args.grad_ckpt}) on "
          f"{B} trajectories of c, increment {inc:.3e}; width {args.width}, modes {args.modes}, {args.layers} layers, "
          f"{args.steps} steps of {args.batch}, lr {args.lr}, {dev}", flush=True)
    ar = torch.arange(1 - args.w, 1, device=dev)
    t0, tot, cnt, zs = time.time(), 0.0, 0, 0.0
    for st in range(start, args.steps):
        re = args.roll if args.roll_warmup <= 0 else min(args.roll, 4 + (args.roll - 4) * st // args.roll_warmup)
        r = torch.randint(0, B, (args.batch,), device=dev, generator=gen)
        j = torch.randint(args.w - 1, T - re, (args.batch,), device=dev, generator=gen)
        win = X[r[:, None], j[:, None] + ar]
        mu = model.enc.body(win)
        eps = torch.randn(mu.shape, device=dev, dtype=mu.dtype, generator=gnoise)
        x = torch.stack([mu + args.sigma * eps, win[:, -1]], 1)
        fit = 0.0
        for k in range(1, re + 1):
            x = tcp.checkpoint(model.G, x, use_reentrant=False) if args.grad_ckpt else model.G(x)
            fit = fit + ((x[:, 1] - X[r, j + k]) ** 2).mean() / (k ** 2 if args.loss == "rel" else 1)
        fit = fit / (re * inc ** 2)
        pen = 0.5 * (mu ** 2).mean()
        loss = fit + args.ib * pen
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot, cnt, zs = tot + fit.item(), cnt + 1, zs + pen.item()
        if (st + 1) % args.log_every == 0 or st + 1 == args.steps:
            log.append((st + 1, tot / cnt, math.sqrt(2 * zs / cnt)))
            print(f"  step {st + 1}: fit {tot / cnt:.3e}, rms z {math.sqrt(2 * zs / cnt):.3e} ({time.time() - t0:.0f} s)",
                  flush=True)
            tot, cnt, zs = 0.0, 0, 0.0
        pause = args.stop_at and st + 1 == args.stop_at and st + 1 < args.steps
        if ((st + 1) % args.ckpt_every == 0 and st + 1 < args.steps) or pause:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            gen=gen.get_state(), gnoise=gnoise.get_state(), step=st + 1, log=log), part + ".tmp")
            os.replace(part + ".tmp", part)
        if pause:
            print(f"paused at step {st + 1} ({part})", flush=True)
            return
    torch.save(dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    cfg=dict(w=args.w, width=args.width, modes=args.modes, layers=args.layers), ib=args.ib,
                    sigma=args.sigma, roll=args.roll, roll_warmup=args.roll_warmup, loss=args.loss, log=log,
                    steps=args.steps, n_traj=B), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path} ({time.time() - t0:.0f} s)", flush=True)


def spectral(n, L):
    """Angular wavenumbers along y (rows) and x (columns) of the periodic box."""
    k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    return k[:, None], k[None, :]


def inv_lap(q, L):
    """psi with Lap psi = q on the periodic box (zero mean): q [..., n, n]."""
    ky, kx = spectral(q.shape[-1], L)
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    ph = -np.fft.fft2(q) / k2
    ph[..., 0, 0] = 0.0
    return np.real(np.fft.ifft2(ph))


def fields(args, m, seed, n_traj):
    """z from the encoder on every window (data arm) and the true fields on the same frames: dict of [B, T, n, n]."""
    c = e69.load(args, n_traj, seed, "c", np.float64)
    q = e69.load(args, n_traj, seed, "q", np.float64).numpy()
    z = e70.latent_paths(m, c, args.nt, False)[0].numpy()
    c = c.numpy()
    ky, kx = spectral(c.shape[-1], args.L)
    d = (lambda f, k: np.real(np.fft.ifft2(1j * k * np.fft.fft2(f))))
    psi = inv_lap(q, args.L)
    u, v = -d(psi, ky), d(psi, kx)
    ct = np.gradient(c, args.dt, axis=1)
    out = dict(z=z, q=q, psi=psi, u=u, v=v, ct=ct, adv=u * d(c, kx) + v * d(c, ky),
               gc=np.hypot(d(c, kx), d(c, ky)))
    return {k: a[:, args.w:-1] for k, a in out.items()}


def r2_point(F, cols, mask):
    """Share of z's variance on mask explained by a + sum_i b_i f_i."""
    z = F["z"][mask]
    A = np.stack([np.ones_like(z)] + [F[k][mask] for k in cols], 1)
    res = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    return float(1 - res.var() / z.var()) if z.var() > 0 else None


def r2_probe(tr, ev, target, sl):
    """A translation-invariant linear probe target ~ H * z (one complex gain per wavenumber), fitted on the training
    trajectories and scored on the held-out ones over the scored block."""
    Zt, Ft = np.fft.fft2(tr["z"]), np.fft.fft2(tr[target])
    H = (np.conj(Zt) * Ft).sum((0, 1)) / np.maximum((np.abs(Zt) ** 2).sum((0, 1)), 1e-300)
    pred = np.real(np.fft.ifft2(H * np.fft.fft2(ev["z"])))[..., sl, sl]
    f = ev[target][..., sl, sl]
    den = ((f - f.mean()) ** 2).sum()
    return float(1 - ((f - pred) ** 2).sum() / den) if den > 0 else None


def zdiag(args):
    """What z holds: its rms against c's increment; pointwise linear fits of z by the true q, psi, (u, v), c_t and the
    advection u . grad c on the held-out trajectories (all points, and the 20 % with the largest |grad c|); and
    translation-invariant linear probes of psi and q from z (fitted on data seed 4000 + s, scored on 5000 + s). The truth
    is used for diagnosis only."""
    s = args.seed
    g = e69.grid_of(args)
    m = load_model(args).double()
    tr = fields(args, m, 4000 + s, args.n_train)
    ev = fields(args, m, 5000 + s, args.n_eval)
    sl = g.sl
    F = {k: a[..., sl, sl].reshape(-1) for k, a in ev.items()}
    top = F["gc"] > np.quantile(F["gc"], 0.8)
    out = dict(config=vars(args), rms_z=float(np.sqrt((F["z"] ** 2).mean())),
               rms_z_top=float(np.sqrt((F["z"][top] ** 2).mean())),
               inc_c=float(np.sqrt((ev["ct"][..., sl, sl] ** 2).mean()) * args.dt))
    sets = (("q", ["q"]), ("psi", ["psi"]), ("uv", ["u", "v"]), ("ct", ["ct"]), ("adv", ["adv"]))
    for tag, mask in (("all", np.ones_like(top)), ("top", top)):
        for name, cols in sets:
            out[f"r2_{name}_{tag}"] = r2_point(F, cols, mask)
    for target in ("psi", "q"):
        out[f"probe_{target}"] = r2_probe(tr, ev, target, sl)
    print(f"[passive a {args.flow:g} s{s}] rms z {out['rms_z']:.3e} (top |grad c| {out['rms_z_top']:.3e}; c's increment "
          f"{out['inc_c']:.3e})", flush=True)
    for tag in ("all", "top"):
        print(f"  pointwise R^2 ({tag}): " + ", ".join(f"{n} {out[f'r2_{n}_{tag}']:.3f}" for n, _ in sets), flush=True)
    print("  probe from z: " + ", ".join(f"{k} {out[f'probe_{k}']:.3f}" if out[f"probe_{k}"] is not None else f"{k} n/a"
                                         for k in ("psi", "q")), flush=True)
    e70.save(args, out)


def readouts(runs, a, s, kappa):
    """exp78.readouts on ex80 files."""
    pj, pn, ej = (os.path.join(runs, f"ex80_{k}_a{a:g}_s{s}.{x}") for k, x in (("plane", "json"), ("plane", "npz"),
                                                                              ("enc", "json")))
    out = {}
    if os.path.exists(pj) and os.path.exists(pn):
        with open(pj) as f:
            r = json.load(f)
        out["plane"] = {k: v["lam"] for k, v in r["plane"].items()}
        out["unlifted"] = r["quotients"]
        out["error_one"] = r["error_one"]
        out["S_lift"] = r["S_lift"]
    if os.path.exists(ej):
        with open(ej) as f:
            r = json.load(f)
        out["enc"] = r["quotients"]
        out.setdefault("error_one", r["error_one"])
    return out or None


def summary(args):
    flows = [float(x) for x in args.flows.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    res, rows = {}, []
    for a in flows:
        for s in seeds:
            q = readouts(args.runs, a, s, args.kappa)
            if q is None:
                continue
            o = dict(error_one=q["error_one"], S_lift=q.get("S_lift"))
            zp = os.path.join(args.runs, f"ex80_zdiag_a{a:g}_s{s}.json")
            if os.path.exists(zp):
                with open(zp) as f:
                    o["zdiag"] = {k: v for k, v in json.load(f).items() if k != "config"}
            for rd in ("plane", "enc"):
                if rd in q:
                    o[rd] = dict(e78.separation(q[rd]), quotients=q[rd])
                    x = o[rd]
                    rows.append(f"| {a:g} | {s} | {rd} | {q['error_one']:.4f} | {x['largest_obs']:.1e} ({x['largest_obs_at']}) "
                                "| " + ", ".join(f"{v:.2f}" for v in x["boosts"]) + " | "
                                + ", ".join(f"{v:.2f}" for v in x["sups"]) + f" | {x['sep']:.2f} |")
            res[f"{a:g}_{s}"] = o
    md = ("| a | seed | readout | one-step error | observed algebra and S, largest | boosts / largest | superpositions x, y, "
          "xy, x^2 - y^2, r^2 / largest | separation |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    print(md)
    for k, o in res.items():
        if "zdiag" in o:
            zd = o["zdiag"]
            print(f"  {k}: rms z {zd['rms_z']:.2e}; " + ", ".join(f"{n} {v:.3f}" for n, v in zd.items()
                                                               if n.startswith(("r2_", "probe_")) and v is not None)
                  + f"; S's lift {o['S_lift']}")
    if args.save:
        with open(args.save + ".json", "w") as f:
            json.dump(res, f, indent=1)
        with open(args.save + ".md", "w") as f:
            f.write(md + "\n")
        print(f"saved {args.save}.json and .md")
    return res


def tally(name, vals, rule, need):
    have = [v for v in vals if v is not None]
    ok = sum(bool(v) for v in have)
    st = "MET" if ok >= need else ("NOT MET" if ok + len(vals) - len(have) < need else "PENDING")
    print(f"- {name} {st} ({ok}/{len(vals)}, {len(vals) - len(have)} missing): {rule}")
    return st


def verdicts(args):
    """PL0-PL8 (README, exp80 pre-registration of 08.11.2026) on seeds 42-44; the oracle's boosts from the
    repository's results/tracer/summary.json."""
    res = summary(args)
    with open(ORACLE) as f:
        orc = json.load(f)["runs"]["oracle"]
    seeds = [int(x) for x in args.seeds.split(",")]
    B = ("boost_x", "boost_y")

    def per(f):
        out = []
        for s in seeds:
            r0, r1 = res.get(f"0_{s}"), res.get(f"1_{s}")
            try:
                out.append(f(r0, r1, s))
            except (KeyError, TypeError):
                out.append(None)
        return out

    v = {}
    v["PL0"] = tally("PL0", per(lambda r0, r1, s: r0["error_one"] <= 0.01 and r1["error_one"] <= 0.03),
                     "one-step error <= 0.01 at a = 0 and <= 0.03 at a = 1", len(seeds))
    v["PL1"] = tally("PL1", per(lambda r0, r1, s: max(r0["plane"]["boosts"]) <= 0.2),
                     "a = 0: plane's boosts <= 0.2 of the largest of the observed algebra and S", 2)
    v["PL2"] = tally("PL2", per(lambda r0, r1, s: r0["zdiag"]["rms_z"] <= 0.1 * r1["zdiag"]["rms_z"]),
                     "rms z at a = 0 <= 0.1 of a = 1's", 2)
    v["PL3"] = tally("PL3", per(lambda r0, r1, s: all(0.5 <= r1["plane"]["quotients"][k] / orc[str(s)]["quotients"][k]
                                                      <= 2 for k in B)),
                     "a = 1: plane's boost quotients within a factor 2 of the oracle's", 2)
    v["PL4"] = tally("PL4", per(lambda r0, r1, s: all(r1["plane"]["quotients"][k] >= 1e3 * r0["plane"]["quotients"][k]
                                                      for k in B)),
                     "plane's boost quotients at a = 1 >= 1e3 times a = 0's", 2)
    v["PL5"] = tally("PL5", per(lambda r0, r1, s: min(r1["plane"]["boosts"]) >= 1.5),
                     "a = 1: plane's boosts >= 1.5 times the largest", 2)
    v["PL6"] = tally("PL6", per(lambda r0, r1, s: r1["zdiag"]["r2_adv_all"] >= 0.5
                                and r1["zdiag"]["r2_adv_all"] > r1["zdiag"]["r2_ct_all"]
                                and r1["zdiag"]["probe_psi"] <= 0.2),
                     "a = 1: z by u . grad c >= 0.5 and above c_t; probe of psi <= 0.2", 2)
    v["PL7"] = tally("PL7", per(lambda r0, r1, s: max(r1["enc"]["boosts"]) <= 0.3),
                     "a = 1: enc's boosts <= 0.3 of the largest", 2)
    v["PL8"] = tally("PL8", per(lambda r0, r1, s: abs(r1["S_lift"] + 2) <= 0.3),
                     "a = 1: S's hidden lift within 0.3 of -2", 2)
    if args.save:
        with open(args.save + "_verdicts.json", "w") as f:
            json.dump(v, f, indent=1)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "train", "zdiag", "fins", "enc", "summary", "verdicts"])
    ap.add_argument("--flow", type=float, default=0.0, help="the hidden vorticity's scale a")
    ap.add_argument("--flows", default="0,1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--runs", default=os.path.join(RESULTS, "tracer80_runs"))
    ap.add_argument("--cache", default=os.path.join(RESULTS, "tracer_cache"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ib", type=float, default=1e-3, help="the bottleneck's weight lambda")
    ap.add_argument("--sigma", type=float, default=0.1, help="the bottleneck's noise on z during training")
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--roll", type=int, default=4)
    ap.add_argument("--roll-warmup", type=int, default=0, help="steps over which the rollout grows from 4 to --roll")
    ap.add_argument("--loss", choices=["abs", "rel"], default="abs", help="rel: step k's error over (k inc)^2")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute each rollout step in the backward pass")
    ap.add_argument("--z-inc", type=float, default=0.01)
    ap.add_argument("--n-traj", type=int, default=1024)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=40)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--stop-at", type=int, default=0, help="train: save the resumable checkpoint at this step and stop")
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
    e70.load_emulator = load_model
    if args.what == "data":
        e69.load(args, args.n_traj, 6000 + args.seed)
        for sd, nn_ in ((4000, args.n_train), (5000, args.n_eval)):
            e69.load(args, nn_, sd + args.seed, "c", np.float64)
    elif args.what == "train":
        train(args)
    elif args.what == "zdiag":
        zdiag(args)
    elif args.what == "fins":
        e70.fins(args)
    else:
        e78.enc(args)


if __name__ == "__main__":
    main()
