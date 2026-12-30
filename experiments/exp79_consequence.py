"""Experiment 79 -- consequence test: does augmenting by the right algebra make a better emulator of c? exp69's tracer c
in a hidden flow, window emulators of c alone (exp69's WindowFNO2d and recipe) trained with one of three augmentations:

  none -- exp69's recipe.
  obs  -- the observed algebra's finite actions that a fixed-step window emulator can carry: every frame rotated about the
          box centre by a uniform angle, then c -> a c + b (log a uniform in [log A_LO, log A_HI], b uniform in
          [-B_MAX, B_MAX]). Translations and d_t are built into the FNO and the windows; S changes the step.
  heat -- obs's actions after two of the heat closure c_t = D Lap c (D = kappa), each with probability 1/2: the finite
          boost c(x, t) -> exp(-v.x / (2D) + |v|^2 t / (4D)) c(x - v t, t), |v| uniform in the disk of radius V_MAX,
          and the superposition c -> c + h, h one or two Gaussian blobs diffusing with D. Both are symmetries of the
          c-only closure that the hidden flow breaks.

Tests (held-out simulator data, data seed 8000 + s, n_test trajectories in float64):
  indist   -- exp69.window_errors (one step over all windows, K steps from the first window).
  affine   -- indist under c -> a c + b for (a, b) in AFFINE: an exact symmetry, so the simulator's evolution of the
              transformed data is the transformed data; errors relative to the transformed increments.
  blob     -- the held-out initial data with one more tracer blob, evolved by the simulator (the blob moves with the flow).
  tilt     -- the held-out initial tracer times exp(-v.x / (2D)) with |v| = V_MAX, evolved by the simulator.
  rotation -- exp69.commute.

  python exp79_consequence.py check
  python exp79_consequence.py train --aug obs --seed 42;  python exp79_consequence.py eval --aug obs --seed 42 --save <stem>
  python exp79_consequence.py summary --runs <dir>;  python exp79_consequence.py verdicts --runs <dir>
Development (seed 7, 64^2): --n 64 --modes 20 --n-traj 512 --steps 3000 --batch 16.
"""

import argparse
import copy
import json
import math
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp68_emulator_pairs as e68                         # noqa: E402
import exp69_hidden_tracer as e69                          # noqa: E402

RESULTS = e69.RESULTS
AUGS = ("none", "obs", "heat")
A_LO, A_HI, B_MAX = 0.25, 4.0, 1.0
V_FRAC = 2.0 / 3.0                         # V_MAX = V_FRAC * D: exp(-v.x / (2D)) within e^{+-1} at radius 3
BLOB = dict(count=(1, 3), disk=2.5, width=(0.6, 1.4), amp=(0.3, 1.0))
AFFINE = ((3.0, 0.0), (0.3, 0.0), (1.0, 1.0), (2.0, -1.0))
TESTS = ("indist", "blob", "tilt")


# ---------------------------------------------------------------------------------------------------------------------
# The heat closure's finite actions on frames at times t_i = i dt
# ---------------------------------------------------------------------------------------------------------------------
def boost(g, f, v, t, D):
    """exp(-v.x / (2D) + |v|^2 t / (4D)) f(x - v t, t): f [B, T, n, n], v [B, 2], t [T]."""
    s = v[:, None, :] * t[None, :, None]                                                 # [B, T, 2]
    ph = torch.exp(-(g.ikx * s[..., 0, None, None] + g.iky * s[..., 1, None, None]))
    sh = torch.fft.irfft2(torch.fft.rfft2(f) * ph, s=f.shape[-2:])
    ex = (-(v[:, 0, None, None] * g.X + v[:, 1, None, None] * g.Y) / (2 * D))[:, None]
    return sh * torch.exp(ex + ((v ** 2).sum(1)[:, None] * t[None, :] / (4 * D))[..., None, None])


def heat_blobs(g, cen, sig2, amp, t, D):
    """Sum of Gaussian blobs diffusing with D: cen [B, k, 2], sig2, amp [B, k], t [T] -> [B, T, n, n]."""
    s2 = sig2[:, :, None] + 2 * D * t[None, None, :]                                    # [B, k, T]
    r2 = (g.X - cen[..., 0, None, None]) ** 2 + (g.Y - cen[..., 1, None, None]) ** 2   # [B, k, n, n]
    h = (amp[:, :, None] * sig2[:, :, None] / s2)[..., None, None] * torch.exp(-r2[:, :, None] / (2 * s2[..., None, None]))
    return h.sum(1)


def draw_blobs(B, gen, dev, dtype, kmax):
    """Blob parameters (BLOB's ranges; width w gives sigma^2 = w^2 / 2) and a mask of the blobs in use [B, kmax]."""
    u = (lambda *s: torch.rand(*s, generator=gen, device=dev, dtype=dtype))
    k = torch.randint(BLOB["count"][0], BLOB["count"][1], (B,), generator=gen, device=dev)
    use = (torch.arange(kmax, device=dev)[None] < k[:, None]).to(dtype)
    r, th = BLOB["disk"] * u(B, kmax).sqrt(), 2 * math.pi * u(B, kmax)
    cen = torch.stack([r * torch.cos(th), r * torch.sin(th)], -1)
    w = BLOB["width"][0] + (BLOB["width"][1] - BLOB["width"][0]) * u(B, kmax)
    amp = (BLOB["amp"][0] + (BLOB["amp"][1] - BLOB["amp"][0]) * u(B, kmax)) * use
    return cen, w ** 2 / 2, amp


def augment(args, g, frames, gen):
    """frames [B, T, n, n] at times i dt -> transformed frames and the per-sample amplitude factor a [B]."""
    B, T, n = frames.shape[0], frames.shape[1], frames.shape[-1]
    dev, dt_ = frames.device, frames.dtype
    u = (lambda *s: torch.rand(*s, generator=gen, device=dev, dtype=dt_))
    if args.aug == "heat":
        D, t = args.D, args.dt * torch.arange(T, device=dev, dtype=dt_)
        vm = V_FRAC * D
        r, th = vm * u(B).sqrt(), 2 * math.pi * u(B)
        v = torch.stack([r * torch.cos(th), r * torch.sin(th)], 1) * (u(B) < 0.5).to(dt_)[:, None]
        frames = boost(g, frames, v, t, D)
        cen, s2, amp = draw_blobs(B, gen, dev, dt_, BLOB["count"][1] - 1)
        frames = frames + heat_blobs(g, cen, s2, amp * (u(B) < 0.5).to(dt_)[:, None], t, D)
    th = 2 * math.pi * u(B)
    frames = e68.rotate(frames.reshape(-1, n, n), th.repeat_interleave(T), args.L / args.n).reshape(frames.shape)
    a = torch.exp(math.log(A_LO) + (math.log(A_HI) - math.log(A_LO)) * u(B))
    b = B_MAX * (2 * u(B) - 1)
    return a[:, None, None, None] * frames + b[:, None, None, None], a


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------
def emu_path(args):
    win = "" if args.w == 4 else f"_w{args.w}"
    path = os.path.join(RESULTS, "tracer", "consequence", f"w_{args.aug}{win}_n{args.n}_k{args.kappa:g}_m{args.modes}_"
                        f"s{args.seed}{args.tag}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def train(args):
    """exp69.train with the augmentation applied to each batch's window and two targets (loss per sample over a^2; the
    augmentation draws from its own generator, so every arm sees the same windows); resumable from <checkpoint>.partial."""
    path = emu_path(args)
    if os.path.exists(path):
        print(f"exists: {path}")
        return
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = e69.load(args, args.n_traj, 6000 + args.seed)
    torch.manual_seed(args.seed)
    w = args.w
    model = e69.WindowFNO2d(w, args.width, args.modes, args.layers)
    mean, std, inc = e69.moments(c, dev)
    model.norm.copy_(torch.tensor([mean, std, inc]))
    model = model.to(dev)
    cd = c.to(dev)
    del c
    g = e69.grid_of(args, cd.dtype, dev)
    B, T = cd.shape[:2]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen, gaug = torch.Generator(device=dev), torch.Generator(device=dev)
    gen.manual_seed(1000 + args.seed)
    gaug.manual_seed(2000 + args.seed)
    start, log = 0, []
    part = path + ".partial"
    ck = e68.read_partial(part, dev)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        gaug.set_state(ck["gaug"].cpu())
        start, log = ck["step"], ck["log"]
        print(f"resumed from {part} at step {start}", flush=True)
    print(f"training WindowFNO2d (w {w}, augmentation {args.aug}) on {B} trajectories, width {args.width}, modes "
          f"{args.modes}, {args.layers} layers, {args.steps} steps of {args.batch}, lr {args.lr}, {dev}", flush=True)
    ar = torch.arange(1 - w, 3, device=dev)
    t0, tot, cnt = time.time(), 0.0, 0
    for st in range(start, args.steps):
        r = torch.randint(0, B, (args.batch,), device=dev, generator=gen)
        j = torch.randint(w - 1, T - 2, (args.batch,), device=dev, generator=gen)
        fr = cd[r[:, None], j[:, None] + ar]
        if args.aug == "none":
            a = torch.ones(args.batch, device=dev, dtype=fr.dtype)
        else:
            fr, a = augment(args, g, fr, gaug)
        win, y1, y2 = fr[:, :w], fr[:, w], fr[:, w + 1]
        p1 = model(win)
        p2 = model(torch.cat([win[:, 1:], p1[:, None]], 1))
        loss = ((((p1 - y1) ** 2).mean((1, 2)) + ((p2 - y2) ** 2).mean((1, 2))) / a ** 2).mean() / inc ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot, cnt = tot + loss.item(), cnt + 1
        if (st + 1) % args.log_every == 0 or st + 1 == args.steps:
            log.append((st + 1, tot / cnt))
            print(f"  step {st + 1}: loss {tot / cnt:.3e} ({time.time() - t0:.0f} s)", flush=True)
            tot, cnt = 0.0, 0
        if (st + 1) % args.ckpt_every == 0 and st + 1 < args.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            gen=gen.get_state(), gaug=gaug.get_state(), step=st + 1, log=log), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    cfg=dict(w=w, width=args.width, modes=args.modes, layers=args.layers), log=log, steps=args.steps,
                    n_traj=B, aug=args.aug), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path} ({time.time() - t0:.0f} s)", flush=True)


def load_emulator(args):
    ck = torch.load(emu_path(args), map_location="cpu", weights_only=False)
    model = e69.WindowFNO2d(**ck["cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------------------------------------------------
# Test sets and evaluation
# ---------------------------------------------------------------------------------------------------------------------
def test_path(args, name):
    return os.path.join(args.cache, f"conseq_n{args.n}_k{args.kappa:g}_traj{args.n_test}_seed{8000 + args.seed}_"
                                    f"{name}.npy")


def test_sets(args):
    """{name: c [n_test, nt, n, n] float64}: the simulator's evolution of held-out initial data (data seed 8000 + s;
    the extra blob and the tilt's direction from seed 9000 + s), cached as .npy."""
    out = {k: test_path(args, k) for k in TESTS}
    if not all(os.path.exists(p) for p in out.values()):
        os.makedirs(args.cache, exist_ok=True)
        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        g = e69.grid_of(args, torch.float64, dev)
        q0, c0 = e69.initial(g, args.n_test, np.random.default_rng(8000 + args.seed))
        gen = torch.Generator(device=dev)
        gen.manual_seed(9000 + args.seed)
        cen, s2, amp = draw_blobs(args.n_test, gen, dev, torch.float64, 1)
        tz = torch.zeros(1, dtype=torch.float64, device=dev)
        th = 2 * math.pi * torch.rand(args.n_test, generator=gen, device=dev, dtype=torch.float64)
        v = V_FRAC * args.D * torch.stack([torch.cos(th), torch.sin(th)], 1)
        inits = dict(indist=c0, blob=c0 + e69.qg2d.filt(g, heat_blobs(g, cen, s2, amp, tz, args.D)[:, 0]),
                     tilt=boost(g, c0[:, None], v, tz, args.D)[:, 0])
        t0 = time.time()
        with torch.no_grad():
            for k, ci in inits.items():
                _, c = e69.solve(g, q0, ci, args.nt, args.dt, args.nsub)
                tmp = f"{out[k]}.{os.getpid()}.tmp.npy"
                np.save(tmp, c.cpu().numpy())
                os.replace(tmp, out[k])
        print(f"  generated the test sets (seed {8000 + args.seed}, {args.n_test} trajectories) in "
              f"{time.time() - t0:.0f} s", flush=True)
    return {k: torch.from_numpy(np.load(p)) for k, p in out.items()}


def evaluate(args):
    """Errors of one trained emulator on every test (float64 on the CPU, float32 on the GPU unless --fp64)."""
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if (dev == "cpu" or args.fp64) else torch.float32
    g = e69.grid_of(args)
    model = copy.deepcopy(load_emulator(args)).to(dtype).to(dev)
    sets = test_sets(args)
    on = (lambda a: a.to(dtype).to(dev))
    out = dict(config=vars(args), dtype=str(dtype), errors={}, affine={})
    t0 = time.time()
    for k in TESTS:
        e1, eK = e69.window_errors(model, on(sets[k]), args.K, g.sl)
        out["errors"][k] = dict(one=e1, K=eK)
    for a, b in AFFINE:
        e1, eK = e69.window_errors(model, on(a * sets["indist"] + b), args.K, g.sl)
        out["affine"][f"{a:g},{b:g}"] = dict(one=e1, K=eK)
    out["commute"] = e69.commute(model, on(sets["indist"]), g)
    out["seconds"] = time.time() - t0
    print(f"[{args.aug} s{args.seed}] one-step / {args.K}-step errors: " + "  ".join(
        f"{k} {v['one']:.4f} / {v['K']:.4f}" for k, v in out["errors"].items()), flush=True)
    print("  affine (a, b): " + "  ".join(f"({k}) {v['one']:.4f} / {v['K']:.4f}" for k, v in out["affine"].items())
          + ";  rotation commutator " + "  ".join(f"{k} {v:.1e}" for k, v in out["commute"].items()), flush=True)
    if args.save:
        stem = args.save if os.path.isabs(args.save) else os.path.join(RESULTS, args.save)
        os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
        with open(stem + ".json", "w") as f:
            json.dump(out, f, indent=1)
        print(f"  saved {stem}.json", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Self-test of the heat closure's actions, summary
# ---------------------------------------------------------------------------------------------------------------------
def check(args):
    """The boost and the blobs solve c_t = D Lap c: compare with the exact heat propagator on a 64^2 grid."""
    g = e69.grid_of(argparse.Namespace(n=64, L=args.L, score=args.score, kappa=args.kappa))
    D, T = args.D, 6
    t = args.dt * torch.arange(T, dtype=torch.float64)
    gen = torch.Generator()
    gen.manual_seed(0)
    cen, s2, amp = draw_blobs(3, gen, "cpu", torch.float64, 2)
    c0 = heat_blobs(g, cen, s2, amp, t[:1], D)[:, 0]
    prop = torch.exp(-D * g.K2[None] * t[:, None, None])                                # [T, n, n/2+1]
    heat = (lambda f: torch.fft.irfft2(torch.fft.rfft2(f)[:, None] * prop, s=f.shape[-2:]))
    c = heat(c0)
    print(f"blobs against the heat propagator: max error {float((heat_blobs(g, cen, s2, amp, t, D) - c).abs().max()):.2e} "
          f"(max |c| {float(c.abs().max()):.2f})")
    v = V_FRAC * D * torch.tensor([[1.0, 0.0], [0.6, -0.8], [0.0, 0.0]], dtype=torch.float64)
    lhs = boost(g, c, v, t, D)
    rhs = heat(boost(g, c0[:, None], v, t[:1], D)[:, 0])
    print(f"boost of the evolution against the evolution of the boost: max error {float((lhs - rhs).abs().max()):.2e} "
          f"(relative {float((lhs - rhs).norm() / rhs.norm()):.2e})")


def summary(args):
    """Per seed: each arm's one-step and K-step errors on every test (rows) and the rotation commutator at 30 degrees."""
    out, rows = {}, []
    for s in [int(x) for x in args.seeds.split(",")]:
        o = {}
        for a in AUGS:
            p = os.path.join(args.runs, f"conseq_{a}{'' if args.w == 4 else f'_w{args.w}'}_s{s}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                x = json.load(f)
            o[a] = {**{f"{k} one": v["one"] for k, v in x["errors"].items()},
                    **{f"{k} K": v["K"] for k, v in x["errors"].items()},
                    **{f"affine ({k}) one": v["one"] for k, v in x["affine"].items()},
                    **{f"affine ({k}) K": v["K"] for k, v in x["affine"].items()},
                    "rotation 30": x["commute"]["rotation 30"]}
        if not o:
            continue
        out[s] = o
        for k in next(iter(o.values())):
            rows.append(f"| {s} | {k} | " + " | ".join(f"{o[a][k]:.4f}" if a in o else "-" for a in AUGS) + " |")
    md = "| seed | quantity | " + " | ".join(AUGS) + " |\n|---|---|" + "---|" * len(AUGS) + "\n" + "\n".join(rows)
    print(md)
    if args.save:
        with open(args.save + ".json", "w") as f:
            json.dump(out, f, indent=1)
        with open(args.save + ".md", "w") as f:
            f.write(md + "\n")
        print(f"saved {args.save}.json and .md")
    return out


def tally(name, vals, rule, need):
    """MET when at least need of vals hold, NOT MET when that can no longer happen, PENDING otherwise (None = missing)."""
    have = [v for v in vals if v is not None]
    ok = sum(bool(v) for v in have)
    st = "MET" if ok >= need else ("NOT MET" if ok + len(vals) - len(have) < need else "PENDING")
    print(f"- {name} {st} ({ok}/{len(vals)}, {len(vals) - len(have)} missing): {rule}")
    return st


def verdicts(args):
    """The registered predictions CT0-CT3 (README_EXPERIMENTS.md, exp79's pre-registration) from summary's numbers."""
    out = summary(args)
    seeds = [int(x) for x in args.seeds.split(",")]
    two3 = -(-2 * len(seeds) // 3)

    def per_seed(f, *arms):
        return [f(out[s]) if s in out and all(a in out[s] for a in arms) else None for s in seeds]

    v = {}
    v["CT0"] = tally("CT0", per_seed(lambda o: o["none"]["indist one"] <= 0.02, "none"),
                     "none: held-out one-step error at most 0.02", two3)
    v["CT1"] = tally("CT1", per_seed(lambda o: all(o["none"][k] >= 1.5 * o["obs"][k]
                                                   for k in ("affine (1,1) one", "affine (2,-1) one")), "none", "obs"),
                     "one-step error under c -> c + 1 and c -> 2c - 1: none at least 1.5 times obs", two3)
    v["CT2"] = tally("CT2", per_seed(lambda o: all(abs(o["heat"][f"{k} one"] / o["obs"][f"{k} one"] - 1) <= 0.10
                                                   for k in TESTS), "obs", "heat"),
                     "one-step error in distribution, with a blob and tilted: heat within 10 % of obs", two3)
    v["CT3"] = tally("CT3", per_seed(lambda o: max(o["obs"]["rotation 30"], o["heat"]["rotation 30"])
                                     <= 0.7 * o["none"]["rotation 30"], "none", "obs", "heat"),
                     "rotation commutator at 30 degrees: obs and heat at most 0.7 of none", two3)
    if args.save:
        with open(args.save + "_verdicts.json", "w") as f:
            json.dump(v, f, indent=1)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "data", "train", "eval", "summary", "verdicts"])
    ap.add_argument("--aug", default="none", choices=AUGS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--runs", default=os.path.join(RESULTS, "tracer", "consequence"))
    ap.add_argument("--cache", default=os.path.join(RESULTS, "tracer_cache"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--D", type=float, default=None, help="the heat closure's diffusivity (default kappa)")
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--n-traj", type=int, default=1024)
    ap.add_argument("--n-test", type=int, default=32)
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
    ap.add_argument("--fp64", action="store_true", help="evaluation in float64 on the GPU (always on the CPU)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.D is None:
        args.D = args.kappa
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.what == "check":
        check(args)
    elif args.what == "data":
        e69.load(args, args.n_traj, 6000 + args.seed)
        test_sets(args)
    elif args.what == "train":
        train(args)
    elif args.what == "eval":
        evaluate(args)
    elif args.what == "summary":
        summary(args)
    else:
        verdicts(args)


if __name__ == "__main__":
    main()
