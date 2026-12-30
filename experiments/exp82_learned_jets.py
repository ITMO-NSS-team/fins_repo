"""Experiment 82 -- exp81's generalised-symmetry and integrability test through learned 1-D steppers (GPU or CPU).

exp81 builds FINS's pencil through the exact solver. Here the solver is replaced by a learned stepper
u(t) -> u(t + dt) at the snapshot spacing: u + F(u), F a 1-D FNO without a coordinate channel (translation-equivariant on
the torus), trained on the solver's trajectories (data 8600 + s, exp81's initial conditions) on rollouts of --roll
steps, each step's error over its own increment. Budgets (training steps) form an accuracy ladder. FINS: the transport
J_theta Q = d/de S_theta^k(u + e Q) by forward-mode differentiation of the rollout in float64, on exp81's training data
(4600 + s) in exp81's class, against exp81's reference (the exact commutator on generic fields). The exact transport on
the same data gives the exact pencil and the learned operator's transport error over the class (Proposition 2):
  eta = ||D^(-1/2) (A_theta - A)||_2 with the exact normaliser D (A, A_theta: the exact and learned transport blocks),
and Weyl's bound |sqrt(lam_theta,i) - sqrt(lam_i)| <= eta for the pencils with that normaliser.

  python exp82_learned_jets.py train --pde bo --seed 42 --budget 8000
  python exp82_learned_jets.py fins --pde bo --seed 42 --budget 8000 --save learned82/bo_s42_b8000
  python exp82_learned_jets.py summary --runs learned82 --seeds 42,43,44
"""

import argparse
import json
import math
import os
import pickle
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.func import jvp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp46_jet_symmetries as e46                         # noqa: E402
import exp81_nonlocal_jets as e81                          # noqa: E402
from window_stepper import to_float64                      # noqa: E402

RESULTS = e81.RESULTS
MISS_OK = 0.05
RHO = 100.0                 # w*'s learned quotient over the u_x floor: below, consistent with exact at this resolution
RATIO = (0.8, 1.5)          # fkdv: learned over exact quotient at w5.5 (the stepper measures the breaking)
FALL = 0.5                  # w*'s learned quotient, top budget over the one before


class SpectralConv1d(nn.Module):
    """Fourier layer on the lowest `modes` rfft modes, in the input's precision (neuralop 2.0's SpectralConv returns
    complex64 whatever the input, which caps a float64 tangent at single precision)."""

    def __init__(self, cin, cout, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.randn(cin, cout, modes, dtype=torch.cfloat) / (cin * cout) ** 0.5)

    def forward(self, x):
        xf = torch.fft.rfft(x)
        out = torch.zeros(x.shape[0], self.w.shape[1], xf.shape[-1], dtype=xf.dtype, device=x.device)
        m = min(self.modes, xf.shape[-1])
        out[..., :m] = torch.einsum("bim,iom->bom", xf[..., :m], self.w[..., :m].to(xf.dtype))
        return torch.fft.irfft(out, n=x.shape[-1])


class Stepper(nn.Module):
    """u [B, n] -> u + F(u), F a 1-D FNO (lift, Fourier layers with pointwise skips and GELU, projection), no
    coordinate channel: exactly translation-equivariant on the torus."""

    def __init__(self, modes=64, width=64, layers=4):
        super().__init__()
        self.lift = nn.Conv1d(1, width, 1)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv1d(width, 2 * width, 1), nn.GELU(), nn.Conv1d(2 * width, 1, 1))

    def forward(self, u):
        h = self.lift(u[:, None])
        for i, (sc, sk) in enumerate(zip(self.spec, self.skip)):
            h = sc(h) + sk(h)
            if i + 1 < len(self.spec):
                h = nn.functional.gelu(h)
        return u + self.proj(h)[:, 0]


def read_partial(part, dev):
    """A resumable checkpoint, or None (an unreadable one, e.g. truncated, is removed)."""
    if not os.path.exists(part):
        return None
    try:
        return torch.load(part, map_location=dev, weights_only=False)
    except (EOFError, RuntimeError, OSError, pickle.UnpicklingError) as err:
        print(f"unreadable {part} ({type(err).__name__}: {err}); removed, starting over", flush=True)
        os.remove(part)
        return None


def spec_of(args):
    spec = dict(e81.PDES[args.pde])
    spec["nu"] = e81.NU if args.nu is None else args.nu
    return spec


def tag_of(args):
    return ("" if args.nu is None else f"_nu{args.nu:g}") + args.tag


def ckpt_path(args):
    return os.path.join(RESULTS, "learned82", f"stepper_{args.pde}{tag_of(args)}_s{args.seed}_b{args.budget}_m"
                        f"{args.modes}_w{args.width}_r{args.roll}" + ("_fp64" if args.fp64 else "") + ".pt")


def trajectories(args, spec, seed, count):
    sol = e81.Solver(args.pde, spec["n"], spec["nu"])
    u = sol.solve(e81.initial(args.pde, spec["n"], count, np.random.default_rng(seed)), spec["nt"], spec["dt"],
                  spec["nsub"])
    if not torch.isfinite(u).all():
        raise SystemExit("non-finite solution")
    return sol, u                                                                         # [count, nt, n] float64


def rollout_error(model, U, roll):
    """Per step k = 1..roll: sum over the batch of ||S^k u0 - u_k||^2 and ||u_k - u0||^2, all starts."""
    nt = U.shape[1]
    err, inc = torch.zeros(roll, dtype=torch.float64), torch.zeros(roll, dtype=torch.float64)
    with torch.no_grad():
        for j in range(nt - roll):
            u = U[:, j]
            for k in range(roll):
                u = model(u)
                err[k] += float(((u - U[:, j + k + 1]) ** 2).sum())
                inc[k] += float(((U[:, j + k + 1] - U[:, j]) ** 2).sum())
    return (err / inc).sqrt().tolist()


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dt = torch.float64 if args.fp64 else torch.float32
    path = ckpt_path(args)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        print(f"{path} exists", flush=True)
        return
    spec = spec_of(args)
    _, U = trajectories(args, spec, 8600 + args.seed, args.n_traj)
    _, V = trajectories(args, spec, 9600 + args.seed, args.n_val)
    U, V = U.to(dev, dt), V.to(dev, dt)
    torch.manual_seed(args.seed)
    model = Stepper(args.modes, args.width, args.layers).to(dev)
    if args.fp64:
        to_float64(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.budget, pct_start=0.05)
    part = path + ".partial"
    ck = read_partial(part, dev)
    start, log = 0, []
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"]); start, log = ck["step"], ck["log"]
        print(f"resumed from {part} at step {start}", flush=True)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[{args.pde}{tag_of(args)} s{args.seed}] stepper: modes {args.modes}, width {args.width}, layers "
          f"{args.layers}, {nparam} parameters, {'float64' if args.fp64 else 'float32'} on {dev}; budget {args.budget}, "
          f"batch {args.batch}, roll {args.roll}; data {tuple(U.shape)}", flush=True)
    t0 = time.time()
    nt = U.shape[1]
    for st in range(start, args.budget):
        idx = torch.randint(0, U.shape[0], (args.batch,), device=dev)
        j0 = torch.randint(0, nt - args.roll, (args.batch,), device=dev)
        u0 = U[idx, j0]
        u, loss = u0, 0.0
        for k in range(1, args.roll + 1):
            u = model(u)
            tk = U[idx, j0 + k]
            loss = loss + ((u - tk) ** 2).mean() / ((tk - u0) ** 2).mean() / args.roll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % args.log_every == 0 or st + 1 == args.budget:
            model.eval()
            ev = rollout_error(model, V, args.roll)
            model.train()
            log.append(dict(step=st + 1, loss=float(loss.detach()), val=ev))
            print(f"  step {st + 1}: loss {float(loss.detach()):.3e}; held-out error over increment, steps 1..{args.roll}: "
                  + " ".join(f"{v:.2e}" for v in ev) + f" ({time.time() - t0:.0f} s)", flush=True)
        if (st + 1) % args.ckpt_every == 0 and st + 1 < args.budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(), step=st + 1, log=log), part + ".tmp")
            os.replace(part + ".tmp", part)
        if args.stop_at and st + 1 >= args.stop_at and st + 1 < args.budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(), step=st + 1, log=log), part + ".tmp")
            os.replace(part + ".tmp", part)
            print(f"paused at step {st + 1}", flush=True)
            return
    torch.save(dict(model={k: v for k, v in model.state_dict().items() if torch.is_tensor(v)}, log=log,
                    args=vars(args)), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path} ({time.time() - t0:.0f} s)", flush=True)


def load_model(args, dev):
    ck = torch.load(ckpt_path(args), map_location="cpu", weights_only=False)
    model = Stepper(args.modes, args.width, args.layers)
    model.load_state_dict(ck["model"])
    return to_float64(model).to(dev).eval(), ck["log"]


def fins(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    spec = spec_of(args)
    t0 = time.time()
    model, log = load_model(args, dev)
    sol, ut = trajectories(args, spec, 4600 + args.seed, args.n_train)
    _, ue = trajectories(args, spec, 5600 + args.seed, args.n_eval)
    err_eval = rollout_error(lambda v: model(v.to(dev)).cpu(), ue, args.K)
    klass = e81.Klass(args.pde)
    J1 = torch.fft.irfft(1j * sol.k * torch.fft.rfft(ut), n=spec["n"])
    sigma = float(ut.std())
    k0 = float(((J1 ** 2).mean() / ((ut - ut.mean()) ** 2).mean()).sqrt())
    scale = (sigma, k0)
    nb = len(klass.mons)
    Mt = klass.values(ut, scale).reshape(nb, -1).numpy()
    Me = klass.values(ue, scale).reshape(nb, -1).numpy()

    def learned_transport(u0, Q0):
        """u0 [n], Q0 [nb, n] -> [K, nb, n]: the rollout's tangent, float64."""
        u, d = u0[None].expand(nb, -1).clone().to(dev), Q0.clone().to(dev)
        out = []
        for _ in range(args.K):
            u, d = jvp(model, (u,), (d,))
            out.append(d.cpu())
        return torch.stack(out, 0)

    Z = lambda: np.zeros((nb, nb))
    N, DA, Nl, DAl, NE, G0, trBB = Z(), Z(), Z(), Z(), Z(), Z(), 0.0
    starts = list(range(0, spec["nt"] - args.K, args.every))
    with torch.no_grad():
        for r in range(args.n_train):
            Qall = klass.values(ut[r], scale)                                          # [nb, nt, n]
            for j in starts:
                ex = sol.transport(ut[r, j][None], Qall[:, j][None], args.K, spec["dt"], spec["nsub"])[0]
                le = learned_transport(ut[r, j], Qall[:, j])
                A = (ex - Qall[:, j][None]).permute(1, 0, 2).reshape(nb, -1).numpy()
                Al = (le - Qall[:, j][None]).permute(1, 0, 2).reshape(nb, -1).numpy()
                B = (Qall[:, j + 1:j + 1 + args.K] - Qall[:, j][:, None]).reshape(nb, -1).numpy()
                Q0 = Qall[:, j].numpy()
                R, Rl, E = A - B, Al - B, Al - A
                N += R @ R.T; DA += A @ A.T + B @ B.T
                Nl += Rl @ Rl.T; DAl += Al @ Al.T + B @ B.T
                NE += E @ E.T
                G0 += args.K * Q0 @ Q0.T
                trBB += float((B ** 2).sum())
    cmu = trBB / np.trace(G0)
    D, Dl = DA + args.mu * cmu * G0, DAl + args.mu * cmu * G0
    ug = e81.generic_fields(spec["n"], args.n_generic, sigma, k0, 7700 + args.seed)
    Nc, Dc = e81.commutator_pencil(lambda v: e81.rhs_exact(args.pde, v, spec["nu"]), klass, scale, ug)
    w = np.array(klass.weights)
    levels = {"all": np.arange(nb)}
    for wv in sorted(set(np.round(w, 6))):
        levels[f"w{wv:g}"] = np.where(np.abs(w - wv) < 1e-6)[0]
    res = {}
    for name, idx in levels.items():
        rank = spec["rank"] if name == "all" else None
        a = e81.analyse(Nl, Dl, Mt, Me, idx, Nc, Dc, args.tol_exact, rank=rank)      # the learned pencil as used
        if a is None:
            continue
        ex = e81.analyse(N, D, Mt, Me, idx, Nc, Dc, args.tol_exact, rank=rank)        # the exact pencil
        T, r = e81.reduce_basis(Mt[idx])
        red = lambda X: T.T @ X[np.ix_(idx, idx)] @ T
        lam_w, _ = e46.gsolve(red(Nl), red(D))                  # learned residual, exact normaliser (Weyl)
        eta2 = float(e46.gsolve(red(NE), red(D))[0][-1])
        m = min(8, len(lam_w))
        weyl = float(np.max(np.abs(np.sqrt(np.clip(lam_w[:m], 0, None))
                                   - np.sqrt(np.clip(np.array(ex["lam"][:m]), 0, None)))))
        a.update(lam_exact=ex["lam"], missing_exact=ex.get("missing"), lam_weyl=lam_w[:8].tolist(),
                 eta=math.sqrt(max(eta2, 0.0)), weyl_gap=weyl)
        res[name] = a
    out = dict(pde=args.pde, nu=spec["nu"], seed=args.seed, budget=args.budget, config=spec, K=args.K, mu=args.mu,
               model=dict(modes=args.modes, width=args.width, layers=args.layers, roll=args.roll, fp64=args.fp64),
               train_log=log, eval_error=err_eval, wstar=e81.wstar_of(args.pde), levels=res,
               monomials=[klass.name(i) for i in range(nb)], weights=klass.weights, rel_change=float(np.sqrt(cmu)))
    print(f"[{args.pde}{tag_of(args)} s{args.seed} b{args.budget}] held-out error over increment, steps 1..{args.K}: "
          + " ".join(f"{v:.1e}" for v in err_eval) + f" ({time.time() - t0:.0f} s)", flush=True)
    for name, a in res.items():
        line = (f"  {name:>6} ({a['n']} -> {a['reduced']}): learned " + " ".join(f"{v:.1e}" for v in a["lam"][:3])
                + " | exact " + " ".join(f"{v:.1e}" for v in a["lam_exact"][:3])
                + f" | eta {a['eta']:.1e}, Weyl gap {a['weyl_gap']:.1e}")
        if a["rank_ref"]:
            line += f" | missing learned {a['missing']:.4f}, exact {a['missing_exact']:.4f}"
        print(line, flush=True)
    out["time"] = time.time() - t0
    if args.save:
        stem = args.save if os.path.isabs(args.save) else os.path.join(RESULTS, args.save)
        os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
        with open(stem + ".json", "w") as f:
            json.dump(out, f, indent=1)
        print(f"  saved {stem}.json", flush=True)


def stat_level(d):
    """The level of the integrability statistic: w* for equations with one scaling weight per term, else the class."""
    return f"w{d['wstar']:g}" if d["pde"] in e81.HOMOGENEOUS else "all"


def floor_level(d):
    """The level holding u_x (weight of u plus one): the learned stepper is exactly translation-equivariant, so u_x's
    quotient is the stepper's own trajectory error, read from data alone."""
    spec = e81.PDES[d["pde"]]
    return f"w{(spec['wu'] if spec['local'] else spec['alpha']) + 1:g}"


def summary(args):
    runs = args.runs if os.path.isabs(args.runs) else os.path.join(RESULTS, args.runs)
    seeds = [int(s) for s in args.seeds.split(",")]
    pdes, budgets = args.pdes.split(","), [int(b) for b in args.budgets.split(",")]

    def load(p, s, b):
        f = os.path.join(runs, f"{p}_s{s}_b{b}.json")
        return json.load(open(f)) if os.path.exists(f) else None

    rows, weyl = {}, []
    for p in pdes:
        for s in seeds:
            for b in budgets:
                d = load(p, s, b)
                if d is None:
                    continue
                lv = stat_level(d)
                a = d["levels"][lv]
                i = 2 if lv == "all" else 0                       # lam3 over the class, or w*'s lowest
                lam, lex, eta = a["lam_weyl"][i], a["lam_exact"][i], a["eta"]
                cert = math.sqrt(max(lam, 0.0)) - eta              # > 0: the exact quotient is certified above 0
                fl = d["levels"][floor_level(d)]["lam"][0]
                rows[f"{p}_s{s}_b{b}"] = dict(level=lv, err1=d["eval_error"][0], eta=eta, eta_all=d["levels"]["all"]["eta"],
                                              floor=fl, rho=a["lam"][i] / fl if fl > 0 else None,
                                              lam=a["lam"][i], lam_weyl=lam, lam_exact=lex, cert=cert,
                                              upper=(math.sqrt(max(lam, 0.0)) + eta) ** 2,
                                              missing=a.get("missing"), missing_all=d["levels"]["all"].get("missing"))
                weyl += [lv_["weyl_gap"] <= lv_["eta"] * (1 + 1e-9) + 1e-12 for lv_ in d["levels"].values()]
                r = rows[f"{p}_s{s}_b{b}"]
                print(f"{p:>5} s{s} b{b:>6}: one-step {r['err1']:.1e}; u_x floor {fl:.1e}; {lv}: learned {r['lam']:.1e} "
                      f"(rho {r['rho']:.1f}), eta {eta:.1e}, "
                      f"exact {lex:.1e}; certified lower sqrt {cert:+.1e}, upper "
                      f"{r['upper']:.1e}; missing {r['missing'] if r['missing'] is None else round(r['missing'], 4)}, "
                      f"class {r['missing_all']:.4f}", flush=True)
    out = dict(rows=rows, weyl_ok=f"{sum(weyl)}/{len(weyl)}")
    print(f"Weyl's bound holds at {sum(weyl)}/{len(weyl)} levels", flush=True)
    lo, mid, top = budgets[0], budgets[max(len(budgets) - 2, 0)], budgets[-1]
    R = lambda p, s, b: rows.get(f"{p}_s{s}_b{b}")
    full = lambda p: [s for s in seeds if all(R(p, s, b) for b in budgets)]
    ver = {}
    ver["L0"] = dict(text="Weyl's bound at every level of every run", met=bool(weyl) and all(weyl),
                     detail=out["weyl_ok"])
    d = {p: sum(R(p, s, top)["floor"] < R(p, s, lo)["floor"] / 4 for s in full(p)) for p in pdes}
    ver["L1"] = dict(text=f"the u_x floor at budget {top} is below a quarter of its value at {lo}",
                     met=all(v == len(seeds) for v in d.values()), detail=d)
    d = sum(R("bo", s, top)["missing"] < MISS_OK for s in full("bo"))
    ver["L2"] = dict(text=f"bo, budget {top}: the lowest at w4 is K4, missing < {MISS_OK}", met=d == len(seeds),
                     detail=d)
    ok = [s for s in full("fkdv") if R("fkdv", s, top)["rho"] >= RHO
          and RATIO[0] <= R("fkdv", s, top)["lam"] / R("fkdv", s, top)["lam_exact"] <= RATIO[1]
          and R("fkdv", s, top)["cert"] > 0]
    ver["L3"] = dict(text=f"fkdv, budget {top}, w5.5: rho >= {RHO}, learned / exact in {RATIO}, certified lower bound > 0",
                     met=len(ok) == len(seeds), detail=len(ok))
    d = {p: sum(R(p, s, b)["rho"] < RHO for s in full(p) for b in budgets) for p in ("bo", "bob")}
    ver["L4"] = dict(text=f"bo and bob, w4: rho < {RHO} at every budget (bob: the breaking is below the stepper's floor)",
                     met=all(v == len(seeds) * len(budgets) for v in d.values()), detail=d)
    fall = lambda p, s: R(p, s, top)["lam"] / R(p, s, mid)["lam"]
    d = dict(bo=sum(fall("bo", s) <= FALL for s in full("bo")), fkdv=sum(fall("fkdv", s) > FALL for s in full("fkdv")))
    ver["L5"] = dict(text=f"from budget {mid} to {top}, w*'s learned quotient falls to <= {FALL} for bo and stays above "
                          f"for fkdv", met=all(v == len(seeds) for v in d.values()), detail=d)
    for k, v in ver.items():
        print(f"{k}: {'MET' if v['met'] else 'NOT MET'} ({v['detail']}) -- {v['text']}", flush=True)
    out["verdicts"] = ver
    if args.save:
        with open(args.save + ".json", "w") as fh:
            json.dump(out, fh, indent=1)


def common(p):
    p.add_argument("--pde", required=True, choices=list(e81.PDES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nu", type=float, default=None)
    p.add_argument("--budget", type=int, required=True, help="training steps")
    p.add_argument("--modes", type=int, default=64, help="rfft modes kept per Fourier layer")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--roll", type=int, default=4)
    p.add_argument("--fp64", action="store_true", help="train in float64")
    p.add_argument("--tag", default="")
    p.add_argument("--threads", type=int, default=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    common(p)
    p.add_argument("--n-traj", type=int, default=1024)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--ckpt-every", type=int, default=5000)
    p.add_argument("--stop-at", type=int, default=0)
    p = sub.add_parser("fins")
    common(p)
    p.add_argument("--n-train", type=int, default=12)
    p.add_argument("--n-eval", type=int, default=6)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--n-generic", type=int, default=96)
    p.add_argument("--tol-exact", type=float, default=1e-11)
    p.add_argument("--save", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", default="learned82")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--pdes", default="bo,fkdv,bob")
    p.add_argument("--budgets", default="2000,8000,32000")
    p.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.cmd == "summary":
        summary(args)
    elif args.cmd == "train":
        if args.threads:
            torch.set_num_threads(args.threads)
        train(args)
    else:
        fins(args)


if __name__ == "__main__":
    main()
