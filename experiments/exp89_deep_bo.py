"""Experiment 89 (D89) -- the Benjamin-Ono hierarchy one level deeper: the fifth law's multiplier, the flow K5, their
Noether pairing and the fifth density; fKdV and BO-Burgers as controls.

D87's density class (H on single factors, also with up to three H factors) does not hold BO's fifth density, and A81's
class (products of d_x^b G^a u and G of products, here with four factors) holds neither the fifth multiplier nor K5:
the equation's references in it stop at four multipliers (the fifth direction at 1.9e-9) and leave K5 at 2.5e-12, not
at round-off. Both lie in A81's class with mixed monomials, a product of factors times G of a product (MixKlass).
  bo    multipliers by adjoint transport through A81's solver (exp88's) to weight 4; symmetries by A81's transport
        pencil to weight 5, base and refined (substeps x4), A81's refinement count from the bottom; Noether: D_x
        Lambda in the symmetry span (D_x of the fifth multiplier is K5) and the weight-1 operator pencil over D_x,
        G D_x, u, G u; the fifth density by the homotopy formula, I(u) = sum_d <Lambda_d(u), u> / (d + 1) over the
        parts of degree d of the weight-4 multiplier, its drift over its spread through the solver at both
        resolutions, and that of its local part alone.
  fkdv  multipliers to weight 4.5 (alpha = 1.5); pairing with A81's fKdV span (exp81 runs, base and refined).
  bob   multipliers to weight 4; symmetries to weight 5.
Truth (scoring only): the equation's references on A81's generic fields in the same reduced classes, per weight level:
cosymmetries D_Lambda[u](K) + D_K[u]^T Lambda(u) = 0, symmetries [K, Q] = 0 (A81's commutator); the fifth density's
rate <Lambda(u), K(u)> on random zero-mean states. Multiplier data zero-mean (A81's initial data; data seed 1000 + s).

  python exp89_deep_bo.py run --pde bo --seed 1 --sym-runs <exp81 runs, for fkdv> --out <json>
  python exp89_deep_bo.py summary --runs <dir> --seeds 122,...,131 --out <stem>
"""

import argparse
import itertools
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from torch.func import jvp, vjp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import exp46_jet_symmetries as e46                         # noqa: E402
import exp81_nonlocal_jets as e81                          # noqa: E402
import exp87_integrable as e87                             # noqa: E402
import exp88_noether as e88                                # noqa: E402

PAD = 4
TOL_REF = 1e-11
NTR, NT, HOR, EVERY = 32, 49, 16, 16                      # multiplier data, as exp88
SETUP = {
    "bo": dict(wmult=4.0, wsym=5.0, nf=4, sym=True, rank=4, mult=5),
    "bob": dict(wmult=4.0, wsym=5.0, nf=4, sym=True, rank=2, mult=1),
    "fkdv": dict(wmult=4.5, wsym=None, nf=4, sym=False, rank=2, mult=3),
}
GSIZES, MSIZES = (2, 3, 4), ((1, 2), (1, 3), (2, 2))
MISS_OK, SHARE_OK, NEXT_OK, MISS_SYM = 1e-6, 1e-9, 1e-2, 0.05


class MixKlass:
    """A81's monomials plus mixed ones: ('p', comb) a product of factors (a, b) = d_x^b G^a u, ('g', comb) G of a
    product, ('m', (pc, gc)) a product of factors times G of a product; at most nf factors, weight <= wmax."""

    def __init__(self, pde, nf, wmax):
        al = e81.PDES[pde]["alpha"]
        self.alpha, self.local = al, False
        wu, wg = al, al - 1
        eps = 1e-9
        facs = [(a, b) for a in (0, 1) for b in range(0, 10) if wu + b + (a * wg if a else 0) <= wmax + eps]
        w = {f: wu + f[1] + (f[0] * wg if f[0] else 0) for f in facs}
        mons, wts = [("p", ())], [0.0]
        for m in range(1, nf + 1):
            for comb in itertools.combinations_with_replacement(facs, m):
                s = sum(w[f] for f in comb)
                if s <= wmax + eps:
                    mons.append(("p", comb))
                    wts.append(s)
        for m in GSIZES:
            for comb in itertools.combinations_with_replacement(facs, m):
                s = sum(w[f] for f in comb) + wg
                if m <= nf and s <= wmax + eps:
                    mons.append(("g", comb))
                    wts.append(s)
        for mp, mg in MSIZES:
            for pc in itertools.combinations_with_replacement(facs, mp):
                for gc in itertools.combinations_with_replacement(facs, mg):
                    s = sum(w[f] for f in pc) + sum(w[f] for f in gc) + wg
                    if mp + mg <= nf and s <= wmax + eps:
                        mons.append(("m", (pc, gc)))
                        wts.append(s)
        self.mons, self.weights = mons, wts

    def degree(self, i):
        kd, c = self.mons[i]
        return len(c[0]) + len(c[1]) if kd == "m" else len(c)

    def name(self, i):
        def body(comb):
            parts = [("G" if a else "") + (f"u{b}" if b else "u") for a, b in comb]
            return "*".join(parts) if parts else "1"
        kd, c = self.mons[i]
        if kd == "p":
            return body(c)
        if kd == "g":
            return f"G({body(c)})"
        return f"{body(c[0])}*G({body(c[1])})"

    def values(self, u, scale=None, pad=PAD):
        """[nb, ..., n] on the solver's modes; products on a grid pad times finer (exact for band-limited u)."""
        n = u.shape[-1]
        npad = pad * n
        k, kp = e81.wavenumbers(n), e81.wavenumbers(npad)
        uh = torch.fft.rfft(u) * e81.mask_of(n)
        gp = e81.g_symbol(self.alpha, kp)
        sig, k0 = scale if scale is not None else (1.0, 1.0)
        msk = e81.mask_of(n)
        cache = {}

        def fac(a, b):
            if (a, b) not in cache:
                s = (1j * k) ** b
                if a:
                    s = s * e81.g_symbol(self.alpha, k)
                cache[(a, b)] = e81.to_pad(s * uh, n, npad) / (sig * k0 ** b)
            return cache[(a, b)]

        def prod(comb):
            f = torch.ones(u.shape[:-1] + (npad,), dtype=u.dtype)
            for a, b in comb:
                f = f * fac(a, b)
            return f

        def gof(f):
            return torch.fft.irfft(gp * torch.fft.rfft(f), n=npad)

        out = []
        for kd, c in self.mons:
            f = prod(c) if kd == "p" else (gof(prod(c)) if kd == "g" else prod(c[0]) * gof(prod(c[1])))
            out.append(torch.fft.irfft(torch.fft.rfft(f)[..., :n // 2 + 1] * (n / npad) * msk, n=n))
        return torch.stack(out, 0)


def gop(f, n, alpha):
    """G f on the band."""
    return torch.fft.irfft(e81.g_symbol(alpha, e81.wavenumbers(n)) * torch.fft.rfft(f) * e81.mask_of(n), n=n)


def data_scale(U, n):
    J1 = e88.deriv(U, n)
    return float(U.std()), float(((J1 ** 2).mean() / ((U - U.mean()) ** 2).mean()).sqrt())


def per_level(N, D, V, weights, tol=TOL_REF):
    """Lowest eigenvalue pairs per weight level (A81's reduction per level): {w: [lam0, lam1]} and the number of levels
    whose lowest is below tol."""
    w = np.round(np.asarray(weights), 6)
    out, cnt = {}, 0
    for wv in sorted(set(w)):
        idx = np.where(w == wv)[0]
        T, r = e81.reduce_basis(V[idx])
        if r == 0:
            continue
        lam, _ = e46.gsolve(T.T @ N[np.ix_(idx, idx)] @ T, T.T @ D[np.ix_(idx, idx)] @ T)
        out[f"{wv:g}"] = lam[:2].tolist()
        cnt += int(lam[0] < tol)
    return out, cnt


def multipliers(pde, seed, setup):
    """exp88's adjoint-transport pencil in MixKlass; the cosymmetry reference per level; graded readout."""
    spec = e81.PDES[pde]
    n = spec["n"]
    klass = MixKlass(pde, setup["nf"], setup["wmult"])
    nb = len(klass.mons)
    u0 = e81.initial(pde, n, NTR, np.random.default_rng(1000 + seed)).numpy()               # zero mean
    sol = e81.Solver(pde, n)
    u = sol.solve(torch.tensor(u0), NT, spec["dt"], spec["nsub"])
    starts = list(range(0, NT - HOR, EVERY))
    U0 = torch.cat([u[:, j] for j in starts])
    scale = data_scale(U0, n)

    def fmap(v):
        return sol.solve(v, HOR + 1, spec["dt"], spec["nsub"])[:, -1]

    A, L0 = [], []
    for a in range(0, len(U0), 16):
        x0 = U0[a:a + 16]
        out, pull = vjp(fmap, x0)
        lk = klass.values(out.detach(), scale)
        l0 = klass.values(x0, scale)
        A.append(torch.stack([pull(lk[i])[0] - l0[i] for i in range(nb)]).reshape(nb, -1))
        L0.append(l0.reshape(nb, -1))
    A, L0 = torch.cat(A, 1).numpy(), torch.cat(L0, 1).numpy()
    T, ranks = e88.level_reduction(L0, klass.weights)
    Ar, Lr = T.T @ A, T.T @ L0
    N, D = Ar @ Ar.T, Lr @ Lr.T
    lam, V = C.solve(N, D)
    k, ratio = C.own_count(lam, cap=min(16, len(lam) - 1))
    r, W, inv = C.grade_readout(V[:, :k], ranks, D)
    coefs = [T @ W[:, j] for j in range(k)]
    # reference: cosymmetries of the equation on A81's generic fields, per weight level and over the class
    ug = e81.generic_fields(n, 96, scale[0], scale[1], 7700 + seed)
    Kf = lambda v: e81.rhs_exact(pde, v)
    vals, dvals = jvp(lambda v: klass.values(v, scale), (ug,), (Kf(ug),))
    _, pullK = vjp(Kf, ug)
    At = torch.stack([pullK(vals[i])[0] for i in range(nb)]).reshape(nb, -1).numpy()
    Bt = dvals.reshape(nb, -1).numpy()
    Vg = vals.reshape(nb, -1).numpy()
    Rt = At + Bt
    Nref, Dref = Rt @ Rt.T, At @ At.T + Bt @ Bt.T + Vg @ Vg.T
    levels, kt = per_level(Nref, Dref, Vg, klass.weights)
    # reference span: the lowest per level (one null direction per level, as the levels show)
    w = np.round(np.asarray(klass.weights), 6)
    truth_coefs = []
    for wv in sorted(set(w)):
        idx = np.where(w == wv)[0]
        Tl, rl = e81.reduce_basis(Vg[idx])
        if rl == 0:
            continue
        ll, Cl = e46.gsolve(Tl.T @ Nref[np.ix_(idx, idx)] @ Tl, Tl.T @ Dref[np.ix_(idx, idx)] @ Tl)
        for m in range(int(np.sum(ll < TOL_REF))):
            c = np.zeros(nb)
            c[idx] = Tl @ Cl[:, m]
            truth_coefs.append(c)
    return dict(klass=klass, scale=scale, coefs=coefs, weights_read=r, inv=inv, lam=lam, k=k, ratio=ratio,
                ref_levels=levels, ref_count=kt, truth_coefs=truth_coefs, N=N, D=D, V=V, T=T, ranks=ranks, sol=sol,
                u=u, starts=starts)


def sym_pencil(pde, seed, refine, klass, K=8, every=4, mu=1.0, n_train=12, n_eval=6, n_generic=96):
    """A81's transport pencil (exp81_nonlocal_jets.run) in another class: N, D, the reference Nc, Dc, values."""
    spec = dict(e81.PDES[pde])
    spec["nsub"] *= refine
    n = spec["n"]
    sol = e81.Solver(pde, n, e81.NU)
    grid = (spec["nt"], spec["dt"], spec["nsub"])
    ut = sol.solve(e81.initial(pde, n, n_train, np.random.default_rng(4600 + seed)), *grid)
    ue = sol.solve(e81.initial(pde, n, n_eval, np.random.default_rng(5600 + seed)), *grid)
    scale = data_scale(ut, n)
    nb = len(klass.mons)
    Mt = klass.values(ut, scale).reshape(nb, -1).numpy()
    Me = klass.values(ue, scale).reshape(nb, -1).numpy()
    N, DA, G0, trBB = np.zeros((nb, nb)), np.zeros((nb, nb)), np.zeros((nb, nb)), 0.0
    for r in range(n_train):
        Qall = klass.values(ut[r], scale)
        for j in range(0, spec["nt"] - K, every):
            dl = sol.transport(ut[r, j][None], Qall[:, j][None], K, spec["dt"], spec["nsub"])[0]
            A = (dl - Qall[:, j][None]).permute(1, 0, 2).reshape(nb, -1).numpy()
            B = (Qall[:, j + 1:j + 1 + K] - Qall[:, j][:, None]).reshape(nb, -1).numpy()
            Q0 = Qall[:, j].numpy()
            R = A - B
            N += R @ R.T
            DA += A @ A.T + B @ B.T
            G0 += K * Q0 @ Q0.T
            trBB += float((B ** 2).sum())
    D = DA + mu * (trBB / np.trace(G0)) * G0
    ug = e81.generic_fields(n, n_generic, scale[0], scale[1], 7700 + seed)
    Nc, Dc = e81.commutator_pencil(lambda v: e81.rhs_exact(pde, v), klass, scale, ug)
    return dict(N=N, D=D, Nc=Nc, Dc=Dc, Mt=Mt, Me=Me, ue=ue.reshape(-1, n), scale=scale)


def symmetries(pde, seed, setup):
    klass = MixKlass(pde, setup["nf"], setup["wsym"])
    nb = len(klass.mons)
    b, f = sym_pencil(pde, seed, 1, klass), sym_pencil(pde, seed, 4, klass)
    T, _ = e81.reduce_basis(f["Mt"])
    lam_b, _ = e46.gsolve(T.T @ b["N"] @ T, T.T @ b["D"] @ T)
    lam_f, Cv = e46.gsolve(T.T @ f["N"] @ T, T.T @ f["D"] @ T)
    rstar = e88.refinement_count(lam_b[:8], lam_f[:8])
    lev_b, _ = per_level(b["N"], b["D"], b["Mt"], klass.weights)
    lev_f, _ = per_level(f["N"], f["D"], f["Mt"], klass.weights)
    lev_ref, kt = per_level(f["Nc"], f["Dc"], f["Mt"], klass.weights)
    top = f"{setup['wsym']:g}"
    a = e81.analyse(f["N"], f["D"], f["Mt"], f["Me"], np.arange(nb), f["Nc"], f["Dc"], TOL_REF, rank=setup["rank"])
    held = klass.values(f["ue"], f["scale"])
    S = torch.tensor(T @ Cv[:, :rstar])
    Q = torch.einsum("im,i...->m...", S, held).reshape(rstar, -1).numpy()
    return dict(klass=klass, n_monomials=nb, reduced=int(T.shape[1]), lam_base=lam_b[:8].tolist(),
                lam_fine=lam_f[:8].tolist(), classes=[e81.classify(x, y) for x, y in zip(lam_b[:8], lam_f[:8])],
                rstar=rstar, levels_base=lev_b, levels_fine=lev_f, levels_ref=lev_ref, ref_count=kt,
                top_class=e81.classify(lev_b[top][0], lev_f[top][0]), missing=a.get("missing"),
                lam_ref=a["lam_ref"], Q=Q, states=f["ue"])


def fifth_density(m, seed, coef, pde):
    """I(u) = sum_d <Lambda_d(u), u> / (d + 1) of the weight-4 multiplier; its drift over spread on the multiplier data
    (windows of HOR at the starts) at base and refined resolution; the same for its local part alone (the monomials
    without G of a product); its rate along the equation (scoring)."""
    klass, scale = m["klass"], m["scale"]
    spec = e81.PDES[pde]
    n = spec["n"]
    deg = np.array([klass.degree(i) for i in range(len(klass.mons))])
    wts = (coef / (deg + 1.0))

    def functional(us, cw):
        v = klass.values(us, scale)                                        # [nb, S, n]
        return (torch.einsum("i,isn->sn", torch.tensor(cw), v) * us).sum(-1).numpy() * (2 * np.pi / n)

    local = np.array([kd == "p" for kd, _ in klass.mons], dtype=float)

    def quotient(I):
        d = np.concatenate([(I[:, s + 1:s + HOR + 1] - I[:, s:s + 1]).ravel() for s in m["starts"]])
        base = np.concatenate([I[:, s] for s in m["starts"]])
        return float((d ** 2).sum() / ((base - base.mean()) ** 2).sum())

    out = {}
    u0 = e81.initial(pde, n, NTR, np.random.default_rng(1000 + seed))
    for tag, refine in (("base", 1), ("fine", 4)):
        u = e81.Solver(pde, n).solve(u0, NT, spec["dt"], spec["nsub"] * refine).reshape(-1, n)  # [B NT, n]
        out[tag] = quotient(functional(u, wts).reshape(NTR, NT))
        if tag == "base":
            out["local_part"] = quotient(functional(u, wts * local).reshape(NTR, NT))
    out["class"] = e87.refine_class(out["base"], out["fine"])
    rs = e81.generic_fields(n, 64, scale[0], scale[1], 9700 + seed)
    lam_u = torch.einsum("i,isn->sn", torch.tensor(coef), klass.values(rs, scale))
    Ku = e81.rhs_exact(pde, rs)
    num = (lam_u * Ku).sum(-1).abs().max()
    out["rate"] = float(num / ((lam_u ** 2).sum(-1).sqrt() * (Ku ** 2).sum(-1).sqrt()).max())
    out["degrees"] = sorted(set(int(x) for x in deg[np.abs(coef) > 1e-8 * np.abs(coef).max()]))
    return out


def pair(m, Q, states, alpha, n, wtop):
    """Shares of D_x Lambda in span(Q) for the multipliers whose image weight stays <= wtop; the weight-1 operator."""
    held = m["klass"].values(states, m["scale"])
    flds = [(float(m["weights_read"][j]), torch.einsum("i,i...->...", torch.tensor(c), held))
            for j, c in enumerate(m["coefs"])]
    shares = []
    for R, fld in flds:
        if R + 1 > wtop + 1e-6:
            shares.append(dict(weight=R, share=None, note="image above the symmetry class's weight"))
            continue
        g = e88.deriv(fld, n)
        if float(g.norm()) <= e88.CASIMIR * max(float(fld.norm()), 1e-300):
            shares.append(dict(weight=R, share=None, note="Casimir (D_x Lambda = 0)"))
            continue
        shares.append(dict(weight=R, share=e88.share_in(Q, g.reshape(-1).numpy())))
    Gu = gop(states, n, alpha)
    images = []
    for R, fld in flds:
        if R + 1 <= wtop + 1e-6:
            dl = e88.deriv(fld, n)
            cols = [dl, gop(dl, n, alpha), e88.mul(states, fld, n), e88.mul(Gu, fld, n)]
            images.append(torch.stack([c_.reshape(-1) for c_ in cols], 1).numpy())
    if not any(sh["share"] is not None for sh in shares):
        return shares, None
    lb, best = e88.operator_pencil(images, Q)
    return shares, dict(ops=["D_x", "G D_x", "u", "G u"], lam=lb[:3].tolist(), operator=best.tolist(),
                        n_multipliers=len(images))


def run(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    setup = SETUP[args.pde]
    n = e81.PDES[args.pde]["n"]
    alpha = e81.PDES[args.pde]["alpha"]
    m = multipliers(args.pde, args.seed, setup)
    kl = m["klass"]
    held_m = None
    res = dict(pde=args.pde, seed=args.seed, setup=setup, mult=dict(
        n_monomials=len(kl.mons), reduced=int(m["T"].shape[1]), lam=m["lam"][:12].tolist(), own_count=m["k"],
        ratio=m["ratio"], weights_read=[float(x) for x in m["weights_read"]], ref_count=m["ref_count"],
        ref_levels=m["ref_levels"]))
    graded = []
    for j, c in enumerate(m["coefs"]):
        top = np.argsort(-np.abs(c))[:6]
        cn = c / c[top[0]]
        graded.append(dict(weight=float(m["weights_read"][j]), invariance=float(m["inv"][j]),
                           helmholtz=e88.helmholtz(c, kl, m["scale"], m["u"].reshape(-1, n)[::7], n, args.seed),
                           multiplier=" ".join(f"{cn[i]:+.6g} {kl.name(i)}" for i in sorted(top) if abs(cn[i]) > 1e-6)))
    res["mult"]["graded"] = graded
    if args.pde == "fkdv":
        sp_ = e88.sym_span(args.pde, args.seed, args.sym_runs)
        Q, states, wtop = sp_["Q"], sp_["states"], e81.wstar_of("fkdv")
        res["sym"] = dict(rstar=sp_["rstar"], classes=sp_["classes"][:6], lam_base=sp_["lam_base"],
                          lam_fine=sp_["lam_fine"], source="exp81 runs")
    else:
        s = symmetries(args.pde, args.seed, setup)
        Q, states, wtop = s["Q"], s["states"], setup["wsym"]
        res["sym"] = {k: v for k, v in s.items() if k not in ("klass", "Q", "states")}
    held_m = m["klass"].values(states, m["scale"])
    truth = (torch.einsum("im,i...->m...", torch.tensor(np.stack(m["truth_coefs"], 1)), held_m)
             .reshape(len(m["truth_coefs"]), -1).numpy() if m["truth_coefs"] else np.zeros((0, 1)))
    read = torch.einsum("im,i...->m...", torch.tensor(np.stack(m["coefs"], 1)), held_m).reshape(m["k"], -1).numpy()
    res["mult"]["missing_ref"] = (e46.missing(read, truth) if truth.shape[0] else 0.0)
    res["mult"]["truth_count"] = int(truth.shape[0])
    if res["sym"]["rstar"]:
        shares, op = pair(m, Q, states, alpha, n, wtop)
        res["pairing"] = dict(shares=shares, operator=op)
    if args.pde == "bo":
        j4 = [j for j, wv in enumerate(m["weights_read"]) if abs(wv - 4.0) < 0.25]
        if j4:
            res["fifth_density"] = fifth_density(m, args.seed, m["coefs"][j4[0]], args.pde)
    res["seconds"] = time.time() - t0
    mm = res["mult"]
    print(f"[D89 {args.pde}] seed {args.seed} ({res['seconds']:.0f} s): multiplier class {mm['n_monomials']} -> "
          f"{mm['reduced']}; lowest " + " ".join(f"{v:.1e}" for v in mm["lam"][:7]) + f"; own count {mm['own_count']} "
          f"at weights {[round(x, 2) for x in mm['weights_read']]}; reference {mm['ref_count']} (levels "
          + ", ".join(f"{k}: {v[0]:.1e}" for k, v in mm["ref_levels"].items()) + f"); missing {mm['missing_ref']:.1e}",
          flush=True)
    for g in graded:
        print(f"    weight {g['weight']:.2f} (Helmholtz {g['helmholtz']:.1e}): {g['multiplier']}", flush=True)
    sy = res["sym"]
    print(f"  symmetries: r* {sy['rstar']} (" + ", ".join(sy["classes"][:6]) + ")" +
          (f"; class {sy['n_monomials']} -> {sy['reduced']}; top level {sy['top_class']}; reference count "
           f"{sy['ref_count']}; missing {sy['missing']:.1e}" if "top_class" in sy else ""), flush=True)
    if "levels_fine" in sy:
        lev = [(k, sy["levels_base"][k][0], sy["levels_fine"][k][0], sy["levels_ref"].get(k, [np.nan])[0])
               for k in sy["levels_fine"]]
        print("    levels base/fine/ref: " + "; ".join(f"w{k} {a:.1e}/{b:.1e}/{c:.1e}" for k, a, b, c in lev),
              flush=True)
    if "pairing" in res:
        for s_ in res["pairing"]["shares"]:
            print(f"    weight {s_['weight']:.2f}: " + (f"share {s_['share']:.12f}" if s_["share"] is not None
                                                      else s_["note"]), flush=True)
        o = res["pairing"]["operator"]
        if o is not None:
            print(f"    operator: lowest {o['lam'][0]:.1e}, next {o['lam'][1]:.1e}: "
                  + " ".join(f"{b:+.3e} {nm}" for b, nm in zip(o["operator"], o["ops"])), flush=True)
    if "fifth_density" in res:
        fd = res["fifth_density"]
        print(f"  fifth density: drift/spread base {fd['base']:.1e}, refined {fd['fine']:.1e} ({fd['class']}); its "
              f"local part alone {fd['local_part']:.1e}; rate along the equation {fd['rate']:.1e}; degrees "
              f"{fd['degrees']}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        np.savez(os.path.splitext(args.out)[0] + ".npz", N=m["N"], D=m["D"], lam=m["lam"], V=m["V"], T=m["T"],
                 ranks=np.array(m["ranks"]))


THEORY = dict(bo=dict(mult=[0.0, 1.0, 2.0, 3.0, 4.0], rstar=4), fkdv=dict(mult=[0.0, 1.5, 3.0], rstar=2),
              bob=dict(mult=[0.0], rstar=2))
OP_OK = dict(bo=1e-4, fkdv=1e-6)
FIFTH_RATE, FIFTH_LOCAL = 1e-8, 1e-6


def summary(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    rows, missing = {}, []
    for pde in SETUP:
        for sd in seeds:
            f = os.path.join(args.runs, f"{pde}_s{sd}.json")
            if os.path.exists(f):
                rows[(pde, sd)] = json.load(open(f))
            else:
                missing.append(f"{pde}_s{sd}")

    def shares_ok(d, wanted):
        got = {round(x["weight"], 2): x for x in d["pairing"]["shares"]}
        ok = all(w in got and got[w]["share"] is not None and got[w]["share"] >= 1 - SHARE_OK for w in wanted)
        return ok and 0.0 in got and got[0.0]["share"] is None and got[0.0]["note"].startswith("Casimir")

    def mult_ok(d, pde):
        mm = d["mult"]
        return (mm["own_count"] == mm["ref_count"] == len(THEORY[pde]["mult"])
                and [round(x, 2) for x in mm["weights_read"]] == THEORY[pde]["mult"]
                and mm["missing_ref"] < MISS_OK and all(g["helmholtz"] < MISS_OK for g in mm["graded"]))

    def sym_ok(d, pde):
        sy = d["sym"]
        if pde == "bo":
            return sy["rstar"] == 4 and sy["top_class"] == "exact" and sy["missing"] < MISS_SYM
        if pde == "bob":
            cls = [e81.classify(sy["levels_base"][w][0], sy["levels_fine"][w][0]) for w in ("4", "5")]
            return sy["rstar"] == 2 and cls == ["approximate", "approximate"]
        return sy["rstar"] == 2

    def op_ok(d, pde):
        o = d["pairing"]["operator"]
        return (o is not None and abs(o["operator"][0] - 1.0) < 1e-12
                and max(abs(b) for b in o["operator"][1:]) < OP_OK[pde] and o["lam"][1] > NEXT_OK)

    def fifth_ok(d):
        fd = d.get("fifth_density")
        return (fd is not None and fd["class"] == "exact" and fd["fine"] <= e87.FLOOR_C and fd["rate"] < FIFTH_RATE
                and fd["local_part"] > FIFTH_LOCAL)

    def ref_ok(d, pde):
        ok = d["mult"]["ref_count"] == len(THEORY[pde]["mult"])
        if pde == "bo":
            lev = d["sym"]["levels_ref"]
            ok = ok and all(lev[w][0] < TOL_REF for w in ("2", "3", "4", "5"))
        return ok

    tests = {
        "DH0": ("references: one cosymmetry per level (bo 0-4, fkdv 0, 1.5, 3, bob 0); bo one symmetry per level 2-5",
                [("bo", ref_ok), ("fkdv", ref_ok), ("bob", ref_ok)]),
        "DH1": ("multipliers: own count = reference count = theory at the theory's weights; missing < 1e-6; Helmholtz "
                "< 1e-6", [("bo", mult_ok), ("fkdv", mult_ok), ("bob", mult_ok)]),
        "DH2": ("symmetries: bo r* 4 with w5 exact and missing < 0.05; bob r* 2 with w4, w5 approximate; fkdv r* 2",
                [("bo", sym_ok), ("bob", sym_ok), ("fkdv", sym_ok)]),
        "DH3": ("Noether shares >= 1 - 1e-9 (bo weights 1-4, fkdv 1.5, 3) and the constant a Casimir",
                [("bo", lambda d, p: shares_ok(d, (1.0, 2.0, 3.0, 4.0))),
                 ("fkdv", lambda d, p: shares_ok(d, (1.5, 3.0)))]),
        "DH4": ("weight-1 operator D_x: other coefficients < 1e-4 (bo), 1e-6 (fkdv); next eigenvalue > 1e-2",
                [("bo", op_ok), ("fkdv", op_ok)]),
        "DH5": ("bo's fifth density: exact by refinement (refined <= 1e-10), rate < 1e-8; its local part > 1e-6",
                [("bo", lambda d, p: fifth_ok(d))]),
    }
    V = {}
    for key, (text, parts) in tests.items():
        det, met = {}, True
        for pde, fn in parts:
            ok = [sd for sd in seeds if (pde, sd) in rows and fn(rows[(pde, sd)], pde)]
            det[pde] = f"{len(ok)}/{len(seeds)}"
            met = met and len(ok) == len(seeds)
        V[key] = dict(text=text, met=met, detail=det)
        print(f"{key}: {'MET' if met else 'NOT MET'} ({det}) -- {text}", flush=True)
    if missing:
        print("missing runs:", missing, flush=True)
    for (pde, sd), d in sorted(rows.items()):
        mm, sy = d["mult"], d["sym"]
        sh = [x["share"] for x in d.get("pairing", {}).get("shares", []) if x["share"] is not None]
        o = d.get("pairing", {}).get("operator")
        fd = d.get("fifth_density")
        print(f"  {pde} s{sd}: multipliers {mm['own_count']} (ref {mm['ref_count']}, weights "
              f"{[round(x, 2) for x in mm['weights_read']]}, missing {mm['missing_ref']:.1e}, Helmholtz "
              f"{max(g['helmholtz'] for g in mm['graded']):.1e}); r* {sy['rstar']}"
              + (f"; shares 1 - {max(abs(1 - v) for v in sh):.1e}" if sh else "")
              + (f"; D_x others {max(abs(b) for b in o['operator'][1:]):.1e}" if o else "")
              + (f"; fifth {fd['base']:.1e} -> {fd['fine']:.1e}, local {fd['local_part']:.1e}, rate {fd['rate']:.1e}"
                 if fd else ""), flush=True)
    if args.out:
        with open(args.out + ".json", "w") as fh:
            json.dump(dict(verdicts=V, missing=missing, seeds=seeds), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--pde", required=True, choices=list(SETUP))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sym-runs", default=None, help="exp81 runs (fkdv: base and _fine json, _fine npz)")
    p.add_argument("--out", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
