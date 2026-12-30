"""Experiment 86 -- neural baselines for conserved functionals on the conservation pencil's data (exp73, exp85).

Methods (neural_cons.py): ConservNet, ConCerNet, COMET, FINDE, neural deflation, each on the 64 evaluation trajectories
of exp73 with corrupt.py's noise (the draws the pencil read; data seed 1000 + seed), trajectories 1-56 for training and
57-64 for validation. Fields are standardised by the training data's mean and standard deviation. Encoders: COMET and
FINDE their published PDE networks; ConservNet and deflation (published for ODEs and lattices) and ConCerNet (ODEs, and
the heat equation through an autoencoder) the common DensityNet, or with --encoder mlp their published MLPs. u_t
(COMET, FINDE, deflation): fourth-order central differences of the data (--ut fd, equation-free, as exp73's dt
baseline) or the equation's u_t of the clean snapshots (--ut equation, an oracle); these methods train and validate on
the interior snapshots 3..Nt-2 (the one-sided stencils at the ends are inaccurate and correlate the noise of inputs and
targets). --input lowpass gives every method the pencil's low-passed snapshots (conslaw.noise_lowpass, factor 10; its
cut sees all 64 trajectories, as the pencil's does).

Counts. COMET and FINDE: trained for K = 0, 1, ..., kmax quantities (the published route: the loss rises once K
exceeds the number of laws); count = K - 1 at the first K whose validation loss exceeds TAU = 10 times the lowest loss
at smaller K; no such K: count = kmax, censored. Deflation: H_1, H_2, ... in turn; count = k - 1 at the first H_k whose
validation loss exceeds 1 / (TAU N) (a random gradient direction gives 1 / N); none: kmax, censored. The sweeps stop at
the jump or at a non-finite loss (the run is then marked failed); kmax = k_true + 1 (one past the truth decides right
or wrong: a censored count is wrong whatever lies beyond; k_true bounds the compute and enters no decision).
ConservNet (one quantity) and ConCerNet (K = 1 as published, or --concernet-k ktrue) do not count.
Whether a rule can fire on the data is decided before training from oracle quantities that do not depend on the method
(rule_flags; stored per run): with u_t error eps relative to the equation's u_t of the clean snapshots, a validation
loss ratio cannot exceed (1 + eps^2) / eps^2, so the sweep rule needs that ceiling above MARGIN x TAU = 30; deflation
needs the true laws' own deflation losses with the data's u_t (taken in turn from the smallest, means over 128
training states with the loss's projection denominators) below 1 / (MARGIN TAU N).
Convergence: a training is flagged unconverged when the best validation loss in its last fifth is more than 10% below
the best before it.

Scoring (clean held-out data of data seed 1000 + seed + 50000: 512 trajectories; the gradients at 8 snapshots of the
first 16, 128 states; 64 band-limited random states off the data's family, exp73.random_states):
  gradient identification -- at each state the learned quantities' gradients (autograd) and the class's true laws'
    gradients (central differences of exp73's class functionals in the grid values), each column normalised, span two
    subspaces of R^N: missing = k_true - sum of squared principal cosines (the gradient-space analogue of the
    pencil's missing), extra = rank - the same sum, rank = normalised singular values above 1e-3, laws = principal
    cosines^2 >= 0.99, law_share = each truth vector's share inside the learned span (one law per rank for KdV and BO,
    ranks stored); medians over states. It credits a law only as a functional of the field: a quantity equal to a
    function of the laws on the data's family but not off it is not credited.
  values -- kernel ridge (RBF on normal scores plus the linear kernel; bandwidth and penalty by 4-fold cross-validation)
    from the learned quantities to the laws, fitted on trajectory means of 7/8 of the 512 trajectories and applied to
    each of 4 snapshots of the other 1/8 (8 folds); laws_values = canonical correlations^2 >= 0.99 between predictions
    and laws over the 2048 states, values_missing = k_true minus their sum. Invertible smooth encodings of up to 7
    laws are credited (tests: tanh, exp, cube of the laws), a quantity that moves along trajectories is not.
  conservation -- cos = |grad q . u_t| / (|grad q| |u_t|) with the equation's u_t (scoring only; 0 for a conserved
    functional) at the family's states and at the random states (cos_off: a law is conserved off the family, an
    invariant of the family need not be); drift = within-trajectory over total variance along 64 held-out
    trajectories.
Count-0 runs score missing = k_true and no laws. Every run also scores its quantity network untrained at the selected
K (null_scores: a DensityNet's linear part is a multiple of the mass, and random local densities partly span low-order
laws). The pencil's own functionals are scored the same way (subcommand pencil, CPU only).

Run:  python exp86_neural.py run --method comet --pde kdv --noise 1e-2 --seed 102 --out-dir <dir>
      python exp86_neural.py grid --priority A --out-dir <dir>          (missing jobs of a priority, in order;
                                                                          D: COMET and FINDE at the long budget)
      python exp86_neural.py timing                                       (ms per step here; hours per priority)
      python exp86_neural.py pencil --seeds 102,103,104 --out results/conservation/neural_pencil_rows.json
      python exp86_neural.py summary --dirs <dir> --pencil results/conservation/neural_pencil_rows.json --out <stem>
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conslaw as C                                        # noqa: E402
import corrupt as cr                                       # noqa: E402
import exp31_polynomial_discovery as e31                   # noqa: E402
import exp73_conservation as e73                           # noqa: E402
import exp85_exact as e85                                  # noqa: E402
import neural_cons as NC                                   # noqa: E402

METHODS = ("conservnet", "concernet", "comet", "finde", "deflation")
PDES = ("kdv", "bo", "bbm", "burgers", "ks")
LEVELS = (0.0, 1e-3, 1e-2)
COUNT_PDES = ("bbm", "burgers", "ks")       # finite numbers of laws; KdV and BO are integrable (k_true is the class's)
TAU = 10.0
EVAL_OFFSET = 50000
N_EVAL, N_DRIFT, N_GRAD_TRAJ, EVAL_SNAPS, VAL_SNAPS, N_OFF = 512, 64, 16, 8, 4, 64
MARGIN = 3.0                    # a rule can fire when its data-set bound clears the threshold by this factor
RANK_TOL, LAW_SHARE = 1e-3, 0.99
EDGE = 2                        # snapshots dropped at each end for the methods that read u_t
FLOOR_STATES = 128
MC_WEAK = 10000                 # exp82's default draws (unused by the exact walk's p-values)
BUDGETS = {
    "full": dict(conservnet=100000, concernet=1000, comet=4000, finde=4000, deflation=2000),
    "long": dict(conservnet=100000, concernet=1000, comet=40000, finde=30000, deflation=2000),
    "dev": dict(conservnet=3000, concernet=30, comet=400, finde=400, deflation=300),
    "smoke": dict(conservnet=40, concernet=2, comet=4, finde=4, deflation=4),
}
CLASSES = {}


def get_class(pde):
    if pde not in CLASSES:
        ns = SimpleNamespace(weight=None, rmax=None, degree=None, order=None)
        CLASSES[pde] = e73.make_class(pde, e73.SETUPS[pde], ns)
    return CLASSES[pde]


def tag_of(a):
    t = [a.method]
    if a.method in ("conservnet", "concernet", "deflation") and a.encoder != "density":
        t.append(a.encoder)
    if a.method in ("comet", "finde", "deflation") and a.ut != "fd":
        t.append("ut-" + a.ut)
    if a.input != "raw":
        t.append(a.input)
    if a.method == "concernet" and a.concernet_k != "1":
        t.append("K" + a.concernet_k)
    if a.budget != "full":
        t.append(a.budget)
    return "-".join(t)


def out_path(a):
    return os.path.join(a.out_dir, f"{tag_of(a)}_{a.pde}_n{a.noise:g}_s{a.seed}.json")


def write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------
# held-out scoring set

def basis_grads(cls, U, h_rel=1e-4, chunk=16):
    """[S, p, N]: d I_i / d u_j by central differences of the class functionals, U [S, N]."""
    S, N = U.shape
    h = h_rel * float(U.std())
    E = np.eye(N) * h
    out = np.empty((S, len(cls.basis), N))
    for a in range(0, S, chunk):
        Ub = U[a:a + chunk]
        c = len(Ub)
        Ip = cls.functionals((Ub[:, None, :] + E[None]).reshape(-1, N))
        Im = cls.functionals((Ub[:, None, :] - E[None]).reshape(-1, N))
        out[a:a + c] = ((Ip - Im) / (2 * h)).reshape(-1, c, N).transpose(1, 0, 2)
    return out


def eval_set(pde, seed, cache):
    """Held-out clean data of data seed 1000 + seed + EVAL_OFFSET: the first N_DRIFT trajectories whole (drift), their
    first N_GRAD_TRAJ at EVAL_SNAPS snapshots (gradient states, with the class's basis gradients and the equation's
    u_t),
    all N_EVAL trajectories at VAL_SNAPS snapshots (values, with the class functionals), and N_OFF random states off
    the family with the same as the gradient states."""
    f = os.path.join(cache, f"eval_v2_{pde}_s{seed}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    st = e73.SETUPS[pde]
    cls = get_class(pde)
    ds = 1000 + seed + EVAL_OFFSET
    traj = e73.evaluation_data(pde, st, N_EVAL, ds)
    Nt = traj.shape[2]
    snaps = np.linspace(0, Nt - 1, EVAL_SNAPS).round().astype(int)
    vsnaps = np.linspace(0, Nt - 1, VAL_SNAPS).round().astype(int)
    U = np.concatenate([traj[:N_GRAD_TRAJ, :, j] for j in snaps])
    Uv = np.moveaxis(traj[:, :, vsnaps], 2, 1)
    R = e73.random_states(N_OFF, st["Nx"], st["L"], np.random.default_rng(ds))
    ranks = [int(cls.ranks[int(np.argmax(np.abs(cls.Vt[:, j])))]) if cls.ranks is not None else -1
             for j in range(cls.Vt.shape[1])]
    out = dict(traj=traj[:N_DRIFT], I=cls.functionals(np.moveaxis(traj[:N_DRIFT], 2, 1)), Uv=Uv,
               Iv=cls.functionals(Uv), U=U, G=basis_grads(cls, U), ut=e73.equation_ut(pde, U, st), R=R,
               G_off=basis_grads(cls, R), ut_off=e73.equation_ut(pde, R, st), Vt=cls.Vt, ranks=np.array(ranks))
    os.makedirs(cache, exist_ok=True)
    tmp = f"{f[:-4]}.{os.getpid()}.tmp.npz"                  # per process: parallel streams may build the same set
    np.savez(tmp, **out)
    os.replace(tmp, f)
    return out


def cos_to(Gq, ut):
    """|g . u_t| / (|g| |u_t|) for every state and quantity; Gq [S, N, K]."""
    num = np.abs(np.einsum("snk,sn->sk", Gq, ut))
    return num / (np.linalg.norm(Gq, axis=1) * np.linalg.norm(ut, axis=1)[:, None] + 1e-300)


def drift_ratio(Q):
    """Q [n_traj, Nt, K] -> within-trajectory over total variance per quantity."""
    return Q.var(1).mean(0) / (Q.reshape(-1, Q.shape[-1]).var(0) + 1e-300)


def unit_cols(G):
    return G / (np.linalg.norm(G, axis=0, keepdims=True) + 1e-300)


def span_metrics(Gq, Gt):
    """Subspaces of the normalised gradient columns per state; laws = principal cosines^2 >= LAW_SHARE (basis-free).
    law_share: the share of each truth vector inside the learned span (meaningful where the truth basis is one law
    per rank: KdV, BO)."""
    S, N, kt = Gt.shape
    miss, extra, rank, laws, share = [], [], [], [], []
    for s in range(S):
        Ut = np.linalg.svd(unit_cols(Gt[s]), full_matrices=False)[0]
        u, sv, _ = np.linalg.svd(unit_cols(Gq[s]), full_matrices=False)
        r = int(np.sum(sv > RANK_TOL * sv[0])) if sv[0] > 0 else 0
        Uq = u[:, :r]
        c2 = np.linalg.svd(Uq.T @ Ut, compute_uv=False) ** 2 if r else np.zeros(0)
        miss.append(kt - float(c2.sum()))
        extra.append(r - float(c2.sum()))
        rank.append(r)
        laws.append(int(np.sum(c2 >= LAW_SHARE)))
        share.append(((Uq.T @ unit_cols(Gt[s])) ** 2).sum(0))
    return dict(missing=float(np.median(miss)), extra=float(np.median(extra)), rank=float(np.median(rank)),
                laws=float(np.median(laws)), law_share=np.median(np.array(share), 0).tolist())


def normal_scores(train, test):
    """Per column: training values -> normal quantiles of their mid-ranks; test values through the training ECDF."""
    n = len(train)
    tr, te = np.empty_like(train), np.empty_like(test)
    for c in range(train.shape[1]):
        tr[:, c] = ndtri(rankdata(train[:, c]) / (n + 1))
        srt = np.sort(train[:, c])
        lo, hi = np.searchsorted(srt, test[:, c], "left"), np.searchsorted(srt, test[:, c], "right")
        te[:, c] = ndtri(np.clip((lo + hi) / 2 + 0.5, 0.5, n + 0.5) / (n + 1))
    return tr, te


def kern(A, B, h):
    """RBF on the normal scores (bandwidth h sqrt(dim)) plus the linear kernel of the standardised values."""
    d = A[0].shape[1]
    return np.exp(-((A[0][:, None, :] - B[0][None, :, :]) ** 2).sum(-1) / (2 * h * h * d)) + A[1] @ B[1].T / d


def krr_cv(Xtr, Ytr, Xte, hs=(0.25, 0.5, 1.0, 2.0), alphas=np.logspace(-8, 1, 19), inner=4):
    """Kernel ridge with bandwidth and penalty chosen by `inner`-fold cross-validation over the training rows."""
    mu = Ytr.mean(0)
    Yc = Ytr - mu
    n = len(Yc)
    fold = np.arange(n) % inner
    err = np.zeros((len(hs), len(alphas)))
    for i, h in enumerate(hs):
        for f in range(inner):
            tr, te = (Xtr[0][fold != f], Xtr[1][fold != f]), (Xtr[0][fold == f], Xtr[1][fold == f])
            w, V = np.linalg.eigh(kern(tr, tr, h))
            w = np.clip(w, 0, None)
            VY = V.T @ Yc[fold != f]
            Kte = kern(te, tr, h)
            for j, al in enumerate(alphas):
                err[i, j] += ((Kte @ (V @ (VY / (w + al)[:, None])) - Yc[fold == f]) ** 2).sum()
    i, j = np.unravel_index(np.argmin(err), err.shape)
    coef = np.linalg.solve(kern(Xtr, Xtr, hs[i]) + alphas[j] * np.eye(n), Yc)
    return kern(Xte, Xtr, hs[i]) @ coef + mu


def value_recovery(Qs, Ts, folds=8):
    """Qs [n_traj, snaps, K] learned values and Ts [n_traj, snaps, kt] the laws' values at the same states. Kernel
    ridge from the learned quantities to the laws, fitted on trajectory means and applied to every state of the held-out
    fold (8 folds of trajectories): a quantity that moves along a trajectory moves its predictions. Returns (laws
    credited: canonical correlations^2 >= LAW_SHARE between predictions and laws over the states, k_true minus their
    sum, the correlations)."""
    n, m, kt = Ts.shape
    K = Qs.shape[2]
    Tm, Qm = Ts.mean(1), Qs.mean(1)
    mu_t, sd_t = Tm.mean(0), Tm.std(0) + 1e-300
    pred = np.zeros_like(Ts)
    for f in range(folds):
        te = np.arange(n) % folds == f
        Qte = Qs[te].reshape(-1, K)
        a, b = normal_scores(Qm[~te], Qte)
        mq, sq = Qm[~te].mean(0), Qm[~te].std(0) + 1e-12
        pred[te] = krr_cv((a, (Qm[~te] - mq) / sq), (Tm[~te] - mu_t) / sd_t, (b, (Qte - mq) / sq)).reshape(-1, m, kt)
    P, T = pred.reshape(-1, kt), ((Ts - mu_t) / sd_t).reshape(-1, kt)
    A = np.linalg.qr(T - T.mean(0))[0]
    u, sv, _ = np.linalg.svd(P - P.mean(0), full_matrices=False)
    r = int(np.sum(sv > 1e-9 * sv[0])) if sv[0] > 0 else 0
    rho = np.linalg.svd(A.T @ u[:, :r], compute_uv=False) if r else np.zeros(0)
    return int(np.sum(rho ** 2 >= LAW_SHARE)), float(kt - (rho ** 2).sum()), rho.tolist()


def score_arrays(Gq, Gq_off, Qtraj, Qv, ev):
    """Gq [S, N, K] at the family's states, Gq_off [S_off, N, K] at the random states, Qtraj [N_DRIFT, Nt, K] along
    the held-out trajectories, Qv [N_EVAL, VAL_SNAPS, K] at the values' states."""
    m = span_metrics(Gq, np.einsum("spn,pk->snk", ev["G"], ev["Vt"]))
    m["laws_values"], m["values_missing"], m["canonical"] = value_recovery(
        Qv, np.einsum("pnt,pk->ntk", ev["Iv"], ev["Vt"]))
    d = drift_ratio(Qtraj)
    m.update(cos=float(np.median(cos_to(Gq, ev["ut"]))), cos_off=float(np.median(cos_to(Gq_off, ev["ut_off"]))),
             drift=float(np.median(d)), drift_max=float(d.max()), K=int(Gq.shape[2]))
    return m


def zero_scores(kt):
    return dict(missing=float(kt), extra=0.0, rank=0.0, laws=0.0, law_share=[0.0] * kt, laws_values=0,
                values_missing=float(kt), K=0)


def input_grads(q, X):
    X = X.detach().requires_grad_(True)
    Q = q(X)
    return torch.stack([torch.autograd.grad(Q[:, i].sum(), X, retain_graph=True)[0] for i in range(Q.shape[1])], 2)


def score_model(q, mu, sd, ev, dev):
    """q: torch map of standardised fields [B, N] -> [B, K]."""
    def t(a):
        return torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)

    Gq = input_grads(q, t(ev["U"])).detach().cpu().double().numpy()
    Gq_off = input_grads(q, t(ev["R"])).detach().cpu().double().numpy()
    tr, Uv = ev["traj"], ev["Uv"]
    with torch.no_grad():
        Qt = NC.batched(q, t(np.moveaxis(tr, 2, 1).reshape(-1, tr.shape[1]))).cpu().double().numpy()
        Qv = NC.batched(q, t(Uv.reshape(-1, Uv.shape[2]))).cpu().double().numpy()
    return score_arrays(Gq, Gq_off, Qt.reshape(tr.shape[0], tr.shape[2], -1), Qv.reshape(Uv.shape[0], Uv.shape[1], -1),
                        ev)


def null_scores(a, K, N, mu, sd, ev, dev):
    """The method's quantity network untrained, with K quantities: what training adds."""
    torch.manual_seed(a.seed + 7919)
    if a.method == "comet":
        q = NC.CometNet(K).to(dev).quantities
    elif a.method == "finde":
        q = NC.DensityNet(K).to(dev)
    elif a.method == "deflation":
        q = NC.Stack([NC.encoder(a.encoder, N, 1, "deflation").to(dev) for _ in range(K)])
    else:
        q = NC.encoder(a.encoder, N, K, a.method).to(dev)
    return score_model(q, mu, sd, ev, dev)


# ---------------------------------------------------------------------------------------------------------------------
# counts, rule flags, convergence

def sweep_count(vals, kmax):
    """vals [(K, loss)] from K = 0: (count, detected)."""
    for i in range(1, len(vals)):
        if vals[i][1] > TAU * min(v for _, v in vals[:i]):
            return vals[i][0] - 1, True
    return kmax, False


def deflation_count(vals, kmax, N):
    """vals [(k, loss)] from k = 1: the leading H_k whose loss is below 1 / (TAU N) count."""
    for k, v in vals:
        if v > 1.0 / (TAU * N):
            return k - 1, True
    return kmax, False


def unconverged(curve, col=2):
    """The best validation loss in the last fifth more than 10% below the best before it."""
    v = [c[col] for c in curve]
    if len(v) < 2:
        return False
    cut = min(len(v) - 1, int(0.8 * len(v)))
    return bool(min(v[cut:]) < 0.9 * min(v[:cut]))


def rule_flags(cls, u, ut, ut_true, sl, ntr, seed, method):
    """Before training, from oracle quantities independent of the method (the equation's u_t of the clean snapshots,
    the class's true laws): whether the count rule can fire on these data. Sweep: the loss-ratio ceiling
    (1 + eps^2) / eps^2 must exceed MARGIN * TAU. Deflation: the true laws' own deflation losses with the data's u_t,
    taken in turn from the smallest (mean over FLOOR_STATES training states, the projection denominators of the
    loss with alpha = 1), must all stay below 1 / (MARGIN * TAU * N)."""
    a, b = ut[:ntr, sl], ut_true[:ntr, sl]
    eps = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    ceiling = float((1 + eps ** 2) / eps ** 2) if eps > 0 else float("inf")
    rng = np.random.default_rng([seed, 86])
    i = rng.integers(0, ntr, FLOOR_STATES)
    j = rng.integers(sl.start, sl.stop, FLOOR_STATES)
    X = np.moveaxis(u, 2, 1)[i, j]
    F = a.reshape(-1, a.shape[-1])[np.ravel_multi_index((i, j - sl.start), (ntr, sl.stop - sl.start))]
    Fh = F / np.linalg.norm(F, axis=1, keepdims=True)
    Vt = cls.Vt if cls.ranks is not None else canonical_basis(cls.Vt)
    Gh = unit_cols_batch(np.einsum("spn,pk->snk", basis_grads(cls, X), Vt))
    num = np.einsum("snk,sn->sk", Gh, Fh) ** 2
    order = np.argsort(num.mean(0))
    seq = []
    for r, k in enumerate(order):
        den = np.ones(len(Gh))
        if r:
            Q = np.linalg.qr(Gh[:, :, order[:r]])[0]
            p = Gh[:, :, k] - np.einsum("snr,sr->sn", Q, np.einsum("snr,sn->sr", Q, Gh[:, :, k]))
            den = (p ** 2).sum(1)                          # |P_perp g^|^(2 alpha), alpha = 1
        seq.append(float((num[:, k] / den).mean()))
    N = u.shape[1]
    floor = max(seq)
    fire = ceiling > MARGIN * TAU if method in ("comet", "finde") else floor < 1.0 / (MARGIN * TAU * N)
    return dict(ut_error=eps, loss_ceiling=ceiling, floors=seq, floor_max=floor, can_fire=bool(fire))


def canonical_basis(V, tol=1e-9):
    """The reduced row echelon basis of span(V) (columns): set by the subspace and the basis order, not by the
    eigensolver's round-off (an ungraded class's truth basis is an oracle null space)."""
    A = V.T.copy()
    r = 0
    for c in range(A.shape[1]):
        if r == A.shape[0]:
            break
        piv = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[piv, c]) < tol * np.abs(A).max():
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] /= A[r, c]
        others = np.arange(A.shape[0]) != r
        A[others] -= np.outer(A[others, c], A[r])
        r += 1
    return A[:r].T


def unit_cols_batch(G):
    return G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-300)


# ---------------------------------------------------------------------------------------------------------------------
# one run

def run(a):
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    out = out_path(a)
    logf = open(out.replace(".json", ".log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    dev = NC.device()
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    B = BUDGETS[a.budget]
    st = e73.SETUPS[a.pde]
    ds = 1000 + a.seed
    u_clean = e73.evaluation_data(a.pde, st, a.n, ds)
    _, u = cr.corrupt(u_clean, a.noise, 1, ds, cr.EVAL)
    cut = None
    if a.input == "lowpass" and a.noise:
        u, cut = C.noise_lowpass(u, 10.0)
    ntr = a.n - a.n_val
    mu, sd = float(u[:ntr].mean()), float(u[:ntr].std())
    n, N, Nt = u.shape
    X = torch.tensor(((u - mu) / sd).transpose(0, 2, 1).copy(), dtype=torch.float32, device=dev)
    ev = eval_set(a.pde, a.seed, a.cache)
    kt = int(ev["Vt"].shape[1])
    kmax = a.kmax if a.kmax is not None else kt + 1
    log(f"[exp86 {tag_of(a)}] {a.pde} noise {a.noise:g} seed {a.seed} (data seed {ds}); {ntr} + {a.n_val} "
        f"trajectories x {Nt} snapshots x {N}; k_true {kt}; device {dev}; budget {a.budget}")
    torch.manual_seed(a.seed)
    models, sweep, count, detected, info, curves, flags = {}, [], None, None, {}, {}, None
    failed = False
    if a.method in ("comet", "finde", "deflation"):
        ut_true = e73.equation_ut(a.pde, np.moveaxis(u_clean, 2, 1), st)
        if a.ut == "equation":
            ut = ut_true
        else:
            ts = np.tile(np.linspace(0, st["T"], Nt), (n, 1))
            ut = np.moveaxis(e31.time_derivative(u, ts, "central4"), 2, 1)
        sl = slice(EDGE, Nt - EDGE)
        flags = rule_flags(get_class(a.pde), u, ut, ut_true, sl, ntr, a.seed, a.method)
        log(f"  u_t error {flags['ut_error']:.3e}, loss ceiling {flags['loss_ceiling']:.3g}, true-law floor "
            f"{flags['floor_max']:.3e}; the count rule can fire: {flags['can_fire']}")
        sdt = float(ut[:ntr, sl].std())
        Y = torch.tensor(ut[:, sl] / sdt, dtype=torch.float32, device=dev)
        Xs = X[:, sl]
        Xtr, Xva = Xs[:ntr].reshape(-1, N), Xs[ntr:].reshape(-1, N)
        Ytr, Yva = Y[:ntr].reshape(-1, N), Y[ntr:].reshape(-1, N)
    if a.method == "conservnet":
        net = NC.encoder(a.encoder, N, 1, "conservnet").to(dev)
        info = NC.train_conservnet(net, X[:ntr], X[ntr:], B["conservnet"], a.seed, log=log)
        models[1] = net
        curves["1"] = info["curve"]
    elif a.method == "concernet":
        K = kt if a.concernet_k == "ktrue" else int(a.concernet_k)
        net = NC.encoder(a.encoder, N, K, "concernet").to(dev)
        info = NC.train_concernet(net, X[:ntr], X[ntr:], B["concernet"], a.seed, log=log)
        models[K] = net
        curves[str(K)] = info["curve"]
    elif a.method in ("comet", "finde"):
        train = NC.train_comet if a.method == "comet" else NC.train_finde
        for K in range(kmax + 1):
            net, val, curves[str(K)] = train(K, Xtr, Ytr, Xva, Yva, B[a.method], a.seed * 100 + K, log=log)
            log(f"  K {K}: validation loss {val:.4e}")
            if not np.isfinite(val):
                failed = True
                break
            sweep.append((K, val))
            if K:
                models[K] = net.quantities
            if sweep_count(sweep, kmax)[1]:
                break
        if not failed:
            count, detected = sweep_count(sweep, kmax)
    else:
        Ftr = torch.nn.functional.normalize(Ytr, dim=1)
        Fva = torch.nn.functional.normalize(Yva, dim=1)

        def make():
            return NC.encoder(a.encoder, N, 1, "deflation")

        nets = []
        for k in range(1, kmax + 1):
            net, val, curves[str(k)] = NC.train_deflation_one(make, nets, Xtr, Ftr, Xva, Fva, B["deflation"],
                                                              a.seed * 100 + k, log=log)
            if not np.isfinite(val):
                failed = True
                break
            nets.append(net)
            sweep.append((k, val))
            models[k] = NC.Stack(list(nets))
            if deflation_count(sweep, kmax, N)[1]:
                break
        if not failed:
            count, detected = deflation_count(sweep, kmax, N)
    train_s = time.time() - t0
    per_K = {}
    for K, q in models.items():
        per_K[str(K)] = m = score_model(q, mu, sd, ev, dev)
        log(f"  scored K {K}: missing {m['missing']:.3f}, extra {m['extra']:.3f}, rank {m['rank']:.0f}, laws "
            f"{m['laws']:.0f}/{kt} (values {m['laws_values']}), cos {m['cos']:.2e}, off the family "
            f"{m['cos_off']:.2e}, drift {m['drift']:.2e}")
    if failed:
        sel, scores = None, None
    elif a.method in ("comet", "finde", "deflation"):
        sel = count
        scores = per_K[str(count)] if count else zero_scores(kt)
    else:
        sel = max(models)
        scores = per_K[str(sel)]
    null = null_scores(a, sel if sel else 1, N, mu, sd, ev, dev)
    unconv = sorted(k for k, c in curves.items() if c and unconverged(c))
    res = dict(experiment="exp86", method=a.method, tag=tag_of(a), encoder=a.encoder, ut=a.ut, input=a.input,
               concernet_k=a.concernet_k, budget=a.budget, steps=B, kmax=kmax, pde=a.pde, noise=a.noise,
               seed=a.seed, data_seed=ds, n=a.n, n_val=a.n_val, k_true=kt, lowpass_k=cut, count=count,
               detected=detected, failed=failed, rule=flags, sweep=sweep, selected=sel, scores=scores, per_K=per_K,
               ranks_true=[int(r) for r in ev["ranks"]],
               null_scores=null, unconverged=unconv, n_trainings=len(curves),
               train_info={k: v for k, v in info.items() if k != "curve"}, curves=curves,
               device=str(dev) + (f" {torch.cuda.get_device_name(0)}" if dev.type == "cuda" else ""),
               train_seconds=train_s, seconds=time.time() - t0)
    write_json(out, res)
    log(f"  count {count} (detected {detected}{', FAILED: non-finite loss' if failed else ''}), k_true {kt}; "
        f"unconverged trainings {unconv}; {res['seconds']:.0f} s; saved {out}")
    logf.close()


# ---------------------------------------------------------------------------------------------------------------------
# job lists

def jobs(priority, seeds, budget="full"):
    """Command-line tails of a priority, seed-major so that every cell fills early. Priority D (the budget check)
    runs COMET and FINDE at the long budget, or at a test budget when one is given."""
    J = []
    if priority in ("A", "B"):
        levels = ("0", "1e-2") if priority == "A" else ("1e-3",)
        for s in seeds:
            for nz in levels:
                for pde in PDES:
                    for m in METHODS:
                        J.append(["--method", m, "--pde", pde, "--noise", nz, "--seed", str(s)])
    elif priority == "C":
        for s in seeds:
            for nz in ("0", "1e-2"):
                for pde in PDES:
                    base = ["--pde", pde, "--noise", nz, "--seed", str(s)]
                    J += [["--method", m, "--ut", "equation"] + base for m in ("comet", "finde", "deflation")]
                    J += [["--method", m, "--encoder", "mlp"] + base for m in ("conservnet", "concernet", "deflation")]
                    J.append(["--method", "concernet", "--concernet-k", "ktrue"] + base)
                    if nz != "0":
                        J += [["--method", m, "--input", "lowpass"] + base for m in METHODS]
    elif priority == "D":
        for s in seeds:
            for pde in ("kdv", "bbm", "burgers"):
                for m in ("comet", "finde"):
                    J.append(["--method", m, "--pde", pde, "--noise", "0", "--seed", str(s), "--budget",
                              "long" if budget == "full" else budget])
    return J


def grid(a):
    ap = parser()
    todo = []
    for tail in jobs(a.priority, [int(s) for s in a.seeds.split(",")], a.budget):
        tail = tail + ["--out-dir", a.out_dir, "--cache", a.cache]
        if "--budget" not in tail:
            tail += ["--budget", a.budget]
        r = ap.parse_args(["run"] + tail)
        if r.pde in a.pdes.split(",") and r.method in a.methods.split(",") and not os.path.exists(out_path(r)):
            todo.append((tail, out_path(r)))
    print(f"priority {a.priority}: {len(todo)} runs to do", flush=True)
    for i, (tail, path) in enumerate(todo):
        t0 = time.time()
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "run"] + tail, capture_output=True,
                           text=True)
        last = [l for l in r.stdout.splitlines() if l.strip()][-1:]
        print(f"[{i + 1}/{len(todo)}] {' '.join(tail[:8])}: exit {r.returncode}, {time.time() - t0:.0f} s | "
              f"{' '.join(last)[-160:]}", flush=True)
        if r.returncode:
            print("\n".join(r.stderr.splitlines()[-15:]), flush=True)
            with open(path.replace(".json", ".log"), "a") as f:
                f.write("\n--- stderr ---\n" + r.stderr)


# ---------------------------------------------------------------------------------------------------------------------
# timing

def step_ms(fn, reps):
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1000


def timing(a):
    """Milliseconds per training step of every method at its full size on this device, and the implied hours of the
    priorities (sweeps to k_true + 1: an upper bound; early jumps shorten COMET, FINDE and deflation)."""
    dev = NC.device()
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    N, B = 128, BUDGETS["full"]
    ktrue = dict(kdv=7, bo=4, bbm=3, burgers=1, ks=1)
    g = torch.Generator(device=dev).manual_seed(0)
    ms = {}
    for kind in ("density", "mlp"):
        net = NC.encoder(kind, N, 1, "conservnet").to(dev)
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], 5e-5)
        x = torch.randn(128, N, device=dev)

        def f1():
            loss = NC.conservnet_loss(net, x, g, 1.0, 1.0, 1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ms["conservnet", kind] = step_ms(f1, a.reps)
        net2 = NC.encoder(kind, N, 1, "concernet").to(dev)
        opt2 = torch.optim.Adam(net2.parameters(), 1e-3)
        x2 = torch.randn(10, 128, N, device=dev)

        def f2():
            loss = NC.square_ratio(net2(x2.reshape(-1, N)).reshape(10, 128, -1))
            opt2.zero_grad()
            loss.backward()
            opt2.step()
        ms["concernet", kind] = step_ms(f2, a.reps)
        net3 = NC.encoder(kind, N, 1, "deflation").to(dev)
        opt3 = torch.optim.Adam(net3.parameters(), 1e-3)
        x3 = torch.randn(500, N, device=dev)
        f3h = torch.nn.functional.normalize(torch.randn(500, N, device=dev), dim=1)
        Q3 = torch.linalg.qr(torch.randn(500, N, 4, device=dev))[0]

        def f3():
            loss = NC.deflation_loss(net3, x3, f3h, Q3, 1.0, True)
            opt3.zero_grad()
            loss.backward()
            opt3.step()
        ms["deflation", kind] = step_ms(f3, a.reps)
    for K in (0, 1, 4):
        net = NC.CometNet(K).to(dev)
        opt = torch.optim.Adam(net.parameters(), 3e-4)
        x, y = torch.randn(32, N, device=dev), torch.randn(32, N, device=dev)

        def f4():
            l0, l1, r = NC.comet_losses(net, x, y, torch.randn(32, N, device=dev) * 0.1)
            loss = l0 + l1 + r
            opt.zero_grad()
            loss.backward()
            opt.step()
        ms["comet", K] = step_ms(f4, a.reps)
        net5 = NC.FindeNet(K).to(dev)
        opt5 = torch.optim.Adam(net5.parameters(), 1e-3)
        x5, y5 = torch.randn(200, N, device=dev), torch.randn(200, N, device=dev)

        def f5():
            loss = (y5 - net5(x5)).pow(2).mean()
            opt5.zero_grad()
            loss.backward()
            opt5.step()
        ms["finde", K] = step_ms(f5, a.reps)
    for k, v in ms.items():
        print(f"{k[0]:10s} {str(k[1]):8s} {v:8.1f} ms/step", flush=True)

    def sweep_s(m, kmax):                               # K = 0..kmax, ms linear in K from K = 1 to 4
        slope = (ms[m, 4] - ms[m, 1]) / 3
        return sum(ms[m, 0] if K == 0 else ms[m, 1] + slope * (K - 1) for K in range(kmax + 1)) * B[m] / 1000

    per_level = 0.0                                     # five equations, one seed, one noise level
    for pde, kt in ktrue.items():
        run_s = {"conservnet": ms["conservnet", "density"] * B["conservnet"] / 1000,
                 "concernet": ms["concernet", "density"] * B["concernet"] * 6 / 1000,
                 "comet": sweep_s("comet", kt + 1), "finde": sweep_s("finde", kt + 1),
                 "deflation": ms["deflation", "density"] * B["deflation"] * (kt + 1) / 1000}
        per_level += sum(run_s.values())
        print(f"{pde}: upper bounds per run (minutes): " + ", ".join(f"{m} {v / 60:.1f}" for m, v in run_s.items()))
    for pr, nlev in (("A, seeds 102-103", 4), ("A, seed 104", 2), ("B, seeds 102-104", 3)):
        print(f"priority {pr}: at most {per_level * nlev / 3600:.1f} h")
    L = BUDGETS["long"]
    d_s = sum(sweep_s(m, ktrue[pde] + 1) * L[m] / B[m] for pde in ("kdv", "bbm", "burgers") for m in ("comet", "finde"))
    print(f"priority D, seed 102 (COMET {L['comet']} and FINDE {L['finde']} steps per K): at most {d_s / 3600:.1f} h")


# ---------------------------------------------------------------------------------------------------------------------
# the pencil's own functionals in the same scoring (CPU; registered runs of exp85 and clean runs of this experiment)

def pencil(a):
    rows = []
    for s in [int(x) for x in a.seeds.split(",")]:
        for pde in a.pdes.split(","):
            ev = eval_set(pde, s, a.cache)
            kt = int(ev["Vt"].shape[1])
            for nz in LEVELS:
                if nz:
                    js = os.path.join(a.tc_runs, f"fins-tc-n{'1e-3' if nz == 1e-3 else '1e-2'}_{pde}_s{s}.json")
                else:
                    js = os.path.join(a.clean_runs, f"fins-tc-n0_{pde}_s{s}.json")
                if not os.path.exists(js):
                    continue
                d = json.load(open(js))
                z = np.load(os.path.splitext(js)[0] + ".npz")
                if d.get("noise_detected"):
                    ex, W = e85.walk(z, d, True, MC_WEAK)
                    k = ex["weakcheck"]
                else:
                    k, W = d["own_count"], z["V"]
                Wk = W[:, :k]
                if k:
                    m = score_arrays(np.einsum("spn,pk->snk", ev["G"], Wk), np.einsum("spn,pk->snk", ev["G_off"], Wk),
                                     np.einsum("pnt,pk->ntk", ev["I"], Wk), np.einsum("pnt,pk->ntk", ev["Iv"], Wk), ev)
                else:
                    m = zero_scores(kt)
                rows.append(dict(pde=pde, noise=nz, seed=s, count=int(k), k_true=kt, scores=m,
                                 ranks=[int(r) for r in ev["ranks"]], file=os.path.basename(js)))
                print(f"{pde} noise {nz:g} seed {s}: count {k}/{kt}, missing {m['missing']:.2e}, laws {m['laws']:.0f}, "
                      f"values {m['laws_values']}" + (f", cos off {m['cos_off']:.1e}" if k else ""), flush=True)
    write_json(a.out, rows)
    print("saved", a.out)


# ---------------------------------------------------------------------------------------------------------------------
# summary and verdicts

def fmt(x, f="{:.2g}"):
    return "-" if x is None else f.format(x)


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def law_ids(shares, ranks):
    """Ranks of the truth vectors whose median share over seeds is >= LAW_SHARE; empty for an ungraded class, whose
    truth basis is arbitrary (BBM, Burgers, KS)."""
    if not shares or min(ranks, default=-1) < 0:
        return []
    med_share = np.median(np.array(shares), 0)
    return [int(r) for r, v in zip(ranks, med_share) if v >= LAW_SHARE]


def summary(a):
    rows = []
    for d in a.dirs:
        for js in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                r = json.load(open(js))
            except json.JSONDecodeError:
                print("unreadable (skipped):", js)
                continue
            if r.get("experiment") == "exp86":
                rows.append(r)
    pen = json.load(open(a.pencil)) if a.pencil and os.path.exists(a.pencil) else []
    if not pen:
        print("no pencil rows:", a.pencil)
    tags = sorted({r["tag"] for r in rows}, key=lambda t: (METHODS.index(t.split("-")[0]), t))
    md = ["| equation | noise | method | runs | count right (rule can fire) | counts | laws: gradients (untrained) | "
          "values (untrained) | missing | cos off the family | unconverged | minutes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for pde in PDES:
        for nz in LEVELS:
            kt, cell = None, {}
            ps = sorted((p for p in pen if p["pde"] == pde and abs(p["noise"] - nz) < 1e-12), key=lambda p: p["seed"])
            if ps:
                kt = ps[0]["k_true"]
                sc = [p["scores"] for p in ps]
                e = dict(seeds=[p["seed"] for p in ps], counts=[p["count"] for p in ps],
                         right=sum(p["count"] == kt for p in ps), missing=[s["missing"] for s in sc],
                         laws=med([s["laws"] for s in sc]), laws_values=med([s["laws_values"] for s in sc]),
                         law_ranks=law_ids([s["law_share"] for s in sc], ps[0].get("ranks", [])),
                         cos_off=med([s.get("cos_off") for s in sc]))
                cell["pencil"] = e
                md.append(f"| {pde} | {nz:g} | pencil (exact count) | {len(ps)} | {e['right']} | "
                          f"{''.join(str(c) for c in e['counts'])} | {fmt(e['laws'], '{:.0f}')}/{kt} | "
                          f"{fmt(e['laws_values'], '{:.0f}')}/{kt} | {med(e['missing']):.2e} | "
                          f"{fmt(e['cos_off'], '{:.1e}')} | - | - |")
            for t in tags:
                rs = sorted((r for r in rows if r["tag"] == t and r["pde"] == pde and abs(r["noise"] - nz) < 1e-12),
                            key=lambda r: r["seed"])
                if not rs:
                    continue
                kt = rs[0]["k_true"]
                sc = [r["scores"] for r in rs if r["scores"]]
                nl = [r["null_scores"] for r in rs if r.get("null_scores")]
                counting = rs[0]["method"] in ("comet", "finde", "deflation")
                fire = [r for r in rs if counting and r["rule"] and r["rule"]["can_fire"]]
                e = dict(seeds=[r["seed"] for r in rs], counts=[r["count"] for r in rs],
                         can_fire=[r["seed"] for r in fire],
                         right=None if not counting else sum(r["count"] == kt for r in rs),
                         right_fire=None if not counting else sum(r["count"] == kt for r in fire),
                         right_seeds=[r["seed"] for r in rs if counting and r["count"] == kt],
                         failed=[r["seed"] for r in rs if r.get("failed")],
                         laws=med([s["laws"] for s in sc]), laws_values=med([s["laws_values"] for s in sc]),
                         null_laws=med([s["laws"] for s in nl]), null_values=med([s["laws_values"] for s in nl]),
                         law_ranks=law_ids([s["law_share"] for s in sc], rs[0].get("ranks_true", [])),
                         by_seed={str(r["seed"]): dict(count=r["count"], laws=law_ids(
                             [r["scores"]["law_share"]] if r["scores"] else [], r.get("ranks_true", [])),
                             laws_n=(r["scores"] or {}).get("laws")) for r in rs},
                         missing=med([s["missing"] for s in sc]), cos_off=med([s.get("cos_off") for s in sc]),
                         unconverged=sum(len(r["unconverged"]) for r in rs),
                         trainings=sum(r["n_trainings"] for r in rs),
                         minutes=float(np.median([r["seconds"] for r in rs])) / 60)
                cell[t] = e

                def mark(r):
                    if r.get("failed"):
                        return "x"
                    c = str(r["count"]) + ("+" if r["detected"] is False else "")
                    return c + ("" if r["rule"]["can_fire"] else "!")
                cnt = " ".join(mark(r) for r in rs) if counting else "-"
                rf = "-" if not counting else f"{e['right']} ({e['right_fire']} of {len(fire)})"
                md.append(f"| {pde} | {nz:g} | {t} | {len(rs)} | {rf} | {cnt} | {fmt(e['laws'], '{:.0f}')}/{kt} "
                          f"({fmt(e['null_laws'], '{:.0f}')}) | {fmt(e['laws_values'], '{:.0f}')}/{kt} "
                          f"({fmt(e['null_values'], '{:.0f}')}) | {fmt(e['missing'], '{:.3f}')} | "
                          f"{fmt(e['cos_off'], '{:.1e}')} | {e['unconverged']}/{e['trainings']} | {e['minutes']:.1f} |")
            if cell:
                S[f"{pde}_{nz:g}"] = dict(pde=pde, noise=nz, k_true=kt, **cell)
    V = verdicts(S)
    md += ["", "count right: runs whose count equals k_true, in brackets among the runs whose count rule can fire "
           "(rule flags, docstring); counts: '+' censored (no jump up to k_true + 1), '!' the rule cannot fire on "
           "these data, 'x' failed (non-finite loss). laws, gradients: principal cosines^2 >= 0.99 of the gradient "
           "spans at 128 clean held-out states; values: canonical correlations^2 >= 0.99 between the laws' values and "
           "their kernel-ridge predictions from the learned quantities over 2048 states of 512 held-out trajectories; "
           "in brackets the same network untrained at the same K; missing: k_true minus the summed squared principal "
           "cosines; unconverged: trainings still improving by > 10% in their last fifth.", "",
           "Verdicts (README, exp86 pre-registration):"]
    md += [f"- {k}: {v['verdict']} -- {v['detail']}" for k, v in V.items()]
    write_json(a.out + ".json", dict(cells=S, verdicts=V))
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def verdicts(S):
    V = {}
    rows = [c["pencil"] for c in S.values() if c["noise"] == 0 and "pencil" in c]
    mx = max((m for r in rows for m in r["missing"]), default=None)
    n = sum(len(r["seeds"]) for r in rows)
    right = sum(r["right"] for r in rows)
    v = "NOT SCORED" if not rows else ("INCOMPLETE" if n < 15 else ("MET" if right == n and mx <= 1e-3 else "NOT MET"))
    if n < 15 and rows and (right < n or mx > 1e-3):
        v = "NOT MET"
    V["NB1"] = dict(verdict=v, detail=f"pencil clean: right {right}/{n} (15 registered), largest missing "
                                      f"{fmt(mx, '{:.1e}')}")
    bad, checked = [], 0
    for c in S.values():
        if c["pde"] not in COUNT_PDES or "pencil" not in c:
            continue
        pc = dict(zip(c["pencil"]["seeds"], c["pencil"]["counts"]))
        for m in ("comet", "finde", "deflation"):
            if m not in c:
                continue
            seeds = [s for s in c[m]["can_fire"] if s in pc]
            if not seeds:
                continue
            checked += 1
            base = sum(s in c[m]["right_seeds"] for s in seeds)
            mine = sum(pc[s] == c["k_true"] for s in seeds)
            if mine < base:
                bad.append(f"{c['pde']} {c['noise']:g} {m}: pencil {mine} < {base} of {len(seeds)}")
    V["NB2"] = dict(verdict=("MET" if not bad else "NOT MET") if checked else "NOT SCORED",
                    detail=f"{checked} comparisons on BBM, Burgers, KS where the rule can fire" +
                    ("; " + "; ".join(bad) if bad else ""))
    bad, checked, notes = [], 0, []
    for pde, low in (("kdv", 8), ("bo", 3)):
        c = S.get(f"{pde}_0")
        if not c:
            continue
        for m in METHODS:
            if m in c:
                checked += 1
                hi = [r for r in c[m]["law_ranks"] if r >= low]
                if hi:
                    bad.append(f"{pde} {m} identifies rank(s) {hi}")
        if "pencil" in c:
            if len(c["pencil"]["law_ranks"]) < c["k_true"]:
                bad.append(f"{pde} pencil identifies ranks {c['pencil']['law_ranks']} of {c['k_true']} laws")
        else:
            notes.append(f"{pde}: pencil clean cell missing")
    V["NB3"] = dict(verdict=("MET" if not bad else "NOT MET") if checked else "NOT SCORED",
                    detail=f"{checked} baseline cells (gradient shares, clean; KdV ranks 8-14, BO ranks 3-4)"
                    + ("; " + "; ".join(bad + notes) if bad or notes else ""))
    bad, checked = [], 0
    for pde in COUNT_PDES:
        c = S.get(f"{pde}_0")
        if not c:
            continue
        for m in ("comet", "finde", "deflation"):
            if m in c:
                checked += 1
                if c[m]["right"] > 1:
                    bad.append(f"{pde} {m} right on {c[m]['right']}")
    V["NB4"] = dict(verdict=("MET" if not bad else "NOT MET") if checked else "NOT SCORED",
                    detail=f"{checked} cells (clean BBM, Burgers, KS)" + ("; " + "; ".join(bad) if bad else ""))
    V.update(budget_verdicts(S))
    return V


def budget_verdicts(S):
    """Priority D (README amendment of 09.11): COMET and FINDE at the long budget against the registered budget on the
    same clean seeds of KdV, BBM and Burgers."""
    V, bad, checked = {}, [], 0
    c = S.get("kdv_0", {})
    for m in ("comet", "finde"):
        for sd, e in c.get(f"{m}-long", {}).get("by_seed", {}).items():
            checked += 1
            hi = [r for r in e["laws"] if r >= 8]
            if hi:
                bad.append(f"{m} seed {sd} identifies KdV rank(s) {hi}")
    V["ND1"] = dict(verdict=("MET" if not bad else "NOT MET") if checked else "NOT SCORED",
                    detail=f"{checked} long-budget runs on clean KdV" + ("; " + "; ".join(bad) if bad else ""))
    bad, checked = [], 0
    for pde in ("bbm", "burgers"):
        c = S.get(f"{pde}_0", {})
        for m in ("comet", "finde"):
            for sd, e in c.get(f"{m}-long", {}).get("by_seed", {}).items():
                checked += 1
                if e["count"] == c["k_true"]:
                    bad.append(f"{pde} {m} seed {sd} counts right ({e['count']})")
    V["ND2"] = dict(verdict=("MET" if not bad else "NOT MET") if checked else "NOT SCORED",
                    detail=f"{checked} long-budget runs on clean BBM and Burgers"
                    + ("; " + "; ".join(bad) if bad else ""))
    diff, checked = {}, 0
    for pde in ("kdv", "bbm", "burgers"):
        c = S.get(f"{pde}_0", {})
        for m in ("comet", "finde"):
            lo, hi = c.get(m, {}).get("by_seed", {}), c.get(f"{m}-long", {}).get("by_seed", {})
            for sd in sorted(set(lo) & set(hi)):
                checked += 1
                a_, b_ = lo[sd], hi[sd]
                if a_["count"] != b_["count"] or a_["laws_n"] != b_["laws_n"] or a_["laws"] != b_["laws"]:
                    diff.setdefault(m, []).append(f"{pde} seed {sd}: count {a_['count']} -> {b_['count']}, laws "
                                                  f"{a_['laws_n']:.0f} -> {b_['laws_n']:.0f}, ranks {a_['laws']} -> "
                                                  f"{b_['laws']}")
    V["budget check"] = dict(
        verdict="NOT SCORED" if not checked else ("budget-limited: " + ", ".join(sorted(diff)) if diff
                                                  else "unchanged"),
        detail=f"{checked} paired runs" + "".join(f"; {m}: " + "; ".join(v) for m, v in sorted(diff.items())))
    return V


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--method", choices=METHODS, required=True)
    r.add_argument("--pde", choices=PDES, required=True)
    r.add_argument("--noise", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--encoder", choices=["density", "mlp"], default="density")
    r.add_argument("--ut", choices=["fd", "equation"], default="fd")
    r.add_argument("--input", choices=["raw", "lowpass"], default="raw")
    r.add_argument("--concernet-k", default="1", help="1 (published) or ktrue")
    r.add_argument("--budget", choices=list(BUDGETS), default="full")
    r.add_argument("--kmax", type=int, default=None, help="default k_true + 1")
    r.add_argument("--n", type=int, default=64)
    r.add_argument("--n-val", type=int, default=8)
    r.add_argument("--out-dir", default="exp86_runs")
    r.add_argument("--cache", default="exp86_cache")
    g = sub.add_parser("grid")
    g.add_argument("--priority", choices=["A", "B", "C", "D"], required=True)
    g.add_argument("--seeds", default="102,103,104")
    g.add_argument("--budget", choices=list(BUDGETS), default="full")
    g.add_argument("--pdes", default=",".join(PDES), help="restrict the priority to these equations")
    g.add_argument("--methods", default=",".join(METHODS), help="restrict the priority to these methods")
    g.add_argument("--out-dir", default="exp86_runs")
    g.add_argument("--cache", default="exp86_cache")
    p = sub.add_parser("pencil")
    p.add_argument("--seeds", default="102,103,104")
    p.add_argument("--tc-runs", default="/home/claude/fins_runs/tc_runs")
    p.add_argument("--clean-runs", default="/home/claude/fins_runs/nn_runs")
    p.add_argument("--pdes", default=",".join(PDES))
    p.add_argument("--cache", default="exp86_cache")
    p.add_argument("--out", required=True)
    t = sub.add_parser("timing")
    t.add_argument("--reps", type=int, default=5)
    s = sub.add_parser("summary")
    s.add_argument("--dirs", nargs="+", required=True)
    s.add_argument("--pencil", default=None)
    s.add_argument("--out", required=True)
    return ap


def main():
    a = parser().parse_args()
    {"run": run, "grid": grid, "pencil": pencil, "summary": summary, "timing": timing}[a.cmd](a)


if __name__ == "__main__":
    main()
