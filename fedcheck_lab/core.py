"""Toy simulation of a statistics-aware fault check for one-shot federated
ridge classification (arXiv:2612.28445).

World: bounded features Z in [0,1]^(n x K) (MiniRocket PPV-like), one-hot
labels Y.  Each client sends A = Z^T Z, B = Z^T Y, its sample count and its
class counts; the server solves W = (sum w_i A_i + lambda I)^-1 sum w_i B_i
with columns normalised.  The defence assigns w_i in [0,1]:

1. Feasibility (Proposition 1 of the paper): symmetry, diagonal and B entry
   ranges, Cauchy-Schwarz entries, row-sum bounds d_j <= s_j, s_j^2 <= n d_j.
2. PSD: reject if lambda_min(A) < -1e-6 tr(A).
3. Joint layer (optional): range(B) subset range(A) statistic rho > 10,
   Schur slack sigma = lambda_min(D^-1/2 (D - B^T A^+ B) D^-1/2) < -0.02,
   or a class-count bound violation B_jc > n_ic.
4. Statistical checks: B score = mean distance of class means B_:c/n_ic to
   coordinatewise medians (classes with >=5 clients reporting n_ic >= 3),
   divided by sqrt(K); A score = RMS distance of the off-diagonal Gram
   correlation profile to the leave-one-out coordinatewise median profile.
   Each score set is MAD-normalised, z = (x - median) / (1.4826 MAD);
   weight 0 if z > 5, 3/z if 3 < z <= 5, else 1.  Final weight is the
   smaller of the A and B weights; hard rejects stay at zero.

Baselines: exact sum, oracle (faulty removed), Multi-Krum and DnC spectral
filtering on summary vectors diag(A)/n + B/n (given the true faulty count),
clipping, normalisation, coordinate median and geometric median of the
per-sample statistics.
"""

from __future__ import annotations

import numpy as np

LAM = 1.0


# --------------------------------------------------------------------------
# World generation
# --------------------------------------------------------------------------

class World:
    """Class prototypes plus a shared factor structure for bounded features."""

    def __init__(self, rng: np.random.Generator, K: int = 48, C: int = 4,
                 sep: float = 0.32, n_factors: int = 4, factor_sd: float = 0.85,
                 noise_sd: float = 0.9):
        self.K, self.C = K, C
        self.mu = rng.normal(0.0, sep, size=(C, K))
        self.F = rng.normal(0.0, factor_sd / np.sqrt(n_factors), size=(K, n_factors))
        self.noise_sd = noise_sd

    def sample(self, rng: np.random.Generator, counts: np.ndarray,
               shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Rows Z in [0,1] and labels y for the given per-class counts.

        ``shift`` adds a constant latent offset to a random half of the
        features (simulated sensor shift; labels stay correct).
        """
        counts = np.asarray(counts, dtype=int)
        n = int(counts.sum())
        y = np.repeat(np.arange(self.C), counts)
        latent = self.mu[y] + rng.normal(size=(n, self.F.shape[1])) @ self.F.T
        latent = latent + rng.normal(0.0, self.noise_sd, size=(n, self.K))
        if shift:
            mask = np.zeros(self.K)
            mask[: self.K // 2] = 1.0
            latent = latent + shift * mask
        Z = 1.0 / (1.0 + np.exp(-latent))
        return Z, y


class Client:
    """One client's submission; rows are kept only to build attacks."""

    def __init__(self, Z: np.ndarray, y: np.ndarray, C: int,
                 faulty: bool = False, attack: str = "honest"):
        self.Z, self.y, self.C = Z, y, C
        self.faulty = faulty
        self.attack = attack
        self.counts = np.bincount(y, minlength=C).astype(float)
        self.n = float(len(y))
        self.A, self.B = stats_from_rows(Z, y, C)


def stats_from_rows(Z: np.ndarray, y: np.ndarray, C: int):
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    return Z.T @ Z, Z.T @ Y


def partition_counts(rng: np.random.Generator, N: int, C: int,
                     total_per_class: int, beta: float | None) -> np.ndarray:
    """Per-client class counts.  beta=None is IID (multinomial per class);
    otherwise per-class Dirichlet(beta) proportions (paper's non-IID)."""
    counts = np.zeros((N, C), dtype=int)
    for c in range(C):
        if beta is None:
            p = np.full(N, 1.0 / N)
        else:
            p = rng.dirichlet(np.full(N, beta))
        counts[:, c] = rng.multinomial(total_per_class, p)
    return counts


# --------------------------------------------------------------------------
# Attacks (transform a client's submission in place; counts stay enrolled
# unless the attack explicitly inflates them)
# --------------------------------------------------------------------------

def apply_attack(client: Client, attack: str, rng: np.random.Generator,
                 honest_stats: list | None = None, alpha: float = 0.5,
                 factor: float = 20.0) -> Client:
    A, B, C = client.A.copy(), client.B.copy(), client.C
    K = A.shape[0]
    if attack == "honest":
        pass
    elif attack == "scale":
        A, B = A * factor, B * factor
    elif attack == "gaussian":
        sd = np.trace(A) / K
        A = rng.normal(0.0, sd, size=A.shape)
        B = rng.normal(0.0, sd, size=B.shape)
    elif attack in ("flip", "partial", "stealth"):
        p = {"flip": 1.0, "partial": 0.5, "stealth": 0.25}[attack]
        y2 = client.y.copy()
        flip = rng.random(len(y2)) < p
        y2[flip] = (y2[flip] + 1) % C
        _, B = stats_from_rows(client.Z, y2, C)
    elif attack == "flip_alpha":  # boundary labels (1-a)B + a B_flipped
        y2 = (client.y + 1) % C
        _, Bf = stats_from_rows(client.Z, y2, C)
        B = (1 - alpha) * B + alpha * Bf
    elif attack == "rank_one":
        v = np.sqrt(np.clip(np.diag(A), 0, None))
        A = np.outer(v, v)
    elif attack == "indefinite":
        v = np.sqrt(np.clip(np.diag(A), 0, None))
        A = -np.outer(v, v)
        np.fill_diagonal(A, v ** 2)
    elif attack == "diagonal":
        A = np.diag(np.diag(A))
    elif attack == "sign_congruence":
        s = rng.choice([-1.0, 1.0], size=K)
        A = A * np.outer(s, s)
    elif attack == "copy_corr":
        # Correlation structure copied from pooled honest clients, rescaled
        # to the attacker's diagonal; labels flipped with weight alpha.
        Ah = sum(h[0] for h in honest_stats)
        d_h = np.sqrt(np.clip(np.diag(Ah), 1e-12, None))
        corr = Ah / np.outer(d_h, d_h)
        v = np.sqrt(np.clip(np.diag(A), 0, None))
        A = corr * np.outer(v, v)
        if alpha > 0:
            y2 = (client.y + 1) % C
            _, Bf = stats_from_rows(client.Z, y2, C)
            B = (1 - alpha) * B + alpha * Bf
    elif attack == "inflated_flip":
        y2 = (client.y + 1) % C
        _, B = stats_from_rows(client.Z, y2, C)
        A, B = A * factor, B * factor
        client.counts = client.counts * factor
        client.n = client.n * factor
    elif attack == "count_inflate":
        A, B = A * factor, B * factor
        client.counts = client.counts * factor
        client.n = client.n * factor
    elif attack == "synthetic_flip":
        # Genuine bounded rows, but drawn from the next class's distribution
        # with the enrolled counts: joint-feasible by construction.
        # honest_stats carries (world,) here.
        world = honest_stats[0]
        counts = client.counts.astype(int)
        Z2 = np.empty_like(client.Z)
        start = 0
        for c in range(C):
            m = counts[c]
            if m:
                rows, _ = world.sample(rng, np.eye(C, dtype=int)[(c + 1) % C] * m)
                Z2[start:start + m] = rows
            start += m
        A, B = stats_from_rows(Z2, client.y, C)
    else:
        raise ValueError(attack)
    client.A, client.B = A, B
    client.attack = attack
    client.faulty = attack != "honest"
    return client


# --------------------------------------------------------------------------
# Hard checks: feasibility, PSD, joint layer
# --------------------------------------------------------------------------

def feasibility_reason(A: np.ndarray, B: np.ndarray, n: float) -> str | None:
    """Proposition 1 checks with the paper's tolerances.  Returns the named
    failure or None.  The 0.1% entry rule is kept literal: at small K a
    single violating entry already exceeds 0.1% of K^2."""
    K = A.shape[0]
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return "nonfinite"
    if np.linalg.norm(A - A.T) > 1e-4 * (np.linalg.norm(A) + 1e-9):
        return "asymmetry"
    d = np.diag(A)
    if np.any(d < -1e-6) or np.any(d > n * (1 + 1e-4) + 1e-6):
        return "diagonal_range"
    if np.any(B < -1e-6) or np.any(B > n * (1 + 1e-4) + 1e-6):
        return "b_range"
    dc = np.clip(d, 0, None)
    bound = np.sqrt(np.outer(dc, dc))
    viol = np.abs(A) > bound * (1 + 1e-4) + 1e-6
    if viol.sum() > 0.001 * K * K:
        return "cauchy_schwarz"
    s = B.sum(axis=1)
    bad = (s < d - 1e-4 * n - 1e-6) | (s ** 2 > n * np.clip(d, 0, None) * (1 + 1e-4) + 1e-6)
    if bad.sum() > 0.001 * K:
        return "row_sum"
    return None


def psd_reason(A: np.ndarray) -> str | None:
    As = 0.5 * (A + A.T)
    lam_min = np.linalg.eigvalsh(As)[0]
    if lam_min < -1e-6 * np.trace(As):
        return "psd"
    return None


def joint_statistics(A: np.ndarray, B: np.ndarray, counts: np.ndarray):
    """(rho, sigma) of the joint layer: truncated-pseudoinverse range
    statistic and Schur slack, exactly as implemented in the paper."""
    As = 0.5 * (A + A.T)
    evals, Q = np.linalg.eigh(As)
    S = max(np.trace(As), evals[-1] if len(evals) else 0.0)
    n = counts.sum()
    if S <= 0 or n == 0:
        rho = 0.0 if np.all(B == 0) else np.inf
        return rho, 1.0
    keep = evals > 1e-5 * S
    Qr, lam = Q[:, keep], evals[keep]
    resid = B - Qr @ (Qr.T @ B)
    rho = float(np.sum(resid ** 2) / (1e-5 * S * n))
    if len(lam) == 0:
        G = np.zeros((B.shape[1], B.shape[1]))
    else:
        QB = Qr.T @ B
        G = (QB.T / lam) @ QB
        G = 0.5 * (G + G.T)
    pos = counts > 0
    D = counts[pos]
    slack = np.diag(D) - G[np.ix_(pos, pos)]
    Dm12 = 1.0 / np.sqrt(D)
    sigma = float(np.linalg.eigvalsh(slack * np.outer(Dm12, Dm12))[0])
    return rho, sigma


def joint_reason(A: np.ndarray, B: np.ndarray, counts: np.ndarray) -> str | None:
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return "joint_nonfinite"
    if np.any(B < -1e-6) or np.any(B > counts[None, :] * (1 + 1e-4) + 1e-6):
        return "joint_count_bound"
    rho, sigma = joint_statistics(A, B, counts)
    if rho > 10:
        return "joint_range"
    if sigma < -0.02:
        return "joint_schur_slack"
    return None


# --------------------------------------------------------------------------
# Statistical checks
# --------------------------------------------------------------------------

def b_scores(clients: list[Client], alive: list[int]) -> dict[int, float]:
    """Class-mean distance to coordinatewise medians, / sqrt(K)."""
    K, C = clients[0].A.shape[0], clients[0].C
    refs = {}
    for c in range(C):
        members = [i for i in alive if clients[i].counts[c] >= 3]
        if len(members) >= 5:
            means = np.array([clients[i].B[:, c] / clients[i].counts[c]
                              for i in members])
            refs[c] = np.median(means, axis=0)
    scores = {}
    for i in alive:
        dists = [np.linalg.norm(clients[i].B[:, c] / clients[i].counts[c] - refs[c])
                 for c in refs if clients[i].counts[c] >= 3]
        if dists:
            scores[i] = float(np.mean(dists) / np.sqrt(K))
    return scores


def corr_profile(A: np.ndarray) -> np.ndarray:
    """Off-diagonal Gram correlations r_jk, zero where a diagonal is zero."""
    d = np.clip(np.diag(A), 0, None)
    denom = np.sqrt(np.outer(d, d))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, A / np.where(denom > 0, denom, 1.0), 0.0)
    iu = np.triu_indices(A.shape[0], k=1)
    return corr[iu]


def a_scores(clients: list[Client], alive: list[int]) -> dict[int, float]:
    """RMS distance of correlation profile to leave-one-out median profile."""
    if len(alive) < 5:
        return {}
    profiles = {i: corr_profile(clients[i].A) for i in alive}
    scores = {}
    for i in alive:
        others = np.array([profiles[j] for j in alive if j != i])
        med = np.median(others, axis=0)
        scores[i] = float(np.sqrt(np.mean((profiles[i] - med) ** 2)))
    return scores


def mad_weights(scores: dict[int, float], z_down: float = 3.0,
                z_reject: float = 5.0) -> dict[int, float]:
    """Paper's rule: 0 if z > z_reject, z_down/z if z_down < z <= z_reject."""
    if len(scores) < 5:
        return {i: 1.0 for i in scores}
    x = np.array([scores[i] for i in scores])
    m = np.median(x)
    g = 1.4826 * np.median(np.abs(x - m))
    if g <= 1e-12:
        return {i: 1.0 for i in scores}
    out = {}
    for i, xi in scores.items():
        z = (xi - m) / g
        out[i] = 0.0 if z > z_reject else (z_down / z if z > z_down else 1.0)
    return out


def defend(clients: list[Client], mode: str = "base",
           z_down: float = 3.0, z_reject: float = 5.0):
    """Weights and reasons.  mode: feas_only, base, joint, no_a, a_only."""
    weights = np.ones(len(clients))
    reasons = [""] * len(clients)
    alive = []
    for i, cl in enumerate(clients):
        r = feasibility_reason(cl.A, cl.B, cl.n) or psd_reason(cl.A)
        if r is None and mode == "joint":
            r = joint_reason(cl.A, cl.B, cl.counts)
        if r is not None:
            weights[i] = 0.0
            reasons[i] = r
        else:
            alive.append(i)
    if mode == "feas_only":
        return weights, reasons
    stat_weights = []
    if mode in ("base", "joint", "no_a"):
        stat_weights.append(("b_check", mad_weights(b_scores(clients, alive),
                                                    z_down, z_reject)))
    if mode in ("base", "joint", "a_only"):
        stat_weights.append(("a_check", mad_weights(a_scores(clients, alive),
                                                    z_down, z_reject)))
    for name, wdict in stat_weights:
        for i, w in wdict.items():
            if w < weights[i]:
                weights[i] = w
                reasons[i] = name
    return weights, reasons


# --------------------------------------------------------------------------
# Aggregation baselines and ridge solve
# --------------------------------------------------------------------------

def solve_ridge(A: np.ndarray, B: np.ndarray, lam: float = LAM) -> np.ndarray:
    W = np.linalg.solve(A + lam * np.eye(A.shape[0]), B)
    norms = np.linalg.norm(W, axis=0)
    return W / np.where(norms > 0, norms, 1.0)


def accuracy(W: np.ndarray, Z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(Z @ W, axis=1) == y))


def weighted_stats(clients: list[Client], weights: np.ndarray):
    A = sum(w * cl.A for w, cl in zip(weights, clients))
    B = sum(w * cl.B for w, cl in zip(weights, clients))
    return A, B


def summary_vector(cl: Client) -> np.ndarray:
    return np.concatenate([np.diag(cl.A) / cl.n, (cl.B / cl.n).ravel()])


def krum_weights(clients: list[Client], m: int) -> np.ndarray:
    """Multi-Krum: keep the N-m clients with smallest sum of distances to
    their N-m-2 nearest neighbours (summary vectors)."""
    N = len(clients)
    V = np.array([summary_vector(cl) for cl in clients])
    D = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
    k = max(N - m - 2, 1)
    scores = np.sort(D + np.eye(N) * 1e18, axis=1)[:, :k].sum(axis=1)
    keep = np.argsort(scores)[: N - m]
    w = np.zeros(N)
    w[keep] = 1.0
    return w


def dnc_weights(clients: list[Client], m: int) -> np.ndarray:
    """DnC: remove the m largest squared projections on the leading right
    singular vector of centred summary vectors."""
    V = np.array([summary_vector(cl) for cl in clients])
    Vc = V - V.mean(axis=0)
    _, _, Vt = np.linalg.svd(Vc, full_matrices=False)
    proj = (Vc @ Vt[0]) ** 2
    w = np.ones(len(clients))
    w[np.argsort(proj)[-m:]] = 0.0
    return w


def clipping_stats(clients: list[Client]):
    norms = np.array([np.linalg.norm(np.concatenate(
        [(cl.A / cl.n).ravel(), (cl.B / cl.n).ravel()])) for cl in clients])
    cap = np.median(norms)
    A = sum(cl.A * min(1.0, cap / max(norms[i], 1e-12))
            for i, cl in enumerate(clients))
    B = sum(cl.B * min(1.0, cap / max(norms[i], 1e-12))
            for i, cl in enumerate(clients))
    return A, B


def normalised_stats(clients: list[Client], kind: str):
    """Per-sample statistics combined by mean / coordinate median /
    geometric median, rescaled by the total claimed count."""
    total = sum(cl.n for cl in clients)
    As = np.array([cl.A / cl.n for cl in clients])
    Bs = np.array([cl.B / cl.n for cl in clients])
    if kind == "normalisation":
        return As.mean(axis=0) * total, Bs.mean(axis=0) * total
    if kind == "coord_median":
        return np.median(As, axis=0) * total, np.median(Bs, axis=0) * total
    if kind == "geomed":
        V = np.array([np.concatenate([a.ravel(), b.ravel()])
                      for a, b in zip(As, Bs)])
        x = np.median(V, axis=0)
        for _ in range(200):
            d = np.linalg.norm(V - x, axis=1)
            if np.any(d < 1e-12):
                break
            w = 1.0 / d
            x_new = (w[:, None] * V).sum(axis=0) / w.sum()
            if np.linalg.norm(x_new - x) < 1e-10:
                x = x_new
                break
            x = x_new
        K = clients[0].A.shape[0]
        C = clients[0].C
        A = x[:K * K].reshape(K, K)
        A = 0.5 * (A + A.T)
        return A * total, x[K * K:].reshape(K, C) * total
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Scenario runner
# --------------------------------------------------------------------------

METHODS = ["exact", "clipping", "normalisation", "coord_median", "geomed",
           "krum", "dnc", "feas_only", "no_a", "a_only", "base", "joint",
           "oracle"]


def make_federation(rng: np.random.Generator, world: World, N: int = 10,
                    total_per_class: int = 60, beta: float | None = None,
                    attack: str = "honest", frac: float = 0.2,
                    alpha: float = 0.5, factor: float = 20.0,
                    shift: float = 0.0, shift_frac: float = 0.0):
    counts = partition_counts(rng, N, world.C, total_per_class, beta)
    # Guarantee a minimum client size by moving samples from the largest
    # (only feasible when the total pool can cover 8 per client).
    min_size = 8 if counts.sum() >= 8 * N else 1
    for i in range(N):
        while counts[i].sum() < min_size:
            j = int(np.argmax(counts.sum(axis=1)))
            c = int(np.argmax(counts[j]))
            counts[j, c] -= 1
            counts[i, c] += 1
    m = int(round(frac * N)) if attack != "honest" else 0
    faulty_idx = set(rng.choice(N, size=m, replace=False).tolist()) if m else set()
    n_shift = int(round(shift_frac * N))
    shift_idx = set(rng.choice(N, size=n_shift, replace=False).tolist()) if n_shift else set()
    clients = []
    for i in range(N):
        Z, y = world.sample(rng, counts[i],
                            shift=shift if i in shift_idx else 0.0)
        clients.append(Client(Z, y, world.C))
    honest_stats = [(clients[i].A, clients[i].B) for i in range(N)
                    if i not in faulty_idx]
    for i in sorted(faulty_idx):
        extra = [world] if attack == "synthetic_flip" else honest_stats
        apply_attack(clients[i], attack, rng, honest_stats=extra,
                     alpha=alpha, factor=factor)
    return clients, faulty_idx, shift_idx


def evaluate(clients: list[Client], faulty_idx: set, Z_test, y_test,
             methods=METHODS, lam: float = LAM, z_down: float = 3.0,
             z_reject: float = 5.0) -> dict:
    """Accuracy per method plus defence weight diagnostics."""
    N = len(clients)
    m = len(faulty_idx)
    out = {"acc": {}, "weights": {}, "reasons": {}}
    for method in methods:
        if method == "exact":
            A, B = weighted_stats(clients, np.ones(N))
            w = np.ones(N)
        elif method == "oracle":
            w = np.array([0.0 if i in faulty_idx else 1.0 for i in range(N)])
            A, B = weighted_stats(clients, w)
        elif method == "krum":
            w = krum_weights(clients, max(m, int(round(0.2 * N))))
            A, B = weighted_stats(clients, w)
        elif method == "dnc":
            w = dnc_weights(clients, max(m, int(round(0.2 * N))))
            A, B = weighted_stats(clients, w)
        elif method == "clipping":
            A, B = clipping_stats(clients)
            w = np.ones(N)
        elif method in ("normalisation", "coord_median", "geomed"):
            A, B = normalised_stats(clients, method)
            w = np.ones(N)
        else:
            w, reasons = defend(clients, mode=method,
                                z_down=z_down, z_reject=z_reject)
            out["reasons"][method] = reasons
            A, B = weighted_stats(clients, w)
        out["weights"][method] = w
        try:
            out["acc"][method] = accuracy(solve_ridge(A, B, lam), Z_test, y_test)
        except np.linalg.LinAlgError:
            out["acc"][method] = float("nan")
    return out


def run(seed: int, attack: str = "honest", frac: float = 0.2,
        beta: float | None = None, N: int = 10, total_per_class: int = 60,
        K: int = 48, C: int = 4, alpha: float = 0.5, factor: float = 20.0,
        shift: float = 0.0, shift_frac: float = 0.0, methods=METHODS,
        lam: float = LAM, z_down: float = 3.0, z_reject: float = 5.0,
        sep: float = 0.32, test_per_class: int = 500):
    rng = np.random.default_rng(seed)
    world = World(rng, K=K, C=C, sep=sep)
    clients, faulty_idx, shift_idx = make_federation(
        rng, world, N=N, total_per_class=total_per_class, beta=beta,
        attack=attack, frac=frac, alpha=alpha, factor=factor,
        shift=shift, shift_frac=shift_frac)
    Z_test, y_test = world.sample(rng, np.full(C, test_per_class))
    out = evaluate(clients, faulty_idx, Z_test, y_test, methods=methods,
                   lam=lam, z_down=z_down, z_reject=z_reject)
    out["faulty_idx"] = faulty_idx
    out["shift_idx"] = shift_idx
    out["clients"] = clients
    return out


def detection_stats(results: list[dict], method: str):
    """(faulty rejected, faulty downweighted, honest rejected, honest
    downweighted) rates pooled over runs; rejection means weight exactly 0."""
    fr = fd = hr = hd = nf = nh = 0
    for r in results:
        w = r["weights"][method]
        for i, wi in enumerate(w):
            if i in r["faulty_idx"]:
                nf += 1
                fr += wi == 0.0
                fd += 0.0 < wi < 1.0
            else:
                nh += 1
                hr += wi == 0.0
                hd += 0.0 < wi < 1.0
    f = lambda a, b: a / b if b else float("nan")
    return f(fr, nf), f(fd, nf), f(hr, nh), f(hd, nh)
