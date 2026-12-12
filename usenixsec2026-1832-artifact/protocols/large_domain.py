"""
Large-domain compressed histogram experiment (Theorem 8 / Algorithm 7).

Compares our compressed histogram protocol against LWY's P_FE0 baseline
on large-domain data (d up to 2^24).

Protocol: hash d → d_h via 2-universal hash, run H1-style noise in
hashed space, reconstruct with collision debiasing.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .baselines import _lwy_checker


# ---------------------------------------------------------------------------
# 2-Universal Hash Family: h_{a,b}(x) = ((a*x + b) mod q) mod d_h
# ---------------------------------------------------------------------------

def _next_prime(n: int) -> int:
    """Find the smallest prime >= n (simple trial division, fine for d < 2^25)."""
    if n <= 2:
        return 2
    candidate = n if n % 2 != 0 else n + 1
    while True:
        is_prime = True
        for f in range(3, int(candidate ** 0.5) + 1, 2):
            if candidate % f == 0:
                is_prime = False
                break
        if is_prime:
            return candidate
        candidate += 2


@dataclass(frozen=True)
class CompressedConfig:
    n: int           # number of users
    d: int           # original domain size
    d_h: int         # hashed domain size
    epsilon: float
    delta: float
    p: float         # noise probability (default 0.5 for max sym variance)
    k: int           # max noise messages per user (hard cap)
    q: int           # prime modulus for the 2-universal hash family
    gamma: float     # data-independent thinning parameter in (0, 1]
    rho: float       # effective per-user dummy rate = gamma * k / 2
    mu: float        # per-bucket noise mean = n * rho / d_h


# ---------------------------------------------------------------------------
# Parameter computation for compressed histogram
# ---------------------------------------------------------------------------

def compute_compressed_params(
    n: int, d: int, d_h: int, epsilon: float, delta: float,
    rho_max: float = 1000.0, rho_prec: float = 1e-3,
) -> CompressedConfig:
    """Compute (k, p, gamma) for compressed histogram (Algorithm 7 / Theorem 8).

    Implements paper Theorem 8's H2-Check parameterization. The protocol's
    effective per-user dummy rate is rho = gamma * k / 2, and the per-bucket
    noise mean is mu = n * rho / d_h. We search the smallest rho such that
    the H2-Check tail condition

        Pr[1 + Z_1 >= e^eps Z_2] <= delta

    passes (with Z = sym Bin(M, gamma*p/d_h) + Bin(M, gamma*(1-p)/d_h),
    M = nk/2, mean mu). For p = 0.5 the distribution of Z reduces to
    Bin(nk, gamma/(2*d_h)) ~ Poisson(mu); we evaluate the H2-Check via
    LWY's Bin(n, mu/n) Checker (baselines._lwy_checker), which agrees with
    the H2-Check under the Poisson approximation that holds whenever
    gamma/(2*d_h) << 1 (the regime of interest here).

    Once the minimum rho is found, set the integer cap k = ceil(2*rho) and
    the thinning parameter gamma = 2*rho/k in (0, 1]. This gives expected
    per-user noise = rho exactly while keeping k integer, achieving the
    minimum per-user message count 1 + rho.

    Example: at d_h=8685, n=1e5, eps=1, delta=1e-10, this yields rho ~ 8.51,
    k=18, gamma ~ 0.945, matching LWY P_FE1's noise rate exactly (LWY ~ 8.5).
    """
    # Helper: H2-Check via Poisson approximation (LWY's Bin(n, mu/n) Checker
    # on per-bucket marginal). Tight when gamma / (2*d_h) << 1.
    def _h2_passes(rho_val):
        mu = n * rho_val / d_h
        return _lwy_checker(n, mu, epsilon, delta)

    # LWY's _lwy_checker requires the per-bucket mean parameter para = mu/n
    # to be < 1 (binomial PMF validity). Equivalently, mu < n, i.e.,
    # rho < d_h. We cap the search upper bound accordingly.
    rho_max_eff = min(rho_max, 0.999 * d_h)

    # Verify feasibility at the (capped) upper bound.
    if not _h2_passes(rho_max_eff):
        raise RuntimeError(
            f"H2-Check fails even at rho={rho_max_eff:.4f} (mu={n*rho_max_eff/d_h:.2f}) "
            f"for (n={n}, d_h={d_h}, eps={epsilon}, delta={delta}); "
            f"required noise rate exceeds the LWY Checker's mu<n validity range."
        )

    # Binary search for the smallest rho passing H2-Check.
    lo, hi = 0.0, rho_max_eff
    while lo + rho_prec < hi:
        mid = 0.5 * (lo + hi)
        if _h2_passes(mid):
            hi = mid
        else:
            lo = mid
    rho = hi

    # Integer cap k = ceil(2 * rho); gamma absorbs the rounding so that
    # gamma * k / 2 == rho exactly (gamma in (0, 1]).
    k = max(1, int(math.ceil(2 * rho)))
    gamma = (2 * rho) / k
    mu = n * rho / d_h
    best_p = 0.5

    q = _next_prime(max(d, d_h) + 1)
    return CompressedConfig(
        n=n, d=d, d_h=d_h, epsilon=epsilon, delta=delta,
        p=best_p, k=k, q=q,
        gamma=gamma, rho=rho, mu=mu,
    )


# ---------------------------------------------------------------------------
# LWY P_FE0 baseline (blanket noise)
# ---------------------------------------------------------------------------

def lwy_simulate(
    true_hist: np.ndarray,
    n: int,
    d: int,
    epsilon: float,
    delta: float,
    c: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Fresh-seed marginal simulation of LWY's frequency estimation.

    Matches LWY's published C++ implementation (ShuffleFE/FE/fe.cpp): each
    message carries an independent 2-universal hash seed (u, v), so per-item
    estimates obtain via Bin(n - f, 1/b) collision counts and Bin(N_noise,
    1/b) noise counts.

    For small d (closed-form rho_direct <= 1): P_FE0 directly on [d].
    For large d: P_FE1 with hashing to b = n / ln^c(n).
    Both branches use the Checker-derived rho (Remark after Thm 3.1 of
    Luo et al. 2022) and report 1 + rho expected messages per user.

    Returns: (estimated_hist, msgs_per_user)
    """
    from .baselines import lwy_optimized_rho

    # Small-domain branch: P_FE0 directly on [d] (no hashing).
    rho_direct_closed = 32 * np.log(2 / delta) / (epsilon ** 2) * d / n
    if rho_direct_closed <= 1:
        rho_direct = lwy_optimized_rho(n, d, epsilon, delta)
        rho_floor = int(np.floor(rho_direct))
        rho_frac = rho_direct - rho_floor
        n_extra = rng.binomial(n, rho_frac)
        n_noise_total = n * rho_floor + n_extra
        noise_samples = rng.integers(0, d, size=int(n_noise_total))
        noise_per_bin = np.bincount(noise_samples, minlength=d)[:d].astype(np.float64)
        estimated = true_hist + noise_per_bin - n * rho_direct / d
        msgs_per_user = (n + n_noise_total) / n
        return estimated, msgs_per_user

    # Large-domain branch: P_FE1 with fresh-seed hashing. The analyzer
    # (Luo et al. 2022, Algorithm 5) applies adj_const = n * rho / b + n * col
    # and freq = (counter - adj_const) / (1 - col), where col is the exact
    # collision probability of the modular hash h_{u,v}(x) = ((u*x+v) mod q) mod b
    # used by LWY's public code.
    log_n = np.log(n)
    b = max(2, int(n / log_n ** c))
    rho = lwy_optimized_rho(n, b, epsilon, delta)

    q = _next_prime(max(d, b) + 1)
    col = ((q // b) * (q % b + q - b)) / (q * (q - 1))

    rho_floor = int(np.floor(rho))
    rho_frac = rho - rho_floor
    n_extra = rng.binomial(n, rho_frac)
    n_noise_total = n * rho_floor + n_extra

    # Real msgs collide with query x with prob col (exact 2-universal).
    # Noise msgs have w uniform in [0, b) (Algorithm 5 line 5 of LWY [Luo et
    # al. CCS 2022]); analyzer matching is P[h_{u,v}(x) = w] = 1/b exactly.
    f = true_hist.astype(np.int64)
    real_collisions = rng.binomial(n - f, col)
    noise_collisions = rng.binomial(n_noise_total, 1.0 / b, size=d)
    counts = true_hist.astype(np.float64) + real_collisions + noise_collisions

    # Bias correction uses EXPECTED noise count (n * rho), not the realized
    # n_noise_total, matching LWY public code adj_const.
    bias = n * rho / b + n * col
    estimated = (counts - bias) / (1.0 - col)

    msgs_per_user = (n + n_noise_total) / n
    return estimated, msgs_per_user


# ---------------------------------------------------------------------------
# Compressed histogram protocol (our P^H2)
# ---------------------------------------------------------------------------

def compressed_histogram_simulate(
    true_hist: np.ndarray,
    cfg: CompressedConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Algorithm 7 (paper-aligned): randomizer R^{H2}_{b,k,p,gamma}.

    Per the paper's Algorithm 7 spec (no per-user noise label; the noise
    label is sampled fresh from [d_h] per noise message):
      - Preprocessing assigns each user a mode bit b in {0, 1}, balanced
        across the n users (n/2 mode-0, n/2 mode-1). No j is required.
      - Real message: (u, v, h_{u,v}(x_i)) with fresh (u, v).
      - For each of k Bernoulli trials with parameter gamma*p_b
        (p_b = p if b=0 else 1-p):
        on success, append (u_t, v_t, w_t) with fresh (u_t, v_t) AND
        fresh w_t sampled uniformly from [d_h]. Thus the noise messages
        form data-independent blanket noise over U x V x [d_h].
      - Analyzer A^{H2}: given query x in [d],
            C_x = |{(u, v, w) in Y : h_{u, v}(x) = w}|,
            est_x = (C_x/n - gamma*k/(2*d_h) - 1/d_h) / (1 - 1/d_h)  (frequency)
                  = (C_x - n*gamma*k/(2*d_h) - n/d_h) / (1 - 1/d_h)  (count).

    Per-query marginal (used here for vectorized simulation):
      For any query x in [d] and any message m:
        * Real msg from user with x_i = x: matches deterministically (1).
        * Real msg from user with x_i != x: matches with prob col (exact
          2-universal collision probability of the modular hash family).
        * Noise msg with fresh (u_t, v_t) and fresh uniform w in [d_h]:
          matches iff h_{u_t, v_t}(x) = w. Since w is uniform over [d_h]
          and (u_t, v_t) is fresh and independent of w, P[match] = 1/d_h
          exactly. This makes the noise contribution to C_x a clean
          Bin(N_noise, 1/d_h), i.e., per-bucket blanket form -- matching
          LWY P_FE1's distribution and enabling the same per-bucket
          Checker (H2-Check) calibration.
      Hence count_x = f_x + Bin(n - f_x, col) + Bin(N_noise, 1/d_h),
      and estimated_x = (count_x - n*gamma*k/(2*d_h) - n*col) / (1 - col).

    Returns: (estimated_hist (absolute counts), msgs_per_user)
    """
    n, d, d_h, k, p, q = cfg.n, cfg.d, cfg.d_h, cfg.k, cfg.p, cfg.q
    gamma = cfg.gamma

    # Exact 2-universal collision prob for the modular hash family
    # h_{u,v}(x) = ((u*x + v) mod q) mod d_h (same family as LWY public code).
    col = ((q // d_h) * (q % d_h + q - d_h)) / (q * (q - 1))

    # Step 1: Per-user noise counts under balanced preprocessing.
    # Each noise trial succeeds with probability gamma * p_b (paper
    # Algorithm 7 line 8 with thinning), so per-user noise:
    #   mode 0: Bin(k, gamma * p)
    #   mode 1: Bin(k, gamma * (1 - p))
    # Expected per-user noise = gamma * k / 2 = rho (matches cfg.rho).
    n_half = n // 2
    noise_per_user_mode0 = rng.binomial(k, gamma * p, size=n_half)
    noise_per_user_mode1 = rng.binomial(k, gamma * (1 - p), size=n - n_half)
    N_noise = int(np.sum(noise_per_user_mode0) + np.sum(noise_per_user_mode1))

    # Step 2: Per-query marginal C_x = sum over msgs of I[h_{u,v}(x) = w].
    # Real msgs (n total): match prob = col (exact 2-universal) for x_i != x,
    # deterministic 1 for x_i = x. Noise msgs (N_noise total): for fresh
    # (u, v), P[h_{u,v}(x) = j] = 1/d_h exactly (h(x) uniform over [d_h]).
    f = true_hist.astype(np.int64)
    real_collisions = rng.binomial(n - f, col)
    noise_collisions = rng.binomial(N_noise, 1.0 / d_h, size=d)
    counts = true_hist.astype(np.float64) + real_collisions + noise_collisions

    # Step 3: Debias using EXPECTED noise count (paper Analyzer A^H2:
    # tilde f_x = (C_x/n - gamma*k/(2*d_h) - 1/d_h) / (1 - 1/d_h)).
    # Expected total noise = n * gamma * k / 2 = n * rho. Per query, the
    # expected noise contribution = n*rho/d_h = mu. Real-collision mean per
    # query approximated as n * col (omitting the negligible -f_x*col term).
    # Using EXPECTED (not realized) noise mirrors LWY public code's
    # adj_const for an apples-to-apples comparison.
    bias = n * gamma * k / (2.0 * d_h) + n * col
    estimated = (counts - bias) / (1.0 - col)

    msgs_per_user = 1.0 + (
        float(np.sum(noise_per_user_mode0)) + float(np.sum(noise_per_user_mode1))
    ) / n

    return estimated, msgs_per_user


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def generate_zipfian_data(d: int, n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Generate histogram from Zipfian distribution.

    Zipf(alpha, d): P(k) ∝ k^{-alpha} for k=1,...,d.
    """
    ranks = np.arange(1, d + 1, dtype=np.float64)
    probs = ranks ** (-alpha)
    probs /= probs.sum()
    # Random permutation of elements (so heavy hitters are not just bin 0,1,...)
    perm = rng.permutation(d)
    probs_permuted = probs[perm]
    counts = rng.multinomial(n, probs_permuted)
    return counts.astype(np.float64)


def experiment_large_domain(
    true_hist: np.ndarray,
    n: int,
    d: int,
    d_h: int,
    epsilon: float,
    delta: float,
    n_trials: int = 50,
    seed: int = 42,
) -> dict:
    """Run large-domain comparison: our compressed histogram vs LWY P_FE0."""
    rng = np.random.default_rng(seed)

    # Our protocol
    cfg = compute_compressed_params(n, d, d_h, epsilon, delta)
    our_maes = []
    our_msgs = []

    # Full-domain MAE: (1/d) * sum |est - true| over ALL d bins. Consistent
    # with the small-domain experiments and standard frequency-estimation
    # MAE definition in the DP literature.
    for _ in range(n_trials):
        est, msgs = compressed_histogram_simulate(true_hist, cfg, rng)
        mae = np.mean(np.abs(est - true_hist))
        our_maes.append(mae)
        our_msgs.append(msgs)

    # LWY (auto-selects P_FE0 or P_FE1 based on domain size)
    # c=3 gives 1+o(1) messages (comparable to our protocol)
    lwy_maes_c3 = []
    lwy_msgs_c3 = []
    for _ in range(n_trials):
        est, msgs = lwy_simulate(true_hist, n, d, epsilon, delta, c=3.0, rng=rng)
        if np.isnan(msgs):
            lwy_maes_c3.append(np.nan)
            lwy_msgs_c3.append(np.nan)
        else:
            mae = np.mean(np.abs(est - true_hist))
            lwy_maes_c3.append(mae)
            lwy_msgs_c3.append(msgs)

    def _safe_mean(arr):
        arr = np.array(arr)
        if np.all(np.isnan(arr)):
            return "N/A"
        return round(float(np.nanmean(arr)), 2)

    def _safe_mean3(arr):
        arr = np.array(arr)
        if np.all(np.isnan(arr)):
            return "N/A"
        return round(float(np.nanmean(arr)), 3)

    return {
        "d": d, "d_h": d_h, "n": n, "epsilon": epsilon,
        "our_k": cfg.k, "our_p": round(cfg.p, 6),
        "our_mae": round(np.nanmean(our_maes), 2),
        "our_mae_std": round(np.nanstd(our_maes), 2),
        "our_msgs": round(np.nanmean(our_msgs), 3),
        "lwy_c3_mae": _safe_mean(lwy_maes_c3),
        "lwy_c3_mae_std": _safe_mean(np.nanstd(lwy_maes_c3)) if not np.all(np.isnan(lwy_maes_c3)) else "N/A",
        "lwy_c3_msgs": _safe_mean3(lwy_msgs_c3),
    }
