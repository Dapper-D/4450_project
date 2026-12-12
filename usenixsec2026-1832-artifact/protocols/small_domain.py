"""
End-to-end histogram protocol simulation (Algorithms 5-6).

Implements the full pipeline: preprocessing → local randomizer → shuffler → analyzer.
Measures MAE and per-user message counts empirically.
"""

import numpy as np
from scipy.stats import binom
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProtocolConfig:
    n: int          # number of users
    d: int          # domain size
    epsilon: float  # privacy parameter
    delta: float    # privacy parameter
    p: float        # noise probability (computed from epsilon, delta, n, d)
    k: int          # max noise messages per user

    @property
    def msgs_per_user_expected(self) -> float:
        return self.k / 2 + 1


def _symmetric_binom_pmf(n_half: int, p: float) -> np.ndarray:
    """Compute the PMF of Z = Bin(n_half, p) + Bin(n_half, 1-p).

    Z takes values in {0, 1, ..., 2*n_half}.
    Returns array of length 2*n_half+1.

    Uses direct convolution (np.convolve, O(n^2)) instead of FFT, because
    FFT introduces a ~1e-18 numerical noise floor that corrupts tail PMF
    values needed for accurate (eps, delta)-DP tail bounds.
    """
    pmf1 = binom.pmf(np.arange(n_half + 1), n_half, p)
    pmf2 = binom.pmf(np.arange(n_half + 1), n_half, 1 - p)
    sym_pmf = np.convolve(pmf1, pmf2, mode='full')
    sym_pmf = np.maximum(sym_pmf, 0.0)
    s = sym_pmf.sum()
    if s > 0:
        sym_pmf /= s
    return sym_pmf


def _check_dp_exact(n_half: int, p: float, eps_target: float, delta_target: float) -> bool:
    """Check (eps, delta)-DP for symmetric binomial mechanism.

    Uses the paper's two-step approach (Sec. 3 / proof of Lemma 1):
    1. Bernstein bound to find tail threshold t where P(|Z - n_half| > t) <= delta
    2. Exact PMF ratio at position (n_half - floor(t)) must be <= eps

    This combines Bernstein for delta control with exact ratio for eps control.
    """
    if n_half <= 0 or p <= 0 or p > 0.5:
        return False

    sym_pmf = _symmetric_binom_pmf(n_half, p)
    L = np.log(2 / delta_target)
    p0 = p * (1 - p)

    # Bernstein tail bound: t such that P(|Z - n_half| > t) <= delta
    t = (1 / 3) * L + np.sqrt((1 / 3 * L) ** 2 + 4 * n_half * p0 * L)
    t_int = int(np.floor(t))

    # Check the exact ratio at the tail boundary
    idx = n_half - t_int
    if idx < 0 or idx >= len(sym_pmf) - 1:
        return False
    if sym_pmf[idx] <= 0 or sym_pmf[idx + 1] <= 0:
        return False

    eps_actual = abs(np.log(sym_pmf[idx + 1] / sym_pmf[idx]))
    return eps_actual <= eps_target


def _check_dp_bernstein(n_half: int, p: float, eps_target: float, delta_target: float) -> bool:
    """Bernstein-bound DP check (fast, conservative). Used for initial k search."""
    if n_half <= 0 or p <= 0 or p > 0.5:
        return False

    p0 = p * (1 - p)
    L = np.log(2 / delta_target)
    t = (1 / 3) * L + np.sqrt((1 / 3 * L) ** 2 + 2 * n_half * 2 * p0 * L)
    t = int(np.ceil(t))

    if n_half - t + 1 <= 0:
        return False

    eps_t = np.log((n_half + t) / (n_half - t + 1))
    return eps_t <= eps_target


def _check_dp_tail_sufficient_2bin(n_half: int, p: float, eps_target: float, delta_target: float) -> bool:
    """Joint two-bin (eps, delta)-DP check for the histogram protocol's
    symmetric binomial-sum noise via the TAIL-PROBABILITY SUFFICIENT FORM.

    IMPORTANT: This is a SUFFICIENT condition, not the exact (eps, delta)-DP
    boundary. The function returns True iff
        Pr_D[L > eps] <= delta
    where L is the privacy loss r.v. The exact characterization is the
    hockey-stick divergence
        H_eps(P_D || P_D') = sum_o max(0, P_D(o) - exp(eps) P_D'(o)) <= delta,
    which is strictly tighter than Pr[L > eps] <= delta (see Balle & Wang
    ICML 2018). Hockey-stick exact would allow smaller p (less noise) at the
    same (eps, delta) target; we use the sufficient tail form here to match
    LWY's public Checker methodology for apples-to-apples comparison.

    Setup. Two neighboring inputs shift one user's real contribution from
    bin A to bin B; with $Z_A, Z_B \\sim \\pi$ iid the joint output is
        D : (X, Y) = (1 + Z_A, Z_B)
        D': (X, Y) = (Z_A, 1 + Z_B).
    The privacy loss at observation (x, y) is
        L(x, y) = log[P_D / P_D'] = g(x) - g(y),
    with g(t) = log[pi(t-1)/pi(t)]; g(0) = -inf and g(2M+1) = +inf are the
    natural boundary values (since pi(-1) = pi(2M+1) = 0). Under D the
    privacy loss r.v. is L = g(1 + Z_A) - g(Z_B), with a +1 shift on the X
    coordinate (matching LWY's formulation that bakes this shift into the
    closed-form threshold via the Poisson approximation g(k) ~ log(k/lambda)).
    """
    if n_half <= 0 or p <= 0 or p > 0.5:
        return False

    pmf = _symmetric_binom_pmf(n_half, p)
    n_out = len(pmf)  # = 2*n_half + 1

    log_pmf = np.full(n_out, -np.inf)
    pos = pmf > 0
    log_pmf[pos] = np.log(pmf[pos])

    # g has length n_out + 1 = 2*n_half + 2 to cover the +inf right boundary.
    # g[0] = log[pi(-1)/pi(0)] := -inf
    # g[k] = log[pi(k-1)/pi(k)] for k in [1, 2*n_half]
    # g[2*n_half + 1] = log[pi(2*n_half)/pi(2*n_half + 1)] := +inf
    g = np.empty(n_out + 1)
    g[0] = -np.inf
    # At the distribution tails pi underflows to 0, so log_pmf is -inf on both
    # sides and this difference is (-inf) - (-inf) = nan there. Those positions
    # carry zero pmf weight in the tail sum below, so the nan never affects the
    # result; silence the benign "invalid value in subtract" warning.
    with np.errstate(invalid="ignore"):
        g[1:n_out] = log_pmf[:-1] - log_pmf[1:]
    g[n_out] = np.inf

    # X = 1 + Z_A: positions g[1..2M+1], weights pmf[0..2M].
    g_x = g[1:]
    # Y = Z_B: positions g[0..2M], weights pmf[0..2M].
    g_y = g[:-1]

    # Sort X positions for searchsorted; +inf entries end up at the right.
    order = np.argsort(g_x)
    g_x_sorted = g_x[order]
    pmf_x_sorted = pmf[order]
    tail_prob = np.concatenate([np.cumsum(pmf_x_sorted[::-1])[::-1], [0.0]])

    # For each y-value (with mass pmf[y_idx] at log-ratio g[y_idx]) sum the
    # X-mass strictly above g[y_idx] + eps.
    thresh = g_y + eps_target
    idx = np.searchsorted(g_x_sorted, thresh, side='right')
    pro = float(np.sum(pmf * tail_prob[idx]))
    return pro <= delta_target


def _find_best_p(M: int, epsilon: float, delta: float,
                 coarse_size: int = 500, fine_size: int = 200,
                 refine_steps: int = 50,
                 p_low: float = 1e-6, p_high: float = 0.5) -> Optional[float]:
    """Find the p in (p_low, p_high] minimizing variance 2*M*p*(1-p) among
    all p for which the joint two-bin DP check passes.

    Coarse-to-fine adaptive scan, robust against:
      - Narrow feasible intervals smaller than a single coarse step
        (default coarse step (p_high - p_low) / coarse_size = 0.001).
      - Possible non-monotonicity of the DP check in p (which would make a
        single binary-search converge to a wrong boundary): every coarse
        fail-to-pass transition is treated as a candidate region.

    For each candidate region, do a local dense fine scan to validate the
    transition (guards against numerical artefacts of the DP check), then
    binary-refine its left boundary, then keep the variance-minimizing p
    across all refined candidates.

    Returns None if no p in [p_low, p_high] passes the check.
    """
    coarse = np.linspace(p_low, p_high, coarse_size)
    coarse_ok = np.array([
        _check_dp_tail_sufficient_2bin(M, float(p), epsilon, delta) for p in coarse
    ])

    if not coarse_ok.any():
        return None

    candidates: list = []
    for i in range(len(coarse)):
        if not coarse_ok[i]:
            continue
        if i > 0 and coarse_ok[i - 1]:
            continue  # not a transition

        # Candidate region: [lo, hi] = (last failing or p_low, first passing).
        lo = p_low if i == 0 else float(coarse[i - 1])
        hi = float(coarse[i])

        # Local dense fine scan to validate the transition.
        fine = np.linspace(lo, hi, fine_size)
        fine_ok = np.array([
            _check_dp_tail_sufficient_2bin(M, float(p), epsilon, delta) for p in fine
        ])
        if not fine_ok.any():
            # Numerical artefact: coarse claimed pass but fine sees none. Skip.
            continue

        j = int(np.argmax(fine_ok))
        lo2 = fine[j - 1] if j > 0 else lo
        hi2 = fine[j]

        # Binary-refine to the left boundary of the validated fine region.
        for _ in range(refine_steps):
            mid = (lo2 + hi2) / 2
            if _check_dp_tail_sufficient_2bin(M, mid, epsilon, delta):
                hi2 = mid
            else:
                lo2 = mid
        candidates.append(hi2)

    if not candidates:
        return None

    # Variance is 2*M*p*(1-p); on (0, 1/2] this is monotone in p so the
    # smallest p wins. We still iterate explicitly to stay correct if a
    # caller widens p_high beyond 1/2 or supplies non-monotone checkers.
    return float(min(candidates, key=lambda p: 2 * M * p * (1 - p)))


def compute_k_and_p(
    n: int, d: int, epsilon: float, delta: float
) -> Tuple[int, float]:
    """Compute (k, p) from privacy parameters using joint two-bin DP check.

    Strategy:
    1. Set p = 0.5 and find the smallest integer k for which the joint
       two-bin DP check passes.
    2. For that k, find the smallest p in (0, 1/2] passing the DP check via
       grid scan + local binary refinement (robust against potential non-
       monotonicity of the DP check in p).
    """
    ln_term = np.log(8 / delta)
    # Closed-form upper bound on k from Theorem 7 (corrected two-direction DP via
    # Lemma 3 + Theorem 5 per-bin instantiation): k <= ceil(240 d / (eps^2 n) ln(8/delta)).
    # This is the safety bound for the search loop below; the numerical DP check
    # (_check_dp_tail_sufficient_2bin) typically returns a much smaller k.
    k_upper = int(np.ceil(240 * d / (epsilon ** 2 * n) * ln_term)) + 1

    # Step 1: smallest k feasible at p = 0.5
    best_k = k_upper
    for k_candidate in range(1, k_upper + 1):
        M = max(1, int(round(n * k_candidate / (2 * d))))
        if _check_dp_tail_sufficient_2bin(M, 0.5, epsilon, delta):
            best_k = k_candidate
            break

    # Step 2: at best_k, find smallest p via grid scan + local refinement
    M = max(1, int(round(n * best_k / (2 * d))))
    p = _find_best_p(M, epsilon, delta)
    if p is None:
        # Fallback: shouldn't happen because Step 1 found a feasible k at p=0.5
        return best_k, 0.5
    return best_k, p


# ---------------------------------------------------------------------------
# Protocol components
# ---------------------------------------------------------------------------

def preprocessing(n: int, d: int, k: int, rng: np.random.Generator):
    """Shuffled bin & mode assignment (preprocessing step).

    The analyzer creates a multiset of (bin, mode) pairs and the shuffler
    permutes them, delivering one pair per user.

    Returns:
        assigned_bins: array of shape (n,), bin assignment for each user
        assigned_modes: array of shape (n,), mode flag (0 or 1) for each user
    """
    # Create balanced assignment: each bin gets n/d users, half mode-0 half mode-1
    users_per_bin = n // d
    remainder = n - users_per_bin * d

    bins = []
    modes = []
    for j in range(d):
        count = users_per_bin + (1 if j < remainder else 0)
        bins.extend([j] * count)
        half = count // 2
        modes.extend([0] * half + [1] * (count - half))

    bins = np.array(bins, dtype=np.int32)
    modes = np.array(modes, dtype=np.int32)

    # Shuffler permutes
    perm = rng.permutation(n)
    assigned_bins = bins[perm]
    assigned_modes = modes[perm]

    return assigned_bins, assigned_modes


def local_randomizer(
    x_i: int,
    assigned_bin: int,
    assigned_mode: int,
    k: int,
    p: float,
    rng: np.random.Generator,
) -> list:
    """Algorithm 5: R^H1 - local randomizer for histogram protocol.

    Returns a list of messages (bin labels in [d]).
    """
    messages = []

    # Raw report: send own value
    messages.append(x_i)

    # Noise: k Bernoulli trials
    p_b = p if assigned_mode == 0 else 1 - p
    noise_count = rng.binomial(k, p_b)
    for _ in range(noise_count):
        messages.append(assigned_bin)

    return messages


def shuffler(all_messages: list, rng: np.random.Generator) -> np.ndarray:
    """Shuffler: randomly permute all messages."""
    msgs = np.array(all_messages, dtype=np.int32)
    rng.shuffle(msgs)
    return msgs


def analyzer(shuffled_messages: np.ndarray, n: int, d: int, k: int) -> np.ndarray:
    """Algorithm 6: A^H1 - analyzer for histogram protocol.

    Returns estimated frequencies (absolute counts).
    """
    counts = np.bincount(shuffled_messages, minlength=d)[:d].astype(np.float64)
    # Debias: subtract expected noise contribution per bin
    estimated = counts - n * k / (2 * d)
    return estimated


# ---------------------------------------------------------------------------
# Full protocol execution
# ---------------------------------------------------------------------------

def run_protocol_honest(
    data: np.ndarray,
    cfg: ProtocolConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Run the full honest protocol end-to-end (vectorized).

    Args:
        data: histogram counts, shape (d,)
        cfg: protocol configuration

    Returns:
        estimated: estimated histogram (absolute counts)
        msgs_per_user: empirical average messages per user
    """
    n, d, k, p = cfg.n, cfg.d, cfg.k, cfg.p

    # Expand histogram to per-user inputs
    user_inputs = np.repeat(np.arange(d), data.astype(int))
    assert len(user_inputs) == n, f"Expected {n} users, got {len(user_inputs)}"

    # Preprocessing
    assigned_bins, assigned_modes = preprocessing(n, d, k, rng)

    # Vectorized local randomizer
    # Each user sends: 1 real message + Bin(k, p_b) noise messages
    p_b = np.where(assigned_modes == 0, p, 1 - p)
    noise_counts = rng.binomial(k, p_b)
    msg_counts = 1 + noise_counts
    msgs_per_user = float(np.mean(msg_counts))

    # Build message array: real reports + noise
    # Real reports: each user sends their value
    real_msgs = user_inputs

    # Noise messages: each user sends noise_count copies of assigned_bin
    noise_msgs = np.repeat(assigned_bins, noise_counts)

    all_messages = np.concatenate([real_msgs, noise_msgs])

    # Shuffler
    rng.shuffle(all_messages)

    # Analyzer
    estimated = analyzer(all_messages, n, d, k)

    return estimated, msgs_per_user


def run_protocol_poisoned(
    data: np.ndarray,
    cfg: ProtocolConfig,
    m: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Run protocol with m randomly-selected corrupted users, each saturating
    its per-user message cap by sending k+1 copies of bin 0.

    NOTE: This is RANDOM-SELECTION + WORST-CASE-ACTION influence, NOT the
    full worst-case adversary influence of paper Sec. 3.2. The corrupted
    users are drawn uniformly at random from the n users (rather than chosen
    by a worst-case adversary), and each such user injects the full per-user
    message budget into bin 0 (the target). The true worst-case adversary
    would additionally select WHICH users to corrupt -- e.g., picking users
    whose true input is NOT bin 0, so that no honest contribution to the
    target bin is lost when those users' honest messages are replaced. For
    (approximately) uniform data over d bins, the random-selection estimate
    is approximately (1 - 1/d) of the worst-case influence (about 97.5% for
    d=40, > 99% for d >= 272); the empirical Infl(m) reported in Fig. 2 /
    Fig. 3 is therefore a lower bound on the worst-case, and both are
    upper-bounded by the theoretical bound 2(k+1)m/n in Theorem 7. The same
    rule applies to every baseline (see protocols/poisoning.py), so the
    cross-protocol comparison is unaffected.

    Returns:
        estimated: estimated histogram under attack
        msgs_per_user: empirical average messages per user (all users)
    """
    n, d, k, p = cfg.n, cfg.d, cfg.k, cfg.p

    user_inputs = np.repeat(np.arange(d), data.astype(int))

    # Random-corruption attack model (see docstring): corrupted set is drawn
    # uniformly at random rather than chosen by a worst-case adversary.
    corrupted = np.zeros(n, dtype=bool)
    corrupted[rng.choice(n, size=m, replace=False)] = True
    honest = ~corrupted

    # Preprocessing (still runs for all users)
    assigned_bins, assigned_modes = preprocessing(n, d, k, rng)

    # Honest users: vectorized local randomizer
    n_honest = int(honest.sum())
    p_b_honest = np.where(assigned_modes[honest] == 0, p, 1 - p)
    noise_counts_honest = rng.binomial(k, p_b_honest)
    msg_counts_honest = 1 + noise_counts_honest

    real_msgs_honest = user_inputs[honest]
    noise_msgs_honest = np.repeat(assigned_bins[honest], noise_counts_honest)

    # Corrupted users: each sends k+1 copies of bin 0
    corrupt_msgs = np.zeros(m * (k + 1), dtype=np.int32)
    msg_counts_corrupt = np.full(m, k + 1)

    all_messages = np.concatenate([real_msgs_honest, noise_msgs_honest, corrupt_msgs])
    all_msg_counts = np.concatenate([msg_counts_honest, msg_counts_corrupt])
    msgs_per_user = float(np.mean(all_msg_counts))

    # Shuffler
    rng.shuffle(all_messages)

    # Analyzer
    estimated = analyzer(all_messages, n, d, k)

    return estimated, msgs_per_user


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def experiment_accuracy(
    data: np.ndarray,
    cfg: ProtocolConfig,
    n_trials: int = 100,
    seed: int = 42,
) -> dict:
    """Measure MAE and messages/user over multiple trials."""
    rng = np.random.default_rng(seed)
    maes = []
    msg_counts = []

    for t in range(n_trials):
        estimated, msgs = run_protocol_honest(data, cfg, rng)
        mae = np.mean(np.abs(estimated - data))
        maes.append(mae)
        msg_counts.append(msgs)

    return {
        "mae_mean": np.mean(maes),
        "mae_std": np.std(maes),
        "msgs_per_user_mean": np.mean(msg_counts),
        "msgs_per_user_std": np.std(msg_counts),
        "k": cfg.k,
        "p": cfg.p,
    }


def experiment_poisoning(
    data: np.ndarray,
    cfg: ProtocolConfig,
    m_ratios: list,
    n_trials: int = 100,
    seed: int = 42,
) -> list:
    """Measure poisoning influence under varying corruption ratios.

    Implements the paper's definition (Section 3 / Theorem 7):
        Infl(m) = |E[f_hat] - E[f_hat^Adv]|_1
    i.e., the ell_1 distance between the EXPECTED honest and poisoned
    estimates. The expectation is approximated by averaging the estimator
    across n_trials independent runs.

    The attack realized here uses RANDOM corrupted-user selection (drawn
    uniformly from the n users) with each corrupted user saturating its
    per-user message cap by sending k+1 copies of bin 0. The message
    pattern is the worst-case message strategy, but the user selection is
    random rather than adversarial; the resulting Infl(m) is therefore a
    lower bound on the supremum in the paper's definition. For uniform
    data over d bins the gap is small (~1/d) and dominated by the m(k+1)
    term for the corruption ratios considered.

    For comparison we also report
      excess_l1_mean = E[|f_hat^Adv - f|_1] - E[|f_hat - f|_1],
    which mixes DP noise into the metric; Infl(m) is the metric used in the
    paper.
    """
    rng = np.random.default_rng(seed)
    results = []

    # E[f_hat] under honest protocol via online accumulation (O(d) memory).
    d = cfg.d
    honest_sum = np.zeros(d, dtype=np.float64)
    honest_l1s = []
    for _ in range(n_trials):
        est_h, _ = run_protocol_honest(data, cfg, rng)
        honest_sum += est_h
        honest_l1s.append(np.sum(np.abs(est_h - data)))
    mean_est_honest = honest_sum / n_trials
    honest_l1_mean = float(np.mean(honest_l1s))

    for ratio in m_ratios:
        m = int(np.ceil(cfg.n * ratio))
        poison_sum = np.zeros(d, dtype=np.float64)
        diff_l1_sum = 0.0
        diff_l1_sq_sum = 0.0
        poison_l1s = []
        for _ in range(n_trials):
            est_p, _ = run_protocol_poisoned(data, cfg, m, rng)
            poison_sum += est_p
            l1_p = float(np.sum(np.abs(est_p - mean_est_honest)))
            diff_l1_sum += l1_p
            diff_l1_sq_sum += l1_p ** 2
            poison_l1s.append(np.sum(np.abs(est_p - data)))

        mean_est_poison = poison_sum / n_trials

        # Infl(m) = ‖E[f_hat] − E[f_hat^Adv]‖_1
        infl_mean = float(np.sum(np.abs(mean_est_poison - mean_est_honest)))

        # Run-to-run std of ‖est_p − E[f_hat]‖_1 (not the formal Infl).
        var_per_trial = max(diff_l1_sq_sum / n_trials - (diff_l1_sum / n_trials) ** 2, 0.0)

        excess_l1_vals = np.array(poison_l1s) - honest_l1_mean
        results.append({
            "m_ratio": ratio,
            "m": m,
            "influence_mean": infl_mean,
            "influence_std": float(np.sqrt(var_per_trial)),
            "excess_l1_mean": float(np.mean(excess_l1_vals)),
            "excess_l1_std": float(np.std(excess_l1_vals)),
        })

    return results
