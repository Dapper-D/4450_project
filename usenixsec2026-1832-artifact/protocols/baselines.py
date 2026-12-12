"""Baseline shuffle-model histogram protocols.

Implements the analytical noise models from Table 2 baselines:
- CSUZZ (Cheu et al., EUROCRYPT 2019): per-bin randomized response
- BC (Balcer & Cheu, ITC 2020): per-bin blanket noise
- GKMP (Ghazi et al., PMLR 2020): negative-binomial noise
- CZ (Cheu & Zhilyaev, S&P 2022): fake users
- LWY (Luo et al., CCS 2022): blanket uniform noise
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BaselineResult:
    name: str
    n: int
    d: int
    epsilon: float
    delta: float
    mae_mean: float
    mae_std: float
    msgs_per_user: float
    msgs_per_user_std: float
    feasible: bool
    # Per-element 95th percentile of |est - true| within trial, averaged
    # across trials. Matches LWY's published Table 2 metric (see LWY repo
    # `reproduce_table2.py::quantile_errors`).
    p95: float = float("nan")
    # Protocol-specific calibration parameters (None if not applicable).
    rho: Optional[float] = None        # LWY blanket-noise rate (per-user mean)
    q: Optional[float] = None          # per-bit RR flip prob (CSUZZ, BC, CZ)
    proto_k: Optional[int] = None      # protocol-internal k (CZ: zero-vector fakes per user)


# ---------------------------------------------------------------------------
# CSUZZ (Cheu2019): per-bin randomized response
# ---------------------------------------------------------------------------

def csuzz_params(n: int, eps: float, delta: float) -> Tuple[float, bool]:
    """Compute lambda (total noise) for CSUZZ histogram.

    Per Cheu et al. 2019 (Section 6.2.2, footnote 4): changing one user's
    data can affect only two entries of the local histogram, so each bit-sum
    sub-protocol is calibrated to (eps/2, delta/2) to achieve overall
    (eps, delta)-DP via composition over the two affected bins.
    """
    eps0 = eps / 2.0
    delta0 = delta / 2.0
    L2 = math.log2(4 / delta0)
    threshold = math.sqrt(192 / n * L2)
    if eps0 > threshold:
        lam = 64 / eps0**2 * L2
    else:
        lam = n - eps0 * n**1.5 / math.sqrt(432 * L2)
    feasible = (0 < lam < n)
    return lam, feasible


def csuzz_run(data: np.ndarray, n: int, d: int, eps: float, delta: float,
              n_trials: int, rng: np.random.Generator) -> BaselineResult:
    """CSUZZ histogram with user-level simulation.

    Each user sends d randomized one-bit indicators (one per bin).
    Per-user message count is therefore exactly d in every realization.
    """
    lam, feasible = csuzz_params(n, eps, delta)
    if not feasible:
        return BaselineResult("CSUZZ", n, d, eps, delta, float("nan"), float("nan"),
                              float(d), 0.0, False)
    q = lam / (2 * n)
    maes = []
    p95s = []
    msgs_per_user_list = []
    for _ in range(n_trials):
        y = rng.binomial(data.astype(int), 1 - q) + rng.binomial(
            (n - data).astype(int), q)
        est = n / (n - lam) * (y - lam / 2)
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
        msgs_per_user_list.append(float(d))
    return BaselineResult("CSUZZ", n, d, eps, delta,
                          float(np.mean(maes)), float(np.std(maes)),
                          float(np.mean(msgs_per_user_list)),
                          float(np.std(msgs_per_user_list)), True,
                          p95=float(np.mean(p95s)),
                          q=float(q))


# ---------------------------------------------------------------------------
# BC (Balcer2020): per-bin blanket noise (binomial)
# ---------------------------------------------------------------------------

def bc_qb(n: int, d: int, eps: float, delta: float) -> Tuple[float, bool]:
    """Per-bin Bernoulli noise probability for BC histogram.

    Per Balcer & Cheu 2020 Theorem 3.2 Part i:
        "P_h,ist is (2*eps, 2*delta)-differentially private in the shuffled model."
    To achieve overall (eps, delta)-DP for the histogram, the per-bin sub-
    protocol must be calibrated to (eps/2, delta/2). Feeding (eps, delta)
    directly into the sub-protocol gives a (2*eps, 2*delta)-DP histogram.

    Sub-protocol formula (BC Theorem 3.1):
        q_b = 1 - 50 * ln(2/delta_0) / (eps_0^2 * n)
    with eps_0 = eps/2, delta_0 = delta/2.
    """
    eps0 = eps / 2.0
    delta0 = delta / 2.0
    qb = 1 - 50 * math.log(2 / delta0) / (eps0**2 * n)
    feasible = (0 < qb < 1)
    return qb, feasible


def bc_run(data: np.ndarray, n: int, d: int, eps: float, delta: float,
           n_trials: int, rng: np.random.Generator) -> BaselineResult:
    """BC histogram protocol with user-level simulation.

    Each user sends one real message of their value, plus, independently
    for each bin i in [d], an additional fake message of value i with
    probability q_b. The analyzer outputs Y_j - n * q_b for each bin j.

    Balcer & Cheu 2020 Theorem 3.1 specifies an additional output-truncation
    step (zero the estimate when |y|/n <= 1) intended for the
    sample-complexity regime n >= 100 ln(2/delta) / eps^2. We omit it so
    that the "noise-only" reporting reflects BC's intrinsic noise scale on
    datasets that sit near or below the threshold at small eps; the
    truncation and no-truncation analyzers agree once eps >= 1 on the
    datasets used here.
    """
    qb, feasible = bc_qb(n, d, eps, delta)
    if not feasible:
        return BaselineResult("BC", n, d, eps, delta, float("nan"), float("nan"),
                              float("nan"), float("nan"), False)
    maes = []
    p95s = []
    msgs_per_user_list = []
    for _ in range(n_trials):
        # Per-user: 1 real + Bin(d, qb) fake messages.
        fake_per_user = rng.binomial(d, qb, size=n)
        msgs_per_user_list.append(1.0 + float(np.mean(fake_per_user)))
        # Per-bin fake count: each of n users sends fake msg of bin i
        # with prob qb (Bernoulli, independent per (user,bin)).
        # Aggregate per-bin fake count is Bin(n, qb).
        fake_per_bin = rng.binomial(n, qb, size=d)
        # Debiased estimate: real count + fake count - expected fake count.
        est = data + fake_per_bin - n * qb
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
    return BaselineResult("BC", n, d, eps, delta,
                          float(np.mean(maes)), float(np.std(maes)),
                          float(np.mean(msgs_per_user_list)),
                          float(np.std(msgs_per_user_list)), True,
                          p95=float(np.mean(p95s)),
                          q=float(qb))


# ---------------------------------------------------------------------------
# GKMP (Ghazi2020): NB noise
# ---------------------------------------------------------------------------

def gkmp_params(n: int, d: int, eps: float, delta: float) -> dict:
    """Compute GKMP parameters."""
    gamma = 0.01
    eps1 = (1 - gamma) * eps / 2
    eps2 = gamma * eps / 2
    delta2 = delta / (2 * (math.exp(eps1) + 2 * math.exp(2 * eps1)))
    Delta = math.ceil(math.log(1 / delta2) / eps1)
    p = math.exp(-0.1 * eps2 / Delta)
    r = 50 * math.exp(eps2 / Delta) * math.log(1 / delta2)
    P1 = 1 - math.exp(-eps1)
    P3 = 1 - p
    return dict(eps1=eps1, eps2=eps2, delta2=delta2, Delta=Delta,
                p=p, r=r, P1=P1, P3=P3)


def gkmp_run(data: np.ndarray, n: int, d: int, eps: float, delta: float,
             n_trials: int, rng: np.random.Generator) -> BaselineResult:
    """GKMP histogram (Ghazi et al. 2020 D-distributed mechanism).

    Aggregate noise simulation (NOT message-level):
      - Per bin, signed noise = Z1 - Z2 with Z1, Z2 ~ NB(1, P1)
      - Z3 ~ NB(r, P3) contributes (Z3 +1's, Z3 -1's) to mask label parity;
        Z3 cancels in (+1 minus -1) so it does not affect accuracy.
      - Per-user message count = 1 + total fake/n  (variable, no hard cap).

    CAVEAT (do not use this routine inside the poisoning experiments):
    GKMP has no deterministic per-user message cap, so a corrupted user
    can inject an unbounded number of +1 messages to a target bin without
    being filtered. Reported MAE here is meaningful only for honest-user
    accuracy comparison; poisoning-influence plots that mix this protocol
    with capped-message protocols would not be apples-to-apples unless
    a cap is externally enforced.
    """
    p = gkmp_params(n, d, eps, delta)
    maes = []
    p95s = []
    msgs_per_user_list = []
    for _ in range(n_trials):
        Z1 = rng.negative_binomial(1, p["P1"], size=d)
        Z2 = rng.negative_binomial(1, p["P1"], size=d)
        Z3 = rng.negative_binomial(p["r"], p["P3"], size=d)
        est = data + (Z1 - Z2)
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
        total_fake = int(Z1.sum()) + int(Z2.sum()) + 2 * int(Z3.sum())
        msgs_per_user_list.append(1.0 + total_fake / n)
    return BaselineResult("GKMP", n, d, eps, delta,
                          float(np.mean(maes)), float(np.std(maes)),
                          float(np.mean(msgs_per_user_list)),
                          float(np.std(msgs_per_user_list)), True,
                          p95=float(np.mean(p95s)))


# ---------------------------------------------------------------------------
# CZ (Cheu2022): fake users
# ---------------------------------------------------------------------------

def cz_params(n: int, d: int, eps: float, delta: float) -> Tuple[int, float, bool]:
    """Compute (k, q) for CZ RFLIP per Cheu & Zhilyaev 2021 Theorem 3.4.

    The protocol's per-bin output is the column sum across n(k+1) RFLIP
    vectors (one real per user plus k zero-vector fakes per user). DP
    requires q satisfying v(1-v) >= c = 33/(5*n*(k+1)) * ((e^eps+1)/(e^eps-1))^2
    * log(4/delta), and the analyzer's correctness in Theorem 3.4 also
    requires q >= log(20*d) / (n*(k+1)) (the "q_tilde" lower bound).
    """
    ratio = (math.exp(eps) + 1) / (math.exp(eps) - 1)
    k_lower_a = 132 / 5 / n * ratio**2 * math.log(4 / delta)
    k_lower_b = 2 / n * math.log(20 * d) - 1
    k = max(math.ceil(max(k_lower_a, k_lower_b)), 1)
    # solve v(1-v) = c with c = 33/(5*n*k)*ratio^2*log(4/delta)
    c = 33 / (5 * n * k) * ratio**2 * math.log(4 / delta)
    if c >= 0.25:
        return k, 0.5, False  # no real solution with v<1/2
    disc = math.sqrt(1 - 4 * c)
    q_hat = (1 - disc) / 2  # smaller root of the privacy quadratic
    # Theorem 3.4 also requires q >= log(20*d) / (n*(k+1)) for the analyzer's
    # error bound to apply; honor this lower bound.
    q_tilde = math.log(20 * d) / (n * (k + 1))
    q = max(q_hat, q_tilde)
    feasible = (0 < q < 0.5)
    return k, q, feasible


def cz_run(data: np.ndarray, n: int, d: int, eps: float, delta: float,
           n_trials: int, rng: np.random.Generator) -> BaselineResult:
    """CZ RFLIP histogram simulation (Cheu & Zhilyaev 2022, Algorithm 1).

    Each user emits k+1 d-bit vectors:
      - 1 RFLIP applied to their true one-hot input x_i
      - k RFLIP applied to the all-zero vector (the "fake users")
    The analyzer (Algorithm 3) sums the j-th coordinate over all n*(k+1)
    vectors and de-biases by n*(k+1)*q.

    Per-bin total = Bin(f_j, 1-q) + Bin(n*(k+1) - f_j, q), so the variance
    carries a (k+1) factor from the k zero-vector RFLIPs (Cheu & Zhilyaev
    2022, Lemma 3.2 / Theorem 3.4).
    """
    k, q, feasible = cz_params(n, d, eps, delta)
    if not feasible:
        return BaselineResult("CZ", n, d, eps, delta, float("nan"), float("nan"),
                              float(k + 1), 0.0, False)
    maes = []
    p95s = []
    msgs_per_user_list = []
    data_int = data.astype(int)
    extra_zero_msgs = n * k  # n users, k zero-vector RFLIPs each
    for _ in range(n_trials):
        # Real users (n one-hot RFLIPs): bin j gets Bin(f_j, 1-q) + Bin(n-f_j, q)
        # Fake users' zero-vectors (n*k of them): bin j gets Bin(n*k, q)
        y = (
            rng.binomial(data_int, 1 - q)
            + rng.binomial((n - data_int) + extra_zero_msgs, q)
        )
        est = (y - n * (k + 1) * q) / (1 - 2 * q)
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
        msgs_per_user_list.append(float(k + 1))
    return BaselineResult("CZ", n, d, eps, delta,
                          float(np.mean(maes)), float(np.std(maes)),
                          float(np.mean(msgs_per_user_list)),
                          float(np.std(msgs_per_user_list)), True,
                          p95=float(np.mean(p95s)),
                          q=float(q), proto_k=int(k))


# ---------------------------------------------------------------------------
# LWY (Luo2022): blanket uniform noise
# ---------------------------------------------------------------------------

def _lwy_checker(n: int, mu: float, eps: float, delta: float) -> bool:
    """LWY's per-bucket privacy check, re-implemented in Python from their
    published Checker (github.com/hkustDB/SDPFE) and cross-checked against it.

    Worst case S \\cap S' = \\emptyset: check whether
        Pr[1 + X_1 >= exp(eps) * X_2] <= delta
    where X_1, X_2 ~ Bin(n, mu/n) iid.

    Following their Checker, we sum over x_2 in [0, n], set
    x_1 = ceil(exp(eps) * x_2 - 1) clamped to [0, n), and accumulate
    Pr[X_2 = x_2] * Pr[X_1 >= x_1]; matching their loop, terms with
    x_1 >= n are dropped (their loop breaks there, excluding x_1 = n).
    """
    from scipy.stats import binom
    if mu <= 0:
        return False
    para = mu / n
    if para >= 1:
        return False

    # Full-support sum over x_2 in [0, n] (matching the C++ for-loop bound).
    x2_vals = np.arange(n + 1)
    pmf_x2 = binom.pmf(x2_vals, n, para)

    # For each x_2: x_1 = ceil(exp(eps) * x_2 - 1), clamped at 0.
    exp_eps = math.exp(eps)
    x1_thresh = np.ceil(exp_eps * x2_vals - 1).astype(np.int64)
    x1_thresh = np.maximum(x1_thresh, 0)

    # Public code: break on x1 >= n -> exclude those terms (tail mass = 0 here,
    # NOT Pr[X_1 >= n]). Strictly faithful: mask x1 < n.
    valid = x1_thresh < n
    # Pr[X_1 >= t] = binom.sf(t - 1, n, para)
    tail = np.zeros_like(pmf_x2)
    tail[valid] = binom.sf(x1_thresh[valid] - 1, n, para)

    pro = float(np.sum(pmf_x2 * tail))
    return pro <= delta


def lwy_optimized_rho(n: int, b: int, eps: float, delta: float) -> float:
    """LWY's numerical noise-rate optimization (Remark after Theorem 3.1).

    Implements LWY's per-bucket Checker test (re-implemented from their
    public Search() routine), but with a widened search range so the test
    can be solved at small eps where LWY's published cap ``ri = 1000/n``
    (i.e., ``mu_max = 1000``) saturates and returns an under-calibrated rho
    that does not actually satisfy Checker. We widen to ``ri = 0.999`` (the
    Checker validity boundary ``para < 1``, equivalently ``mu < n``) so the
    binary search always returns the smallest rho that strictly passes the
    Checker test for the given (eps, delta). This is the apples-to-apples
    fair calibration: same Checker, same DP guarantee, both protocols
    (LWY P_FE1 and Ours P^H2) get the smallest rho that satisfies it.

    Note for reproducibility: LWY's public C++ code uses ri = 1000/n and
    therefore reports a saturated (under-calibrated) rho for small eps
    settings (e.g., eps=0.25 at n=1e5 needs mu ~ 1300 > 1000). Our widened
    search reports the rigorous calibration used in our comparison tables.
    """
    le = 0.0
    # Widen LWY's public-code cap ri = 1000/n to the Checker validity
    # boundary para < 1 (i.e., mu < n). This corrects the saturation seen
    # at small eps (mu > 1000) on the (eps, delta) regimes of Table 3.
    ri = 0.999
    prec = 0.1 / n

    while le + prec < ri:
        mi = (le + ri) * 0.5
        if _lwy_checker(n, mi * n, eps, delta):
            ri = mi
        else:
            le = mi

    mu = ri * n
    rho = mu * b / n
    return rho


def lwy_params(n: int, d: int, eps: float, delta: float,
               numerical: bool = True) -> Tuple[float, bool]:
    """Compute LWY's blanket-noise rate rho. When numerical=True (default),
    uses LWY's tight numerical search (Remark after Theorem 3.1); otherwise
    falls back to the closed-form upper bound used in Theorem 3.1's statement.

    LWY's PFE0/PFE1 supports any rho >= 0 via the extension noted between
    Lemma 3.2 and Lemma 3.5: each user sends floor(rho) guaranteed noises
    plus one extra noise with probability rho - floor(rho).
    """
    if numerical:
        p = lwy_optimized_rho(n, d, eps, delta)
    else:
        p = 32 * math.log(2 / delta) / eps**2 * d / n
    feasible = (p > 0)
    return p, feasible


def lwy_run(data: np.ndarray, n: int, d: int, eps: float, delta: float,
            n_trials: int, rng: np.random.Generator) -> BaselineResult:
    """LWY histogram with user-level simulation, supporting LWY's extension
    for p > 1 (floor(p) guaranteed noises + Ber(p - floor(p)) extra per user).

    Per-user expected message count is 1 + p; the "1+O(1)" property
    advertised by LWY holds only when p <= 1.
    """
    p, feasible = lwy_params(n, d, eps, delta)
    if not feasible:
        return BaselineResult("LWY", n, d, eps, delta, float("nan"), float("nan"),
                              float("nan"), float("nan"), False)
    p_floor = int(math.floor(p))
    p_frac = p - p_floor
    maes = []
    p95s = []
    msgs_per_user_list = []
    for _ in range(n_trials):
        # Each user sends p_floor guaranteed noises plus Ber(p_frac) extra
        n_extra = int(rng.binomial(n, p_frac))
        n_fakes_total = n * p_floor + n_extra
        msgs_per_user_list.append(1.0 + n_fakes_total / n)
        # Fake messages distributed uniformly over [d]
        if n_fakes_total > 0:
            fake_samples = rng.integers(0, d, size=n_fakes_total)
            fake_counts = np.bincount(fake_samples, minlength=d)
        else:
            fake_counts = np.zeros(d, dtype=int)
        est = data + fake_counts - n * p / d
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
    return BaselineResult("LWY", n, d, eps, delta,
                          float(np.mean(maes)), float(np.std(maes)),
                          float(np.mean(msgs_per_user_list)),
                          float(np.std(msgs_per_user_list)), True,
                          p95=float(np.mean(p95s)),
                          rho=float(p))

