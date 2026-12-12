"""Baseline poisoning-influence simulation.

For each (dataset, baseline protocol, eps, m/n) cell, simulate the
empirical poisoning influence under a random-selection + worst-case-action
attack: m users are sampled uniformly at random from the n total users,
and each sampled user emits the maximum permitted number of in-domain
messages, all targeted at bin 0.

This is a LOWER BOUND on the worst-case Infl(m) defined in Sec. 3.2 of
the paper, which supremes over all adversary strategies including the
choice of WHICH users to corrupt. A true worst-case adversary would
additionally pick users whose true input is NOT bin 0, so that no honest
contribution to the target bin is lost when those users are replaced.
For (approximately) uniform data over d bins, the random-selection
estimate is about (1 - 1/d) of the worst-case influence: roughly 97.5%
for d=40 (City) and above 99% for d>=272 (Fire, Occupation). The same
random-selection + worst-case-action rule is applied identically to every
baseline, so the cross-protocol comparisons in Fig. 2 / Fig. 3 are
unaffected. The paper's Infl(m) bound (Theorem 7) is an UPPER BOUND, so
both empirical and theoretical bounds bracket the true worst-case.

Influence is reported as the empirical L1 deviation of the estimated
histogram from the true histogram, normalized by n (divided by the number
of users) so the plot units match Fig. 2 of the paper.
"""

import argparse
import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from .baselines import (
    bc_qb,
    csuzz_params,
    cz_params,
    gkmp_params,
    lwy_params,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

EPSILONS = [0.25, 0.5, 0.75, 1.0]
M_RATIOS = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3]
N_TRIALS = 100
DELTA = 1e-6


def _l1_div_n(est: np.ndarray, true_data: np.ndarray, n: int) -> float:
    return float(np.sum(np.abs(est - true_data)) / n)


def _corrupted_split(data: np.ndarray, n: int, m: int,
                     rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Sample m corrupted users uniformly; return (honest_counts, corrupted_counts)."""
    user_inputs = np.repeat(np.arange(len(data)), data.astype(int))
    corrupt_idx = rng.choice(n, size=m, replace=False)
    corrupted_counts = np.bincount(user_inputs[corrupt_idx], minlength=len(data))
    honest_counts = data - corrupted_counts
    return honest_counts, corrupted_counts


# ---------------------------------------------------------------------------
# CSUZZ: each user sends d indicators; corrupted user sends d "1"s of bin 0.
# ---------------------------------------------------------------------------
def csuzz_poison(data, n, d, eps, m, rng):
    lam, feasible = csuzz_params(n, eps, DELTA)
    if not feasible:
        return float("nan")
    q = lam / (2 * n)
    honest, _ = _corrupted_split(data, n, m, rng)
    n_h = n - m
    y = rng.binomial(honest.astype(int), 1 - q) + rng.binomial(
        (n_h - honest).astype(int), q)
    # Corrupted users each send d "1"s, all targeted at bin 0
    y[0] += m * d
    est = n / (n - lam) * (y - lam / 2)
    return _l1_div_n(est, data, n)


# ---------------------------------------------------------------------------
# BC: each user sends 1 real + Bin(d, q_b) fakes; corrupted sends 1+d to bin 0.
# ---------------------------------------------------------------------------
def bc_poison(data, n, d, eps, m, rng):
    qb, feasible = bc_qb(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    honest, _ = _corrupted_split(data, n, m, rng)
    n_h = n - m
    fake_per_bin = rng.binomial(n_h, qb, size=d)
    y = honest + fake_per_bin
    # Corrupted users each send (1+d) messages all of value 0
    y[0] += m * (1 + d)
    # Analyzer (unaware of corruption) subtracts n*qb, matching the standard
    # honest-run debiasing in baselines.bc_run. Using n_h*qb here would
    # otherwise hide the negative bias the analyzer pays on non-target bins
    # when corrupted users withhold their honest fakes.
    est = y - n * qb
    return _l1_div_n(est, data, n)


# ---------------------------------------------------------------------------
# CZ (Cheu & Zhilyaev, S&P 2022, Algorithm 1 RFLIP, output in
# ({0,1}^d)^{k+1}): each user emits 1 RFLIP of their one-hot input and k
# RFLIPs of the all-zero vector. Per bin j the honest count is
#   Bin(f_j, 1-q) + Bin((n - f_j) + n*k, q),
# where the +n*k term comes from the k zero-vector RFLIPs per user.
# Analyzer (Algorithm 3 of [Cheu & Zhilyaev]) divides by (1 - 2q) after
# subtracting the expected total fake mass n*(k+1)*q. A corrupted user can
# submit (k+1) all-ones vectors, contributing (k+1) to *every* bin.
# ---------------------------------------------------------------------------
def cz_poison(data, n, d, eps, m, rng):
    k, q, feasible = cz_params(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    honest, _ = _corrupted_split(data, n, m, rng)
    n_h = n - m
    honest_int = honest.astype(int)
    # Honest users' one-hot + k zero-vector RFLIPs:
    #   bin j gets Bin(f_j, 1-q) + Bin((n_h - f_j) + n_h*k, q).
    y = (
        rng.binomial(honest_int, 1 - q)
        + rng.binomial((n_h - honest_int) + n_h * k, q)
    )
    # Corrupted users each send (k+1) all-ones vectors -> every bin +m*(k+1).
    y += m * (k + 1)
    # Analyzer is calibrated for n users emitting n*(k+1) RFLIPs total.
    est = (y - n * (k + 1) * q) / (1 - 2 * q)
    return _l1_div_n(est, data, n)


# ---------------------------------------------------------------------------
# LWY: each user sends 1 real + Ber(p) fake; corrupted sends 2 to bin 0.
# ---------------------------------------------------------------------------
def lwy_poison(data, n, d, eps, m, rng):
    """Poisoning influence for LWY with extension supporting p > 1.

    Honest users send 1 real + floor(p) guaranteed fakes + Ber(p - floor(p))
    extra fake per LWY's extension noted in Sec. 3.3. The per-user message
    cap (worst-case allowed by protocol syntax) is 1 real + floor(p) + 1 =
    2 + floor(p); corrupted users send that maximum, all targeted at bin 0.
    """
    p, feasible = lwy_params(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    honest, _ = _corrupted_split(data, n, m, rng)
    n_h = n - m
    p_floor = int(math.floor(p))
    p_frac = p - p_floor
    # Honest users: 1 real + p_floor guaranteed + Ber(p_frac) extra fakes
    n_extra = int(rng.binomial(n_h, p_frac))
    n_fakes_total = n_h * p_floor + n_extra
    fake_counts = np.zeros(d, dtype=int)
    if n_fakes_total > 0:
        fake_samples = rng.integers(0, d, size=n_fakes_total)
        fake_counts = np.bincount(fake_samples, minlength=d)
    y = honest + fake_counts
    # Corrupted users each send 2+floor(p) messages (max allowed), all to bin 0
    y[0] += m * (2 + p_floor)
    est = y - n * p / d
    return _l1_div_n(est, data, n)


# ---------------------------------------------------------------------------
# GKMP: NB noise added per bin; corrupted users can send unbounded msgs
# (no per-user limit). Influence is essentially unbounded by repetition,
# so we deliberately do not include GKMP in the figure (matches paper text).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Ours (Theorem 7): each user sends at most k+1 messages; corrupted sends
# k+1 copies of bin 0.
# ---------------------------------------------------------------------------
_ours_cache: dict = {}


def _ours_cfg(n: int, d: int, eps: float):
    """Cache (k, p, cfg) per (n, d, eps) to avoid recomputing PMFs."""
    from .small_domain import ProtocolConfig, compute_k_and_p
    key = (n, d, eps)
    if key not in _ours_cache:
        k, p = compute_k_and_p(n, d, eps, DELTA)
        cfg = ProtocolConfig(n=n, d=d, epsilon=eps, delta=DELTA, p=p, k=k)
        _ours_cache[key] = cfg
    return _ours_cache[key]


def ours_poison(data, n, d, eps, m, rng):
    from .small_domain import run_protocol_poisoned
    cfg = _ours_cfg(n, d, eps)
    est, _ = run_protocol_poisoned(data, cfg, m, rng)
    return _l1_div_n(est, data, n)


# ---------------------------------------------------------------------------
# Honest baseline (no corruption) for subtracting natural MAE.
# ---------------------------------------------------------------------------
def csuzz_honest(data, n, d, eps, rng):
    lam, feasible = csuzz_params(n, eps, DELTA)
    if not feasible:
        return float("nan")
    q = lam / (2 * n)
    y = rng.binomial(data.astype(int), 1 - q) + rng.binomial(
        (n - data).astype(int), q)
    est = n / (n - lam) * (y - lam / 2)
    return _l1_div_n(est, data, n)


def bc_honest(data, n, d, eps, rng):
    qb, feasible = bc_qb(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    noise = rng.binomial(n, qb, size=d) - n * qb
    est = data + noise
    return _l1_div_n(est, data, n)


def cz_honest(data, n, d, eps, rng):
    k, q, feasible = cz_params(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    data_int = data.astype(int)
    # Per bin j: Bin(f_j, 1-q) [one-hot RFLIPs] + Bin((n - f_j) + n*k, q)
    # [non-target one-hot RFLIPs + k*n zero-vector RFLIPs total].
    y = (
        rng.binomial(data_int, 1 - q)
        + rng.binomial((n - data_int) + n * k, q)
    )
    est = (y - n * (k + 1) * q) / (1 - 2 * q)
    return _l1_div_n(est, data, n)


def lwy_honest(data, n, d, eps, rng):
    p, feasible = lwy_params(n, d, eps, DELTA)
    if not feasible:
        return float("nan")
    # LWY extension: each user sends floor(p) guaranteed + Ber(p - floor(p))
    p_floor = int(math.floor(p))
    p_frac = p - p_floor
    n_extra = int(rng.binomial(n, p_frac))
    n_noise_total = n * p_floor + n_extra
    samples = rng.integers(0, d, size=n_noise_total)
    noise_counts = np.bincount(samples, minlength=d)
    est = data + noise_counts - n * p / d
    return _l1_div_n(est, data, n)


def ours_honest(data, n, d, eps, rng):
    from .small_domain import run_protocol_honest
    cfg = _ours_cfg(n, d, eps)
    est, _ = run_protocol_honest(data, cfg, rng)
    return _l1_div_n(est, data, n)


PROTOCOLS = {
    "CSUZZ": (csuzz_poison, csuzz_honest),
    "BC":    (bc_poison,    bc_honest),
    "CZ":    (cz_poison,    cz_honest),
    "LWY":   (lwy_poison,   lwy_honest),
    "Ours":  (ours_poison,  ours_honest),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Figure 2 / Figure 3 (poisoning-influence comparison).")
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast smoke test (Fire only, eps=1.0, m/n in {0.01,0.1,0.3}, 5 trials, "
             "~1-2 min) that writes results/quick/poisoning_quick.csv and leaves "
             "the frozen full-run CSV untouched. Omit for the full reproduction.")
    args = parser.parse_args()

    artifact_root = Path(__file__).resolve().parent.parent
    data_dir = artifact_root / "data"
    results_dir = artifact_root / "results"

    if args.quick:
        dataset_files = {"Fire": "fire.csv"}
        epsilons = [1.0]
        m_ratios = [0.01, 0.1, 0.3]
        n_trials = 5
        results_dir = results_dir / "quick"
        out_name = "poisoning_quick.csv"
        logger.info("[--quick] Fire / eps=1.0 / m/n in {0.01,0.1,0.3} / 5 trials "
                    "-> results/quick/poisoning_quick.csv")
    else:
        dataset_files = {"City": "city.csv", "Fire": "fire.csv",
                         "Occupation": "occupation.csv"}
        epsilons = list(EPSILONS)
        m_ratios = list(M_RATIOS)
        n_trials = N_TRIALS
        out_name = "poisoning_baselines.csv"
    results_dir.mkdir(parents=True, exist_ok=True)

    datasets = {name: np.loadtxt(data_dir / fn, delimiter=",")
                for name, fn in dataset_files.items()}

    rows = []
    for dataset_name, data in datasets.items():
        d = len(data)
        n = int(data.sum())
        logger.info(f"\n=== {dataset_name} d={d} n={n} ===")
        for eps in epsilons:
            for proto_name, (poison_fn, honest_fn) in PROTOCOLS.items():
                # Honest baseline (mean L1 deviation without corruption)
                rng = np.random.default_rng(42)
                honest_l1s = []
                for _ in range(n_trials):
                    val = honest_fn(data, n, d, eps, rng)
                    if math.isnan(val):
                        break
                    honest_l1s.append(val)
                honest_mean = float(np.mean(honest_l1s)) if honest_l1s else float("nan")

                for ratio in m_ratios:
                    m = int(np.ceil(n * ratio))
                    rng = np.random.default_rng(43)
                    poison_l1s = []
                    for _ in range(n_trials):
                        val = poison_fn(data, n, d, eps, m, rng)
                        if math.isnan(val):
                            break
                        poison_l1s.append(val)
                    if not poison_l1s:
                        influence_mean = float("nan")
                        influence_std = float("nan")
                    else:
                        deltas = np.array(poison_l1s) - honest_mean
                        influence_mean = float(np.mean(deltas))
                        influence_std = float(np.std(deltas))

                    logger.info(
                        f"  {proto_name:>5s} eps={eps:.2f} m/n={ratio:.3f} "
                        f"influence={influence_mean:.4f}+/-{influence_std:.4f}"
                    )
                    rows.append({
                        "dataset": dataset_name, "d": d, "n": n,
                        "protocol": proto_name, "epsilon": eps,
                        "m_ratio": ratio, "m": m,
                        "honest_l1_mean": round(honest_mean, 6) if not math.isnan(honest_mean) else None,
                        "influence_mean": round(influence_mean, 6) if not math.isnan(influence_mean) else None,
                        "influence_std": round(influence_std, 6) if not math.isnan(influence_std) else None,
                    })

    output_path = results_dir / out_name
    with open(output_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
