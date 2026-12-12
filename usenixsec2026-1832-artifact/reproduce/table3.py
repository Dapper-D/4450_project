"""Reproduce paper Table 3 (large-domain matched-d_h comparison on AOL).

Runs both LWY's P_FE1 and our compressed-histogram protocol P^{H2} at the
SAME hashed sub-domain size d_h = b, so the hash-induced collision bias is
identical and the per-bucket noise design is the only remaining difference.

Two b values follow LWY's recommended c=1 and c=3 operating points:
  - b = n / ln(n)     (LWY c=1, ~8685 for n=10^5)
  - b = n / ln^3(n)   (LWY c=3, ~65 for n=10^5)

Both protocols are fresh-seed (each message carries an independent 2-universal
hash seed). Per-element 95% error is computed without zeroing, matching LWY's
Table 2 convention.

Usage:
    PYTHONPATH=. python reproduce/table3.py

Output: ../results/aol_matched_b.csv
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from protocols.large_domain import (  # noqa: E402
    compressed_histogram_simulate,
    compute_compressed_params,
    lwy_simulate,
)
from protocols.baselines import lwy_optimized_rho  # noqa: E402


def _mean_or_nan(arr):
    arr = np.array(arr, dtype=float)
    if np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _p95_over_elements(err: np.ndarray) -> float:
    """95% quantile over elements in d (per LWY's Table 2 metric)."""
    sorted_err = np.sort(err)
    d = err.shape[0]
    idx = max(0, int(round(0.95 * d)) - 1)
    return float(sorted_err[idx])


def run_at_matched_b(
    true_hist: np.ndarray,
    n: int, d: int, b: int,
    epsilon: float, delta: float,
    c_for_lwy: float,
    n_trials: int = 100,
    seed: int = 42,
) -> dict:
    """Run Ours at d_h=b and LWY at b. Returns MAE, 95% per-element error,
    msgs/user, and full calibration parameters for both protocols."""
    rng = np.random.default_rng(seed)

    cfg = compute_compressed_params(n, d, b, epsilon, delta)
    our_maes, our_p95s, our_msgs = [], [], []
    for _ in range(n_trials):
        est, msgs = compressed_histogram_simulate(true_hist, cfg, rng)
        err = np.abs(est - true_hist)
        our_maes.append(float(np.mean(err)))
        our_p95s.append(_p95_over_elements(err))
        our_msgs.append(msgs)

    lwy_maes, lwy_p95s, lwy_msgs_list = [], [], []
    for _ in range(n_trials):
        est, msgs = lwy_simulate(true_hist, n, d, epsilon, delta, c=c_for_lwy, rng=rng)
        if np.isnan(msgs):
            lwy_maes.append(np.nan)
            lwy_p95s.append(np.nan)
            lwy_msgs_list.append(np.nan)
        else:
            err = np.abs(est - true_hist)
            lwy_maes.append(float(np.mean(err)))
            lwy_p95s.append(_p95_over_elements(err))
            lwy_msgs_list.append(msgs)

    try:
        lwy_rho = float(lwy_optimized_rho(n, b, epsilon, delta))
    except Exception:
        lwy_rho = float("nan")

    return {
        "n": n, "d": d, "epsilon": epsilon, "delta": delta,
        "n_trials": n_trials, "seed": seed,
        "b": b,                              # matched hashed sub-domain d_h
        # Ours (Algorithm 7 / Theorem 8) parameters
        "our_k": cfg.k,
        "our_gamma": round(cfg.gamma, 6),
        "our_rho": round(cfg.rho, 6),        # effective dummy rate = gamma * k / 2
        "our_mu": round(cfg.mu, 6),          # per-bucket noise mean = n * rho / d_h
        "our_p": cfg.p,
        # Ours metrics
        "our_mae": round(float(np.mean(our_maes)), 3),
        "our_p95": round(float(np.mean(our_p95s)), 2),
        "our_msgs": round(float(np.mean(our_msgs)), 3),
        # LWY parameters
        "lwy_c": c_for_lwy,
        "lwy_rho": round(lwy_rho, 6) if not np.isnan(lwy_rho) else float("nan"),
        # LWY metrics
        "lwy_mae": round(_mean_or_nan(lwy_maes), 3),
        "lwy_p95": round(float(np.nanmean(lwy_p95s)), 2) if not np.all(np.isnan(lwy_p95s)) else float("nan"),
        "lwy_msgs": round(_mean_or_nan(lwy_msgs_list), 3),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce Table 3 (large-domain matched-d_h on AOL).")
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast smoke test (small d_h only, eps=1.0, 5 trials, ~1-2 min) that "
             "writes results/quick/table3_quick.csv and leaves the frozen "
             "full-run CSV untouched. Omit for the full Table 3 reproduction.")
    args = parser.parse_args()

    artifact_root = Path(__file__).resolve().parent.parent
    data_dir = artifact_root / "data"

    if args.quick:
        epsilons = [1.0]
        n_trials = 5
        results_dir = artifact_root / "results" / "quick"
        out_name = "table3_quick.csv"
    else:
        epsilons = [0.25, 0.5, 0.75, 1.0, 2.0, 3.0]
        n_trials = 100
        results_dir = artifact_root / "results"
        out_name = "aol_matched_b.csv"
    results_dir.mkdir(parents=True, exist_ok=True)

    n_users = 100_000
    delta = 1e-10

    aol_path = data_dir / "aol_3char_hist.npz"
    if not aol_path.exists():
        sys.exit(f"ERROR: AOL data not found at {aol_path}")

    aol_data = np.load(aol_path)
    aol_d = int(aol_data["d"])
    aol_n_total = int(aol_data["n"])
    aol_hist = np.zeros(aol_d, dtype=np.float64)
    aol_hist[aol_data["indices"]] = aol_data["counts"]

    rng_aol = np.random.default_rng(42)
    if aol_n_total > n_users:
        probs = aol_hist / aol_hist.sum()
        aol_hist_sub = rng_aol.multinomial(n_users, probs).astype(np.float64)
    else:
        aol_hist_sub = aol_hist
    n_aol = int(aol_hist_sub.sum())

    # LWY's two operating points: b = n / ln^c(n), c in {1, 3}, with natural log.
    log_n = math.log(n_aol)
    b1 = max(2, int(n_aol / log_n))         # LWY c=1, ~8685 for n=10^5
    b3 = max(2, int(n_aol / log_n ** 3))    # LWY c=3, ~65 for n=10^5

    print(f"AOL matched-b comparison: n={n_aol}, d={aol_d}, delta={delta}")
    print(f"  d_h1 (LWY c=1 op point): {b1}")
    print(f"  d_h3 (LWY c=3 op point): {b3}")
    print("=" * 130)
    print(f"{'d_h':>6s} | {'eps':>5s} | {'our_k':>5s} | {'our_MAE':>9s} | {'our_p95':>8s} | {'our_msg':>9s} | {'LWY_MAE':>9s} | {'LWY_p95':>8s} | {'LWY_msg':>9s}")
    print("-" * 130)

    # --quick uses only the small d_h operating point (b3); the large one (b1)
    # dominates runtime, so dropping it keeps the smoke test fast.
    b_points = [(b3, 3.0)] if args.quick else [(b1, 1.0), (b3, 3.0)]
    if args.quick:
        print(f"[--quick] d_h={b3} / eps=1.0 / 5 trials -> results/quick/table3_quick.csv", flush=True)

    all_rows = []
    for b, c_for_lwy in b_points:
        for eps in epsilons:
            t0 = time.time()
            res = run_at_matched_b(aol_hist_sub, n_aol, aol_d, b, eps, delta, c_for_lwy, n_trials=n_trials)
            elapsed = time.time() - t0
            print(f"{res['b']:>6d} | {eps:>5.2f} | {res['our_k']:>5d} | "
                  f"{res['our_mae']:>9.3f} | {res['our_p95']:>8.2f} | {res['our_msgs']:>9.3f} | "
                  f"{res['lwy_mae']:>9.3f} | {res['lwy_p95']:>8.2f} | {res['lwy_msgs']:>9.3f}   ({elapsed:.1f}s)", flush=True)
            all_rows.append(res)

    out_csv = results_dir / out_name
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nResults saved to {out_csv}")


if __name__ == "__main__":
    main()
