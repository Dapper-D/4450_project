"""Reproduce paper Table 2 (small-domain MAE + Msgs/user) and Appendix E.1
(MAE $\\pm$ SD + bit-level cost).

Runs all 6 protocols (CSUZZ, BC, GKMP, CZ, LWY, Ours) on the three small-domain
datasets (City, Fire, Occupation) at six privacy levels and writes a single CSV
that feeds both the main-text table and the appendix table.

Usage (from the artifact directory):
    PYTHONPATH=. python reproduce/table2.py

Output: ../results/table2_with_p95.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from protocols.small_domain import (  # noqa: E402
    ProtocolConfig, compute_k_and_p, run_protocol_honest,
)
from protocols.baselines import (  # noqa: E402
    bc_run, csuzz_run, cz_run, gkmp_run, lwy_run,
)


def _ours_run(data, n, d, eps, delta, n_trials=100, seed=2026):
    """Honest-execution MAE / 95-percentile / msgs-per-user for our P^{H1}."""
    k, p = compute_k_and_p(n, d, eps, delta)
    cfg = ProtocolConfig(n=n, d=d, k=k, p=p, epsilon=eps, delta=delta)
    maes, p95s, msgs_list = [], [], []
    for r in range(n_trials):
        rng = np.random.default_rng(seed * 10000 + r)
        est, m = run_protocol_honest(data, cfg, rng)
        err = np.abs(est - data)
        maes.append(float(np.mean(err)))
        p95s.append(float(np.percentile(err, 95)))
        msgs_list.append(float(m))
    return {
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "p95": float(np.mean(p95s)),
        "msgs_mean": float(np.mean(msgs_list)),
        "k": k, "p": p,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce Table 2 (small-domain MAE + Msgs/user) and "
                    "Appendix E.1.")
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast smoke test (City only, eps=1.0, 5 trials, ~1 min) that "
             "writes results/quick/table2_quick.csv and leaves the frozen "
             "full-run CSV untouched. Omit for the full Table 2 reproduction.")
    args = parser.parse_args()

    artifact_root = Path(__file__).resolve().parent.parent
    data_dir = artifact_root / "data"

    if args.quick:
        datasets = [("City", "city.csv")]
        eps_list = [1.0]
        n_trials = 5
        out_dir = artifact_root / "results" / "quick"
        out_name = "table2_quick.csv"
        print("[--quick] City / eps=1.0 / 5 trials -> results/quick/table2_quick.csv", flush=True)
    else:
        datasets = [
            ("City", "city.csv"),
            ("Fire", "fire.csv"),
            ("Occupation", "occupation.csv"),
        ]
        eps_list = [0.25, 0.5, 0.75, 1.0, 2.0, 3.0]
        n_trials = 100
        out_dir = artifact_root / "results"
        out_name = "table2_with_p95.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    delta = 1e-6
    ours_seed = 2026           # per-trial seed = ours_seed * 10000 + trial_idx
    baseline_seed = 42         # single rng per (dataset, eps, protocol)

    rows = []
    print(f"{'dataset':>11s} | {'eps':>5s} | {'protocol':>8s} | {'MAE':>10s} | {'p95':>8s} | {'msgs':>9s}", flush=True)
    print("-" * 80, flush=True)

    for name, filename in datasets:
        data = np.loadtxt(data_dir / filename, delimiter=",").astype(np.float64)
        d = len(data)
        n = int(data.sum())
        for eps in eps_list:
            t0 = time.time()
            r = _ours_run(data, n, d, eps, delta, n_trials=n_trials, seed=ours_seed)
            print(f"{name:>11s} | {eps:>5.2f} | {'Ours':>8s} | {r['mae_mean']:>5.2f}+/-{r['mae_std']:.2f} | {r['p95']:>8.2f} | {r['msgs_mean']:>9.2f}   ({time.time()-t0:.1f}s)", flush=True)
            rows.append({"dataset": name, "n": n, "d": d, "eps": eps,
                         "protocol": "Ours",
                         "mae_mean": r['mae_mean'], "mae_std": r['mae_std'],
                         "p95": r['p95'], "msgs": r['msgs_mean'],
                         "seed": ours_seed,
                         "k": r['k'], "p": r['p'],
                         "rho": None, "q": None, "proto_k": None})

            for proto_name, runner in [
                ("LWY", lwy_run), ("CSUZZ", csuzz_run), ("BC", bc_run),
                ("CZ", cz_run), ("GKMP", gkmp_run),
            ]:
                t0 = time.time()
                rng = np.random.default_rng(baseline_seed)
                res = runner(data, n, d, eps, delta, n_trials, rng)
                if res.feasible:
                    print(f"{name:>11s} | {eps:>5.2f} | {proto_name:>8s} | {res.mae_mean:>5.2f}+/-{res.mae_std:.2f} | {res.p95:>8.2f} | {res.msgs_per_user:>9.2f}   ({time.time()-t0:.1f}s)", flush=True)
                else:
                    print(f"{name:>11s} | {eps:>5.2f} | {proto_name:>8s} | infeasible", flush=True)
                rows.append({"dataset": name, "n": n, "d": d, "eps": eps,
                             "protocol": proto_name,
                             "mae_mean": res.mae_mean, "mae_std": res.mae_std,
                             "p95": res.p95, "msgs": res.msgs_per_user,
                             "seed": baseline_seed,
                             "k": None, "p": None,
                             "rho": res.rho, "q": res.q, "proto_k": res.proto_k})

    # Order rows to match paper Table 2: by dataset, then eps, then protocol
    # in the table's column order. Reordering only; values are unchanged.
    dataset_rank = {"City": 0, "Fire": 1, "Occupation": 2}
    proto_rank = {"CSUZZ": 0, "BC": 1, "GKMP": 2, "CZ": 3, "LWY": 4, "Ours": 5}
    rows.sort(key=lambda row: (dataset_rank.get(row["dataset"], 99),
                               float(row["eps"]),
                               proto_rank.get(row["protocol"], 99)))

    csv_path = out_dir / out_name
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {csv_path}", flush=True)


if __name__ == "__main__":
    main()
