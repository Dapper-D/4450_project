# Result Files

The three CSVs in this directory are the canonical outputs that feed the
tables and figures of the paper. They are produced by the corresponding
scripts in `../reproduce/`.

The frozen CSVs shipped with the artifact were used as-is in the
paper. Re-running on the pinned versions reproduces them bit-for-bit;
any other NumPy ≥ 1.26 reproduces them to within ~0.1% on MAE
(see *Determinism and Random Seeds* in `../README.md`).


## `table2_with_p95.csv`

Feeds Table 2 in the main text and Appendix E.1 (full paper only).

Rows are ordered to match Table 2 in the paper: by `dataset`
(City, Fire, Occupation), then `eps`, then `protocol` in the table's
column order (CSUZZ, BC, GKMP, CZ, LWY, Ours). Every run uses δ = 1e-6 and
100 trials.

| Column        | Description                                                 |
|---------------|-------------------------------------------------------------|
| `dataset`     | One of `City`, `Fire`, `Occupation`                         |
| `n`, `d`      | Dataset size and domain                                     |
| `eps`         | Privacy parameter ε                                         |
| `protocol`    | `CSUZZ`, `BC`, `GKMP`, `CZ`, `LWY`, or `Ours`               |
| `mae_mean`    | Mean per-bin MAE in absolute counts                         |
| `mae_std`     | Sample standard deviation of MAE across runs                |
| `p95`         | Mean per-element 95th percentile of per-bin error           |
| `msgs`        | Mean messages per honest user                               |
| `seed`        | Base RNG seed (`2026` for Ours, `42` for baselines)         |
| `k`, `p`      | Ours-specific: per-user noise trials, success probability   |
| `rho`         | LWY-specific: continuous noise rate (empty for non-LWY)     |
| `q`           | CSUZZ/BC/CZ-specific: per-bit RR flip probability           |
| `proto_k`     | CZ-specific: internal `k` (number of zero-vector RFLIPs)    |


## `aol_matched_b.csv`

Feeds Table 3.

| Column        | Description                                                 |
|---------------|-------------------------------------------------------------|
| `n`, `d`      | AOL size (`100,000`) and full domain (`2^24`)               |
| `epsilon`     | Privacy parameter ε                                         |
| `delta`       | Privacy parameter δ (1e-10)                                 |
| `n_trials`    | Number of independent runs (100)                            |
| `seed`        | RNG seed (42)                                               |
| `b`           | Matched hashed sub-domain size `d_h`                        |
| `our_k`       | Ours: integer per-user noise-trial count                    |
| `our_gamma`   | Ours: thinning parameter γ ∈ (0, 1]                          |
| `our_rho`     | Ours: effective dummy rate γk/2                              |
| `our_mu`      | Ours: per-bucket noise mean `n·γk/(2·d_h)`                  |
| `our_p`       | Ours: success probability (0.5)                              |
| `our_mae`     | Ours: mean MAE in absolute counts                            |
| `our_p95`     | Ours: mean per-element 95th percentile of per-bin error      |
| `our_msgs`    | Ours: mean messages per honest user (`1 + γk/2`)             |
| `lwy_c`       | LWY operating point (`1.0` or `3.0` corresponding to b ≈ n/ln(n) or n/ln³(n)) |
| `lwy_rho`     | LWY: continuous noise rate from its Checker                  |
| `lwy_mae`     | LWY: mean MAE                                                |
| `lwy_p95`     | LWY: mean per-element 95th percentile                        |
| `lwy_msgs`    | LWY: mean messages per honest user (`1 + ρ`)                 |


## `poisoning_baselines.csv`

Feeds Figure 2 (Fire panels in main text) and Figure 3 (Appendix E.2 full
grid; full paper only).

| Column            | Description                                              |
|-------------------|----------------------------------------------------------|
| `dataset`         | One of `City`, `Fire`, `Occupation`                      |
| `d`, `n`          | Domain size and dataset size                             |
| `protocol`        | `CSUZZ`, `BC`, `CZ`, `LWY`, or `Ours`                    |
| `epsilon`         | Privacy parameter ε                                      |
| `m_ratio`         | Fraction of corrupted users (`m/n`)                      |
| `m`               | Absolute number of corrupted users                       |
| `honest_l1_mean`  | Mean honest-execution L1 error (baseline for influence)  |
| `influence_mean`  | Mean increase in normalized L1 error due to corruption   |
| `influence_std`   | Standard deviation of the influence across trials        |

Each `(dataset, protocol, epsilon, m_ratio)` row aggregates the same
number of trials as the small-domain Table 2 run (`n_trials = 100`).
