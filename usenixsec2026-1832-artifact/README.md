# Artifact: Symmetric Binomial-Sum Noise for Shuffle-Model Frequency Estimation

## Overview

The paper studies frequency estimation in the shuffle model of differential
privacy under poisoning attacks, where corrupted users may deviate from the
local randomizer and inject crafted in-domain messages. It proposes a
symmetric binomial-sum aggregate-noise distribution realized through
preprocessing-guided noise generation, paired with structurally bounded
per-user messages, achieving accurate (ε, δ)-DP frequency estimation with
explicit poisoning-influence bounds. Two histogram protocols are evaluated:
`P^{H1}` (small-domain) and `P^{H2}` (large-domain, compressed), both built on
the paper's symmetric binomial-sum noise design. The main empirical results are MAE
reductions of 1.1x
to 2x over the strongest constant-message baseline (LWY) on three
small-domain datasets at comparable per-user communication, matched accuracy
on the AOL large-domain workload, and bounded poisoning-influence curves
under adversarial corruption ratios up to 30%.

This artifact lets evaluators reproduce these empirical claims end-to-end.
The small-domain protocol `P^{H1}` and the small-domain baselines are
simulated at the message level: preprocessing, the local randomizer, an
explicit shuffle of the materialized messages, and the analyzer. The
large-domain protocols (`P^{H2}` and LWY's `P_FE1`) run over `d = 2^24`
buckets, where materializing every message in every trial is infeasible; these
are simulated through the analyzer's exact per-query marginal — the same
closed-form collision/noise distribution applied to both protocols, so the
comparison stays apples-to-apples. These runs reproduce the paper's tables and
figures; see *Determinism and Random Seeds* for the bit-for-bit scope and the
one small exception.

This artifact contains the experimental code, datasets, and result files
required to reproduce all empirical results in the paper:

- **Table 2** — small-domain MAE / Msgs/user (six privacy levels, three
  categorical datasets, six protocols)
- **Table 3** — large-domain matched-`d_h` comparison on AOL
  (six privacy levels, two `d_h` values, two protocols)
- **Figure 2** — main-text poisoning-influence comparison on Fire
- **Figure 3** (Appendix E.2) — full poisoning-influence grid (three datasets,
  four privacy levels)
- **Appendix E.1** — MAE ± SD and bit-level communication cost
  (derived from the same CSV as Table 2)

Appendix E.1, Appendix E.2, and Figure 3 appear only in the full (extended)
version of the paper (https://eprint.iacr.org/2026/1218); the conference
camera-ready's appendices contain the two protocol proofs and the anonymous
message-control mechanism.


## Folder Layout

```
artifact/
├── README.md               # This file
├── requirements.txt        # Python dependencies (numpy, scipy)
├── LICENSE
├── protocols/              # Protocol implementations
│   ├── __init__.py
│   ├── baselines.py        # CSUZZ, BC, GKMP, CZ, LWY baselines
│   ├── small_domain.py     # Ours P^{H1} (low-communication histogram)
│   ├── large_domain.py     # Ours P^{H2} (compressed histogram) + LWY P_FE1
│   └── poisoning.py        # Poisoning experiment (all baselines + Ours)
├── reproduce/              # Top-level scripts that produce paper data
│   ├── table2.py           # → results/table2_with_p95.csv
│   ├── table3.py           # → results/aol_matched_b.csv
│   └── figure2.py          # → results/poisoning_baselines.csv
├── data/                   # Input datasets (see data/README.md)
│   ├── README.md
│   ├── city.csv            # IPUMS City (d=40, n≈156k)
│   ├── fire.csv            # SFFD Fire (d=272, n≈681k)
│   ├── occupation.csv      # ACS PUMS Occupation (d=529, n≈123k)
│   └── aol_3char_hist.npz  # AOL 3-character query histogram (d=2^24)
└── results/                # Frozen CSV outputs (see results/README.md)
    ├── README.md
    ├── table2_with_p95.csv
    ├── aol_matched_b.csv
    └── poisoning_baselines.csv
```


## Components and Open-Science Mapping

The paper's "Open Science" section commits to releasing Python implementations
of our shuffle protocols and baselines (LWY, CSUZZ, BC, CZ, GKMP), a top-level
README describing code structure and reproduction commands, scripts that
reproduce the main evaluation metrics (error, messages per user, poisoning
robustness), and a poisoning module restricted to controlled benchmarking. The
artifact components below realize each of these commitments. Input data is the
aggregated histograms used by the paper, consistent with the "Ethical
Considerations" section's data-minimization commitment.

| Paper commitment | Artifact component(s) |
|---|---|
| Python implementations of our shuffle protocols (Open Science) | `protocols/small_domain.py` (`P^{H1}`), `protocols/large_domain.py` (`P^{H2}`) |
| Python implementations of LWY, CSUZZ, BC, CZ, GKMP baselines (Open Science) | `protocols/baselines.py`, `protocols/large_domain.py` (LWY `P_FE1`) |
| Top-level README describing structure, configuration, and reproduction commands (Open Science) | `README.md` (this file) |
| Scripts reproducing error, messages per user, and poisoning robustness (Open Science) | `reproduce/table2.py` (Table 2 + App E.1), `reproduce/table3.py` (Table 3), `reproduce/figure2.py` (Figure 2 + App E.2) |
| Poisoning code as a controlled-benchmark simulator only (Open Science) | `protocols/poisoning.py` (invoked only by `reproduce/figure2.py`) |
| Aggregated input histograms, no record-level data (Ethical Considerations) | `data/city.csv`, `data/fire.csv`, `data/occupation.csv`, `data/aol_3char_hist.npz` |

Supporting files: `requirements.txt` (pinned Python dependencies) and
`LICENSE` (MIT) accompany the released code.


## Quickstart

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate    # or .\venv\Scripts\activate on Windows
pip install -r requirements.txt
```

The pinned `numpy` / `scipy` wheels install on CPython 3.11–3.14, including a
clean Ubuntu 24.04 LTS (Python 3.12) or Windows 11 machine; nothing beyond
`pip install` is needed (no compiler, no internet access at runtime). See
*Dependencies* for the exact validated versions.

### 2. Quick functional check (smoke test, ~1–2 min each)

Each runner takes a `--quick` flag that runs a tiny subset and writes to
`results/quick/` **without overwriting the frozen full-run CSVs**:

```bash
python reproduce/table2.py  --quick    # City, eps=1.0, 5 trials       (~5 s)
python reproduce/table3.py  --quick    # small d_h, eps=1.0, 5 trials  (~30 s)
python reproduce/figure2.py --quick    # Fire, eps=1.0, 3 ratios       (~1 min)
```

This confirms the pipeline runs end to end and reproduces the paper's
qualitative claims (Ours ≤ LWY in MAE; Ours and LWY poisoning influence orders
of magnitude below CSUZZ/BC/CZ) within a couple of minutes.

### 3. Full reproduction

From the `artifact/` directory — no `PYTHONPATH` is needed, since each script
adds the artifact root to `sys.path`:

```bash
python reproduce/table2.py     # ~30–60 min, single CPU core
python reproduce/table3.py     # ~2–3 h, single CPU core
python reproduce/figure2.py    # ~5 h, single CPU core (heaviest run)
```

Each script overwrites the corresponding CSV in `results/`. The frozen CSVs
shipped with this artifact are exactly the ones that produced the figures and
tables in the paper, so a fresh run should match them up to RNG variance
(see *Determinism* below).


## Paper Mapping

| Paper artifact            | Script              | Output CSV                                | Protocols invoked              |
|---------------------------|---------------------|-------------------------------------------|--------------------------------|
| Table 2 (main)            | `reproduce/table2.py` | `results/table2_with_p95.csv`           | CSUZZ, BC, GKMP, CZ, LWY, Ours |
| Appendix E.1 (MAE±SD)     | `reproduce/table2.py` | `results/table2_with_p95.csv` (reused)  | same as Table 2                |
| Table 3                   | `reproduce/table3.py` | `results/aol_matched_b.csv`             | LWY P_FE1, Ours P^{H2}         |
| Figure 2 (main)           | `reproduce/figure2.py` | `results/poisoning_baselines.csv`       | CSUZZ, BC, CZ, LWY, Ours       |
| Figure 3 (Appendix E.2)   | `reproduce/figure2.py` | `results/poisoning_baselines.csv` (reused) | same as Figure 2            |


## Protocol Implementations

Each `protocols/*.py` module is self-contained and can be inspected
independently of the runners.

- `protocols/small_domain.py` — implements our `P^{H1}` (Algorithm 5 +
  Algorithm 6 in the paper) and exposes `compute_k_and_p`,
  `ProtocolConfig`, `run_protocol_honest`. The two-bin numerical DP check
  used to pick `k` is Lemma 4 of the paper (`_check_dp_tail_sufficient_2bin`).
- `protocols/large_domain.py` — implements our `P^{H2}` (Algorithm 7 +
  Algorithm 8) and LWY's P_FE0 / P_FE1 (`lwy_simulate`). Both protocols
  reuse LWY's per-bucket Checker (`_lwy_checker`, an independent Python
  re-implementation of their published Checker, cross-checked against their
  public code at <https://github.com/hkustDB/SDPFE>).
- `protocols/baselines.py` — small-domain baselines: CSUZZ
  (per-bin randomized response), BC (per-bin blanket noise), GKMP
  (negative-binomial noise), CZ (RFLIP with fake users), LWY (blanket
  uniform noise).
- `protocols/poisoning.py` — per-protocol honest and adversarial simulators
  used by Figure 2 / Figure 3. The poisoning influence metric is the
  increase in normalized L1 histogram error after corrupting `m` out of
  `n` users. The corrupted users are sampled **uniformly at random** (not
  chosen by a worst-case adversary), and each sampled user submits the
  maximum number of accepted, syntactically valid messages, all targeted
  at one bin. This is a lower bound on the worst-case `Infl(m)` defined in
  paper Sec. 3.2; for (approximately) uniform data over `d` bins the gap
  is roughly `1/d`, which is < 2.5% for `d=40` and < 1% for `d >= 272` on
  the evaluated datasets. The same random-selection + worst-case-action
  rule is applied identically to every baseline, so cross-protocol
  comparisons are unaffected, and the paper's Theorem 7 provides the
  matching upper bound on `Infl(m)`.


## Determinism and Random Seeds

Every script seeds its RNG explicitly:

- `reproduce/table2.py`: per-trial seed `2026 * 10000 + trial_idx` for Ours;
  a single `np.random.default_rng(42)` per (dataset, eps, protocol) for
  baselines.
- `reproduce/table3.py`: `np.random.default_rng(42)` per (b, eps).
- `reproduce/figure2.py`: `np.random.default_rng(42)` for honest runs and
  `np.random.default_rng(43)` for poisoned runs, both reset per
  (dataset, eps, protocol, m/n).

The frozen CSVs were produced with the pinned versions (NumPy 2.4.4 / SciPy
1.17.1 on CPython 3.14), and re-running on that combination reproduces the
paper's numbers bit-for-bit. The one exception is the CSUZZ and CZ baseline
columns of Table 2, generated in a separate run, which match to within one or
two in the last (integer) digit printed there; no comparison in the paper is
affected. Across releases, any NumPy ≥ 1.26 reproduces those numbers
to within ~0.1% on MAE.


## Dependencies

The full dependency list is in `requirements.txt`. Brief summary:

- `numpy` — sampling and aggregation (pinned to 2.4.4; any `>=1.26` works)
- `scipy` — binomial CDF/PMF used by the LWY Checker port (pinned to 1.17.1; any `>=1.11` works)

The pinned wheels cover CPython 3.11–3.14. No machine-learning frameworks, no
GPU support, and no internet access at runtime are required.


## Hardware Requirements / Runtime

All experiments are single-threaded CPU workloads with modest memory
footprints (≤ 4 GB resident). Wall-clock times on a 2022-era laptop
(Intel i7, 16 GB RAM):

| Script           | Runtime |
|------------------|---------|
| `table2.py`      | ~30–60 min |
| `table3.py`      | ~2–3 h |
| `figure2.py`     | ~5 h |

`figure2.py` is the heaviest script: it materializes per-user messages for
every trial across three datasets, four privacy levels, six corruption
ratios, and five protocols (100 trials each). The dominant cost in
`table3.py` is the AOL P_FE1 simulation at the largest `d_h` (~8685). These
are approximate single-core times and scale several-fold with CPU
generation; an independent evaluator measured `table2.py` at ~15 min,
`table3.py` at ~1 h 20 min, and `figure2.py` at ~5 h.


## Datasets

See `data/README.md` for provenance, attribution, and licensing of each
input dataset. All datasets are publicly available and used in their
aggregated histogram form (the artifact does not ship any record-level
data). The AOL query log is a sensitive case (the original 2006 release
was retracted by AOL after demonstrated re-identification from raw
queries plus user-ID linkage); `data/README.md` documents the
methodological necessity, the 3-character-prefix data-minimization, and
the attack-vector mismatch that motivate our restricted use, in line with
the paper's Ethical Considerations section.


## Result Files

See `results/README.md` for the column schema of each CSV. The frozen CSVs
in this artifact are byte-identical to the ones that feed the LaTeX tables
and figures in the paper.


## Open Science Statement

This artifact is released for the purpose of reproducing the empirical
results in the paper and for adapting our protocols in subsequent work.
The released code, datasets, and result files are sufficient to:

1. Re-derive all numerical entries in Tables 2 and 3.
2. Re-derive the poisoning-influence curves shown in Figures 2 and 3.
3. Recompute the bit-level communication cost reported in Appendix E.1.

No record-level personal data is included. For the AOL query log
specifically (a sensitive case discussed in `data/README.md` and the
paper's Ethical Considerations section), this artifact ships only an
aggregated 3-character query-prefix histogram and no raw queries, user
identifiers, or timestamps. The poisoning code is provided solely as a
simulation module for controlled benchmarking of robustness claims; it is
not tooling for attacking deployed systems.


## License

Released under the MIT License; see `LICENSE`.


## Citation

(To be added after publication.)
