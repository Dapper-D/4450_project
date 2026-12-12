# Reproducibility Package

**Paper:** High-Accuracy, Poisoning-Resilient Frequency Estimation in the Shuffle Model (USENIX Security 2026)
**Artifact source:** USENIX Security 2026 Artifact Evaluation listing — https://www.usenix.org/node/320702
**Artifact used:** `usenixsec2026-1832-artifact`

## Repository layout

```
.
├── README.md                     this file
├── setup.sh                      environment setup (idempotent, safe to re-run)
├── artifact/                     <- PUT THE CLONED/DOWNLOADED ARTIFACT HERE
│   └── (usenixsec2026-1832-artifact contents go here, unmodified, with its own LICENSE)
├── logs/
│   ├── 01_setup.log              apt/venv/pip install, raw terminal output
│   ├── 02_table2_quick.log       python reproduce/table2.py --quick
│   ├── 03_table3_quick.log       python reproduce/table3.py --quick
│   └── 04_figure2_quick.log      python reproduce/figure2.py --quick
└── screenshots/                  (optional) the 4 terminal screenshots used as evidence in the report
```

The artifact's own source code is **not duplicated into this repo** — it is the paper
authors' work, licensed under their own terms. Obtain it yourself and place it under
`artifact/`:

```bash
# from the USENIX artifact listing / the archive you already downloaded
cp -r /path/to/usenixsec2026-1832-artifact ./artifact
```

## Environment

- Host: Ubuntu 24.04 (VirtualBox VM, host-only networking, no access to live/third-party systems)
- Python: 3.12 (via `python3.12-venv`)
- Dependencies: pinned in `artifact/requirements.txt` (numpy==2.4.4, scipy==1.17.1, plus
  the artifact's own packages)

## Reproducing the results

```bash
bash setup.sh
cd artifact
source ../venv/bin/activate      # setup.sh creates the venv one level up, see script
python reproduce/table2.py --quick
python reproduce/table3.py --quick
python reproduce/figure2.py --quick
```

Each command prints its results directly to the terminal and also writes a CSV under
`artifact/results/quick/`. The exact output obtained during this project's reproduction
is preserved verbatim in `logs/`, transcribed from the terminal screenshots included in
the final report (Figures 1–4).

## What was reproduced

| Script | Reproduces | Result |
|---|---|---|
| `table2.py --quick` | Table 2 (City dataset, accuracy, ε=1.0) | Ours MAE 5.23 vs. LWY 6.29 — matches paper's reported trend |
| `table3.py --quick` | Table 3 (AOL dataset, large-domain accuracy) | Ours MAE 32.554 vs. LWY 32.536 — near-tie, matches paper |
| `figure2.py --quick` | Figure 2 (Fire dataset, poisoning influence) | Ours stays ≤1.01 vs. CSUZZ/BC ≥82 at m/n=0.3 — matches paper |

Only the artifact's `--quick` (reduced-trial) mode was run, not the full experimental
sweep; see the report's Limitations section for why that still satisfies "a substantial
subset" of the paper's results.

## Safety note

All testing was conducted entirely offline inside a host-only virtual machine. No
scanning, probing, or execution was directed at any network-accessible or third-party
system, per the course's mandatory safety rules.

## Attribution

Original protocols, code, and experimental design: paper authors (USENIX Security 2026
artifact `usenixsec2026-1832-artifact`). This repository's README, setup script, and log
transcription were prepared by the student for course submission; see the final report's
AI Usage section for a note on AI assistance used during environment troubleshooting and
fact-checking.
