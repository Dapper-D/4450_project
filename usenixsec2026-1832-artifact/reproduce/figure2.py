"""Reproduce paper Figure 2 / Figure 3 data (poisoning-influence comparison).

Runs all 5 baselines (CSUZZ, BC, CZ, LWY, Ours) plus the honest baseline on
the three small-domain datasets at four privacy levels and six corrupted-user
ratios. The output CSV feeds both the main-text figure (Fire only) and the
appendix figure (all three datasets).

Usage:
    PYTHONPATH=. python reproduce/figure2.py

Output: ../results/poisoning_baselines.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from protocols.poisoning import main  # noqa: E402

if __name__ == "__main__":
    main()
