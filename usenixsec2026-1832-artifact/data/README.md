# Datasets

All datasets are publicly available; each is used here only as an aggregated
histogram (no record-level information is shipped with the artifact).
Each dataset contributes a single categorical attribute per simulated user.

| File                  | Source dataset           | Year | Attribute      | `d`     | `n`         |
|-----------------------|--------------------------|------|----------------|---------|-------------|
| `city.csv`            | IPUMS USA PUMS           | 2023 | City           | 40      | 155,782     |
| `fire.csv`            | SF Fire Department calls | 2023 | Alarms         | 272     | 681,174     |
| `occupation.csv`      | ACS PUMS                 | 2023 | Occupation     | 529     | 123,293     |
| `aol_3char_hist.npz`  | AOL query log            | 2006 | 3-char prefix  | 2^24    | ~100,000 (sub-sample) |


## File formats

- `*.csv` — one integer per line, giving the count of users at the
  corresponding category index. Loaded via
  `np.loadtxt(path, delimiter=",")`.
- `aol_3char_hist.npz` — NumPy archive with three arrays:
  - `d` (scalar) — domain size, 2^24 = 16,777,216
  - `indices` (1-D int array) — non-zero bin indices
  - `counts` (1-D int array, same length as `indices`) — counts at those
    indices. The dense histogram is reconstructed via
    `aol_hist[indices] = counts`.
  - `n` (scalar) — total population size before sub-sampling.
  The runner `reproduce/table3.py` sub-samples 100,000 users via
  `rng.multinomial`.


## Source attribution

- **IPUMS USA PUMS** (Ruggles et al., 2023):
  https://www.ipums.org/projects/ipums-usa/d010.V14.0
  IPUMS Terms of Use: https://www.ipums.org/about/terms
- **San Francisco Fire Department calls**, San Francisco Open Data
  Portal (2023): https://data.sfgov.org/
  Released under the city's Open Data terms.
- **ACS PUMS** (U.S. Census Bureau, 2023):
  https://www.census.gov/programs-surveys/acs/microdata.html
  Census public-use data; subject to the Census Bureau's data-use terms.
- **AOL query log** (Pass, Chowdhury & Torgeson, 2006):
  We acknowledge that the original 2006 release was retracted by AOL after
  demonstrated re-identification of users from raw query strings combined
  with stable per-user identifiers and temporal patterns. We handle this
  dataset with care along three dimensions:

  1. *Methodological necessity.* AOL is the canonical large-domain
     benchmark in the shuffle-model frequency-estimation literature
     (notably LWY, CCS 2022). Matched-dataset comparison is required for
     the claim of paper Table 3 that the compressed protocol `P^{H2}`
     preserves LWY's accuracy–communication trade-off under the same setup;
     substituting a different dataset would invalidate that comparison.

  2. *Minimization.* The artifact ships only a **3-character query-prefix
     histogram** over `d = 2^24` keys (`aol_3char_hist.npz`). No raw
     queries, user identifiers, timestamps, click-throughs, or any other
     per-user features are accessed, retained, or redistributed by this
     artifact. The shipped histogram contains only per-prefix counts with
     no linkage to any user.

  3. *Attack-vector mismatch.* The documented re-identification operated on
     full query text together with stable user-ID linkage and temporal
     patterns, none of which appear in a prefix-count histogram. The
     3-character aggregation is many orders of magnitude coarser than the
     granularity at which that attack operated.

  The preprocessing scripts that produced this histogram from record-level
  inputs are deliberately not redistributed; only the aggregated histogram
  is sufficient to reproduce paper Table 3. This treatment matches the
  paper's "Datasets, human subjects, and privacy" and "Data minimization
  and artifact release" commitments in the Ethical Considerations section.


## Reproducing the dataset preprocessing

The CSV files were produced by counting each public dataset's chosen
attribute. The AOL histogram was produced by hashing each query's first
three characters to a 24-bit integer key and aggregating counts. The
preprocessing scripts are not included in this artifact (they read
record-level data that we do not redistribute). The aggregated histograms
shipped here are sufficient to reproduce every experimental result in the
paper.
