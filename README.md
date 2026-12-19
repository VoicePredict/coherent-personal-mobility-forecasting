# Confidence-Aware Personalized Mobility Forecasting with Destination–Route Coherence

`motion_rank` selects a destination, a route continuation and a position five minutes ahead from one person's training history and the observed trip prefix. The four candidate families are direct historical retrieval, destination regions, grid transitions and motion extrapolation. No map or semantic labels are used at prediction time.

Candidates are rejected if the start gap exceeds 1 km or the route endpoint differs from the proposed destination by more than 500 m. A grid path must also reach its target cell. Among admissible candidates, the largest selection score wins. The selected candidate's own evidence score is then compared with 0.48. There is no second selection on rejection. These conditions do not establish road-network feasibility.

## Reproduction

Use CPython 3.10 in a clean environment. Run commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m unittest discover -s tests -v
```

[SimDrive-100](data/simdrive100/) is included. An optional short run with `--limit-users 1` writes to a separate sample directory.

```bash
python scripts/run_motion.py simdrive100 --workers 4 --ablations
python scripts/report.py simdrive100 --ablations --check
```

GeoLife 1.3 must be obtained separately. Review the [Microsoft download and licence terms](https://www.microsoft.com/en-us/download/details.aspx?id=52367) before acquisition. For an existing archive or extracted release, see [input preparation](data/README.md).

```bash
python scripts/setup_geolife.py --accept-license
python scripts/run_motion.py geolife --workers 4 --ablations
python scripts/report.py geolife --ablations --check
```

The first command downloads and verifies the archive, then prepares the private input. Only run it if you accept the applicable terms. The other commands write case records and aggregate summaries under `outputs/`, excluded from Git. Do not redistribute private outputs.

The reference calculations used Linux x86-64, CPython 3.10.12, NumPy 2.0.2 and PROJ 9.3.0. The optional `--check` compares full-cohort retrieval metrics, paired intervals and emission counts against the [reference tables](results/reference/). It reports discrepancies rather than rounding them away. At the exact boundary of a learned region, floating-point distance calculations can change EAD on other platforms. See [reproduction details](scripts/README.md).

## Reproducing the manuscript

The [reproduction guide](scripts/REPRODUCTION.md) covers the primary comparisons, the two restricted cohorts, masking and timing checks, the soft-coherence diagnostic, observation fractions, score weights, and shared neural predictors. It includes a crosswalk from manuscript sections to [reference CSVs](results/reference/). The personal forecast does not require PyTorch.

After both primary runs above, `python scripts/publication.py --check` rebuilds and checks the primary tables, including the supplementary cohorts and ablations. The [SimDrive-100 stop groups](data/simdrive100/evaluation/stops.csv) are used only in the retrospective report. They are never supplied to a forecaster.

## Main results

At a 66% observed prefix and an evidence threshold of 0.48:

| Dataset | Cases | Issued | Coverage | All-case EAD | EAD difference vs. top-15, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GeoLife, both splits | 8,466 | 7,017 | 81.65% | 56.99% | +2.56 [1.20, 3.93] |
| SimDrive-100, chronological | 5,249 | 5,230 | 99.64% | 81.86% | +0.35 [−0.22, 0.91] |

Percentages give each individual equal weight; counts are pooled. Abstentions are unsuccessful in all-case EAD. The internal retrieval control takes the first geometrically admissible analogue among up to 15 ranked personal trips. The interval for SimDrive-100 includes zero. [Metric definitions, sensitivity analyses and neural comparisons](results/README.md).

## Licences

- [Software](LICENSE): MIT.
- [SimDrive-100](data/simdrive100/README.md): [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Contains information from OpenStreetMap, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
- [GeoLife](DATA_NOTICE.md): Microsoft Research terms; no trajectories or derived coordinates are included.
