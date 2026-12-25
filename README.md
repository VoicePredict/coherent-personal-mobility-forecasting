# Confidence-Aware Personalized Mobility Forecasting with Destination–Route Coherence

`motion_rank` selects a destination, a route continuation and a position five minutes ahead from one person's training history and the observed trip prefix. The four candidate families are direct historical retrieval, destination regions, transitions between adjacent grid cells and motion extrapolation. No semantic labels are used.

Candidates are rejected if the start gap exceeds 1 km or the route endpoint differs from the proposed destination by more than 500 m. A grid path must also reach its target cell. Among admissible candidates, the largest selection score wins. The selected candidate's own evidence score is then compared with 0.48. There is no second selection on rejection.

For a multi-cell grid winner, a directed road search uses the cell sequence as a soft corridor. If neither standard nor alternative projections give an admissible path, the cell-centre route and timed point are retained. The road search cannot change the destination, score or decision to issue a forecast. A single cell is a local estimate. Historical and extrapolated routes are not routed on the network.

## Reproduction

Use CPython 3.10 for the personal method, data preparation and scoring. Run commands from the repository root. The optional [neural controls](scripts/REPRODUCTION.md#2-shared-neural-controls) use a separate Python 3.11 environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m unittest discover -s tests -v
```

The [SimDrive-100 GPS records](data/simdrive100/) are included. **Road graphs are not distributed.** Prepare the relevant network first using the [map instructions](scripts/ROADS.md). The commands below assume the reference network files are already available locally. An optional short run with `--limit-users 1` writes to a separate sample directory.

```bash
python scripts/prepare_roads.py simdrive100 data/private/berlin.net.xml
python scripts/run_motion.py simdrive100 --workers 4 --ablations
python scripts/report.py simdrive100 --ablations --check
python scripts/road_report.py simdrive100 --check
```

GeoLife 1.3 must be obtained separately. Review the [Microsoft download and licence terms](https://www.microsoft.com/en-us/download/details.aspx?id=52367) before acquisition. For an existing archive or extracted release, see [input preparation](data/README.md).

```bash
python scripts/setup_geolife.py --accept-license
python scripts/prepare_roads.py geolife data/private/beijing_common_simplified.graphml
python scripts/run_motion.py geolife --workers 4 --ablations
python scripts/report.py geolife --ablations --check
python scripts/road_report.py geolife --check
```

The first command downloads and verifies the archive, then prepares the private input. Only run it if you accept the applicable terms. The other commands write case records and aggregate summaries under `outputs/`, excluded from Git. Do not redistribute private outputs.

The reference calculations used Linux x86-64, CPython 3.10.12, NumPy 2.0.2 and PROJ 9.3.0. The optional `--check` compares full-cohort retrieval metrics, paired intervals and emission counts against the [reference tables](results/reference/). It reports discrepancies rather than rounding them away. At the exact boundary of a learned region, floating-point distance calculations can change EAD on other platforms. See [reproduction details](scripts/README.md).

## Reproducing the manuscript

The [historical GeoLife and SimDrive-100 revision](https://github.com/VoicePredict/coherent-personal-mobility-forecasting/tree/c01a3468fadc33b04a9a41a582a2c46bdb6a6c74) preserves the original training code and dependencies for those two datasets. Use this checkout for Mopsi and Tables S1–S4. The current neural environment updates PyTorch for security. The reference tables still report the original experiments, not a retraining with the updated libraries.

The [reproduction guide](scripts/REPRODUCTION.md) covers the primary comparisons, the two restricted cohorts, masking and timing checks, the soft-coherence diagnostic, observation fractions, score weights, and shared neural predictors. It includes a crosswalk from manuscript sections to [reference CSVs](results/reference/). The personal forecast does not require PyTorch.

After both primary runs above, `python scripts/publication.py --check` rebuilds and checks the primary tables, including the supplementary cohorts and ablations. The [SimDrive-100 stop groups](data/simdrive100/evaluation/stops.csv) are used only in the retrospective report. They are never supplied to a forecaster.

### Mopsi and supplementary analyses

[Mopsi Routes 2014](scripts/MOPSI.md) uses the same fixed selector and the two GeoLife split protocols. The guide covers archive verification, the Joensuu graph, personal forecasts, retrieval, return-trip sensitivity and ten Joint Transformer fits. Neither real-world GPS dataset is bundled.

[Tables S1–S4](results/supplement/) can be inspected without downloading trajectories. In the base environment, the following commands validate the published aggregates and rebuild the supplementary views under `outputs/reference-view/`. This is a consistency check, not retraining.

```bash
python scripts/verify_release.py --from-reference
python scripts/supplement.py --from-reference
```

For a new run, follow the [full protocol](scripts/REPRODUCTION.md). Exact road and timing scores depend on the input graphs. TransGTE retraining can change destination scores even with identical seeds; the [published per-seed summaries](results/reference/transgte/seed_means.csv) reproduce the reported point estimates without private predictions.

## Main results

At a 66% observed prefix and an evidence threshold of 0.48:

| Dataset | Cases | Issued | Coverage | All-case EAD | EAD difference vs. top-15, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GeoLife, both splits | 8,466 | 7,012 | 81.52% | 56.87% | +2.45 [1.11, 3.80] |
| SimDrive-100, chronological | 5,249 | 5,230 | 99.64% | 81.86% | +0.35 [−0.22, 0.91] |
| Mopsi, both splits | 2,880 | 2,372 | 87.26% | 66.28% | +12.09 [6.39, 18.80] |

Percentages give each individual equal weight; counts are pooled. Abstentions are unsuccessful in all-case EAD. The internal retrieval control takes the first geometrically admissible analogue among up to 15 ranked personal trips. The interval for SimDrive-100 includes zero. Route agreement at 350 m was 51.64% on GeoLife and 82.32% on SimDrive-100. Among issued multi-cell grid forecasts, 1,179 of 1,377 and 273 of 288 respectively used road paths.

On SimDrive-100 the selective method led the Joint Transformer on EAD (81.86% vs. 64.41%), but not on destination accuracy within 1 km (90.00% vs. 95.35%). See the [common-forecast counts](results/reference/destination_agreement.csv). Similarity to the leading analogue gave lower mean EAD risk across acceptance budgets on GeoLife and SimDrive-100. Removing the soft endpoint term improved EAD while reducing 250 m accuracy on SimDrive-100; this ablation retains the hard geometric checks and road search.

[Metric definitions, sensitivity analyses and neural comparisons](results/README.md).

## Licences

- [Software](LICENSE): MIT.
- [SimDrive-100](data/simdrive100/README.md): [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Contains information from OpenStreetMap, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
- [GeoLife](DATA_NOTICE.md): Microsoft Research terms; no trajectories or derived coordinates are included.
- [Mopsi Routes 2014](DATA_NOTICE.md#mopsi-routes-2014): separate download; aggregate results only.
