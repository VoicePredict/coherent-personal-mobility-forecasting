# Reproducing the manuscript

Run from the root of a clean checkout. Use a standard interpreter (no `-O`). Generated files, including private inputs, fitted models, unaggregated forecasts and intermediate scores, stay under the ignored `outputs/` tree. Use only intermediate files generated locally from trusted inputs. Do not redistribute private files. The reference CSVs are used only for validation, not as prediction inputs.

## 1. Personal forecasts and statistical analyses

Use the [base environment](../README.md#reproduction) and [input instructions](../data/README.md). GeoLife 1.3 must be acquired under Microsoft's terms. SimDrive-100 GPS inputs are provided. The two road graphs are not bundled. Follow the [graph preparation instructions](ROADS.md) before prediction. The exact reference inputs are required for an exact comparison. For SimDrive-100 alone, use the commands in the main README. For the complete paper, prepare both inputs and run:

```bash
export WORKERS=4
bash scripts/reproduce.sh personal
python scripts/road_report.py geolife --check
python scripts/road_report.py simdrive100 --check
python scripts/publication.py --check
bash scripts/reproduce.sh sensitivity
python scripts/publication.py --sensitivity --check
```

The first stage runs the primary 66% forecasts, retrieval and seven ablations and writes case files under `outputs/{geolife,simdrive100}_66/`. Use fresh files from this revision: the adjacent training graph and road diagnostics are required. If the primary runs are already available, run `python scripts/publication.py` directly. The sensitivity stage additionally needs the primary cases, runs the three other prefix fractions and the separate weight experiments, then rebuilds all personal summaries in `outputs/tables/`. The paired contrast direction follows the column names: full minus variant for ablations, variant minus full for weight perturbations.

For the first test query in each personal split, the masked and original records are evaluated separately. A difference in availability, candidate identity, destination, component scores, evidence, stored suffix, explicit route or timed point stops the run. Only the masked decision is scored. This check is distinct from testing training end times on **every chronological query**. The first 13 development IDs are 1 through 13 inclusive, not the first 13 rows of a CSV. SimDrive-100 IDs 86 through 100 define the simulation test group.

The synthetic stop file is first opened by the retrospective report, after prediction. Its driver-local labels reproduce the equality and multiplicity checks without revealing original simulation identifiers or place types. The stop audit counts changes in pooled hits, not user-weighted percentage points.

## 2. Shared neural controls

These stages are optional for the personal method. A full neural run trains 25 Joint Transformers (five panels × five seeds) and 15 TransGTE models (three panels × five seeds). The neural training environment is separate from the CPU preparation and scoring environment. Use a fresh output directory for neural runs: the preparation and training stages refuse to overwrite existing run directories.

First, in the base environment:

```bash
bash scripts/reproduce.sh prepare
mkdir -p outputs/vendor
git clone https://github.com/qzl408011458/TransGTE.git outputs/vendor/TransGTE
git -C outputs/vendor/TransGTE checkout --detach 1c4e72f6dbc68e9bf385c68925f6ed971de83fc4
```

[TransGTE](https://github.com/qzl408011458/TransGTE/tree/1c4e72f6dbc68e9bf385c68925f6ed971de83fc4) is a separate upstream dependency. Review the upstream source and its terms before running it. The model and training routines are imported from the pinned checkout, not redistributed here. The wrappers verify the revision and tracked source files. The grid code uses real tokens indexed from one for both padded and unpadded examples and reserves zero for padding. Inputs are city-specific; the predictor is not trained on the full GeoLife corpus.

**Reference environment.** The published neural comparisons used Python 3.10 and PyTorch 2.1.1 with CUDA 12.1. The [original revision and dependency list](https://github.com/VoicePredict/coherent-personal-mobility-forecasting/blob/c01a3468fadc33b04a9a41a582a2c46bdb6a6c74/requirements.neural.txt) are retained for provenance. That PyTorch release has [known security issues](https://github.com/advisories/GHSA-53q9-r3pm-6pq6). If an exact historical rerun is necessary, use that entire revision in an isolated environment with trusted, locally generated inputs and checkpoints only. Keep its outputs separate.

**Current training environment.** Use CPython 3.11 on Linux x86-64 with an NVIDIA driver compatible with CUDA 12.6. The [training requirements](../requirements.neural.txt) pin PyTorch 2.14.1 and its dependencies by version and wheel SHA-256 for this platform. Only training and neural inference use this environment. Even with the original seeds, [numerical agreement across releases is not guaranteed](https://docs.pytorch.org/docs/stable/notes/randomness.html).

```bash
python3.11 -m venv outputs/neural-env
source outputs/neural-env/bin/activate
python -m pip install -r requirements.neural.txt
python -m pip check
# Optional compatibility check after preparation:
bash scripts/reproduce.sh pilot
# Full training for scoring:
bash scripts/reproduce.sh train
deactivate
```

The pilot runs one epoch with seed 20260810 on reduced inputs for all five Joint Transformer panels and all three TransGTE panels. It checks training and inference for both models, including validation and checkpoint reload for TransGTE. Pilot forecasts are written to separate `pilot_joint/` and `pilot/` directories and are never scored as full runs.

All eight pilots completed under the current environment. The two TransGTE adjacency matrices matched the originals exactly. Forecast coordinates differed on all seven panels with archived pilot predictions. These checks establish compatibility only; they do not measure changes in full-training accuracy. No reference results were replaced.

Reactivate the **base** environment before scoring:

```bash
source .venv/bin/activate
bash scripts/reproduce.sh evaluate
python scripts/neural_report.py --check
# Requires the sensitivity stage and both Beijing panels as well:
python scripts/geometry_report.py --check
```

The evaluations require the primary forecasts from step 1. No test target is included in the exported training inputs. For Beijing, complete trips are filtered within the existing personal partitions, and the personal forecast is recomputed using only local training history. Joint Transformer uses all outer training trips. TransGTE reserves the last 10% per person (rounded up) for validation.

The Joint Transformer retains a complete forecast with the smallest summed L1 distance to all five forecasts. TransGTE retains the author's active-dropout evaluation path and averages **hit indicators**, not destination coordinates. The deterministic evaluation stored alongside it is not used in the paper. Neither shared model receives other users' endpoints as query features. The retrospective exposure analysis uses other individuals' outer training endpoints, not just trips used for gradient updates.

## 3. File and section crosswalk

The first two columns identify [aggregate reference files](../results/reference/) and their corresponding results. Rebuilt summaries use the same filenames under `outputs/tables/`. To verify only the tables relevant to a particular stage, use that stage's check command above.

| Files | Manuscript | Rebuild |
| --- | --- | --- |
| `retrieval_*.csv`, `families.csv` | Personal performance, overlap, historical support and restricted cohorts | personal |
| `adjacent_*.csv`, `shortest_*.csv` | Directed refinement vs. cell centres and shortest road paths | road_report |
| `continuity.csv`, `geometry_audit.csv` | Transition and routing counts for the reference run | geometry_report |
| `destination_agreement.csv` | EAD and 1-km disagreement on common SimDrive-100 forecasts | evaluate |
| `confidence_*.csv` | Operating points, matched budgets and risk–coverage curves | personal |
| `masking.csv`, `ablation_audit.csv` | Masking and chronological availability; horizon and novelty counts | personal |
| `ablation_metrics.csv`, `ablation_paired.csv` | Candidate removals and alternative scoring rules | personal |
| `soft_dest250.csv`, `winner_changes.csv`, `stop_audit.csv` | Soft coherence, tied candidates and stop identity | personal |
| `prefix_*.csv`, `weights_*.csv` | Appendix B | sensitivity |
| `geolife_joint_*.csv`, `city_*.csv`, `exposure.csv` | Neural comparisons and personal novelty | evaluate |

The optional checks compare keys, counts, metrics and interval limits against the CSVs, with an absolute tolerance of 0.000001 in the reported units. Compare unrounded estimates before rounding for display. See [boundary precision](README.md#numerical-checks). GPU libraries, hardware and stochastic training can also introduce differences even under fixed seeds. The checks are deliberately strict: they do not adjust the threshold, change a prediction or select the closest run.

The released synthetic observations cover all eligible evaluation trips, not the simulation itself. The evaluation starts from those GPS records. No GeoLife coordinates, individual predictions, model weights, or external model source trees are distributed.
