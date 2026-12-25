# Running the evaluation

For the complete set of tables, including neural training, restricted cohorts and the post-selection diagnostics, see the [manuscript reproduction guide](REPRODUCTION.md).

From the repository root, install [the pinned dependencies](../requirements.lock.txt) and follow [the input instructions](../data/README.md). Use a normal interpreter, without `-O`, so numerical and training-only assertions remain active.

For Mopsi Routes 2014, use the [Mopsi protocol](MOPSI.md). The [supplementary exports](supplement.py) and [release verifier](verify_release.py) operate on aggregate tables from all three datasets.

## Primary experiment

First [prepare the map for each dataset](ROADS.md). Road files are never downloaded by the prediction scripts.

```bash
python scripts/run_motion.py simdrive100 --workers 4 --ablations
python scripts/report.py simdrive100 --ablations --check
```

Replace `simdrive100` with `geolife` for the two GeoLife partitions. With both inputs prepared, `WORKERS=4 bash scripts/run_full_pipeline.sh` runs both datasets and reports without strict cross-platform comparison. No automatic download is performed by that script. The default worker count is one.

Each driver is processed independently. After a 75% training split, the metric projection and personal structures are fitted using training trips. In the chronological split, trips that are not complete at prediction time are excluded from training. The random split (seed 13, GeoLife only) is retrospective. The suffix is masked before scoring. The offline prefix boundary is defined by the recording length.

- [forecasting.py](forecasting.py): historical analogues, endpoint regions, grid transitions, candidate generation and scoring of outcomes.
- [geometry_guard.py](geometry_guard.py): start and endpoint gaps and an independent beam search to verify arrival at the destination cell.
- [kinematic.py](kinematic.py): displacement and time estimates from personal motion features, with leave-one-trip-out reliability estimates within training.
- [motion_rank.py](motion_rank.py): route support, start-gap attenuation, selection, retrieval and ablations.
- [run_motion.py](run_motion.py): splits, masking, evaluation and validation of one row per case and arm.
- [corridor.py](corridor.py), [road_network.py](road_network.py) and [road_anchors.py](road_anchors.py): directed grid-path refinement and fallback.
- [road_report.py](road_report.py): paired road controls and routing diagnostics for primary runs with `--ablations`.
- [report.py](report.py): emission, overlap, individual means, paired bootstrap and risk–coverage summaries. Use the same options as for prediction.

Each ordinary run replaces the local results under `outputs/<dataset>_<prefix>/`. `--limit-users N` is a smoke test only. Its output has the suffix `_sample` and is not used by the report.

## Sensitivity

```bash
python scripts/run_motion.py simdrive100 --prefix 50 --workers 4
python scripts/report.py simdrive100 --prefix 50
python scripts/run_motion.py simdrive100 --weights --workers 4
python scripts/report.py simdrive100 --weights
```

The supported prefix percentages are 33, 50, 66 and 80. The weight sweep is a separate 66% run with suffix `_weights`. It changes one block at a time; it does not fit weights. See [sensitivity.py](sensitivity.py). In generated paired tables the sign is always left minus right. The archived weight contrasts use variant minus full, while the general report uses full minus variant.

## Numerical checks

`--check` applies to the complete 66% cohorts. It tests full-cohort retrieval panels and all reported strata for both policies, not the supplementary exclusions or neural models. The tolerance on reported numbers is 0.000001, in the units of the corresponding column.

EAD uses an inclusive comparison with the training-region radius. A predicted training endpoint can lie exactly at the empirical 90th percentile. Floating-point differences between the radius and the distance can then change a binary outcome. For example, on macOS ARM64 with CPython 3.10, SimDrive-100 gave 81.8840% instead of 81.8644% equal-driver EAD. No margin is added to the radius. If validation fails, compare manifest digests, split and emission counts, then fixed-distance and region-based metrics separately. Use the reference Linux environment for strict comparison.
