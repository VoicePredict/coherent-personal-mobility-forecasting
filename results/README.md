# Aggregate reference tables

The [CSV files](reference/) contain aggregate statistics only. For the primary comparison in [retrieval_metrics.csv](reference/retrieval_metrics.csv), use `group=all`, `scope=all`, `policy=q048` and the following panels:

| Dataset | Panel | Histories | Cases |
| --- | --- | ---: | ---: |
| geolife | both | 103 | 8,466 |
| simdrive100 | chronological | 100 | 5,249 |

GeoLife contributes 4,233 cases per split. A case refers to a trip **under a particular split**, not necessarily a distinct recording. The same individual can contribute to both splits. The panels with suffixes `_nondev` and `_release_test` restrict the summaries to 90 GeoLife users and 15 simulated drivers respectively. They are sensitivity checks, not independent replications.

The separate [Mopsi tables](reference/mopsi/) use `panel=both`, `group=all` and `policy=selective` for the overall personal result (32 users, 2,880 split cases). In the neural comparison use `scope=all`, `method=selective` or `joint`. The 2,372 issued forecasts correspond to 82.36% of cases or 87.26% after giving each user equal weight. On familiar destinations, personal EAD exceeded that of the Joint Transformer even after excluding returns; this is not an advantage over top-15 retrieval on the same stratum.

## Definitions

- `admissible`: issue the highest-ranked geometrically valid candidate if one exists. `q048`: additionally require evidence of at least 0.48. The top-15 control uses admissibility only under both comparisons.
- `known` / `new`: at least one / no training endpoint within 200 m of the actual destination. This retrospective grouping differs from the EAD criterion. `interior`: the recording continues beyond the five-minute target.
- `ead`: for the training region whose centre is nearest to the actual endpoint, the radius is the larger of 200 m and the 90th percentile of training distances to that centre. If the true endpoint is in this region, the prediction must fall in it too. Otherwise the tolerance is 1 km from the true endpoint.
- `dest*` and `short*`: fixed-radius destination and five-minute position accuracy. If the trip has already ended, the reference position is its endpoint. `route`: fraction of ten corresponding route samples within 350 m. `route9` omits the first sample.
- `scope=all` includes abstentions as zero. `common` restricts evaluation to forecasts issued by both methods. Unprefixed performance columns in the main comparison are percentages averaged over users. `pooled_*` weights cases equally; `accepted_pooled_*` uses only issued forecasts. `cases`, `issued` and `users` are counts.
- Paired differences are **left minus right**, in percentage points, with percentile intervals from 10,000 paired resamples of individuals (seed 20261020).

## File groups

| Prefix | Contents |
| --- | --- |
| retrieval | Metrics, paired differences and four mutually exclusive emission groups |
| adjacent | Cell-centre and soft-corridor arms, fallback reasons and paired changes (corridor minus cell centres) |
| shortest | Directed controls on the same decisions (corridor minus shortest); `scope=all` for the main table |
| geometry_audit, continuity | Grid counts by branch and adjacency checks before road refinement |
| destination_agreement | Pooled EAD and 1-km hits on 5,230 shared SimDrive-100 forecasts |
| confidence | Thresholds, matched issuance budgets (pooled accepted percentages) and normalized areas under the risk–coverage curves (fractions, lower is better) |
| families | Counts by winning family before and after the threshold |
| ablation | Family removal, ranking and start-gap checks; no refitting |
| prefix | Prefix fractions, paired contrasts and case counts; `at_end` includes equality at the five-minute boundary |
| weights | One-block perturbations, paired contrasts and quality at the original number of issued forecasts |
| geolife_joint | Full GeoLife Joint Transformer results and selective motion_rank minus Joint Transformer |
| city | SimDrive-100 and the Beijing subset of GeoLife; differences are paired within the same city and split |
| masking | Number of paired masked/original first-query checks and chronological checks; affected counts refer to training exclusions |
| winner_changes | Changes of winner before evidence filtering with and without the soft coherence term; exact ties on the same suffix |
| soft_dest250 | Selective full minus no-soft destination accuracy at 250 m, equal-user differences in percentage points |
| stop_audit | Counts of lost and gained hits, reference stop matches and median errors (metres) on SimDrive-100 |
| exposure | Personally new cases split by the presence of a different user's outer training endpoint within 200 m; all-case EAD with equal user weights |

For city comparisons, `q048` describes motion_rank only. Joint Transformer is a study-specific neural control. [TransGTE](https://github.com/qzl408011458/TransGTE/tree/1c4e72f6dbc68e9bf385c68925f6ed971de83fc4) uses the authors' destination model with city-specific input preparation. Empty cells indicate outputs that the model does not predict. The [training and scoring instructions](../scripts/REPRODUCTION.md) cover both controls. No pretrained checkpoints are distributed.

## Supplementary material

The [supplement directory](supplement/) contains analysis panels in CSV format. In paired tables, `selective` is the proposed method and `control` is the Joint Transformer unless the filename specifies retrieval. For the pre-filter rows in `S3C_retrieval`, the policy column explicitly indicates `admissible`. P300 maps to `short1km`, D250 to `dest250`, D1000 to `dest1km`. Rounding follows the calculation of differences.

| Table | Data and calculations |
| --- | --- |
| S1 | [Scores](supplement/S1_scores.csv) and [paired differences](supplement/S1_mopsi.csv) on Mopsi by split and familiarity. Both splits are pooled within users before averaging. |
| S2 | [Endpoint errors](supplement/S2_endpoint_errors.csv) for the selective policy and the Joint Transformer on common issued cases. Positive reduction = Joint Transformer median minus selective median. Users are resampled with multiplicity; each sampled case contributes to both pooled medians. Intervals are reported for familiar destinations only. |
| S3A | [Returns](supplement/S3A_returns.csv) excluded at evaluation only. Error quantiles are included in S2 under `known_no_returns`. The `known_in_region_r200` subgroup also requires containment in the nearest-centre region of radius exactly 200 m. |
| S3B | Familiar-destination differences from the [Joint Transformer](supplement/S3B_neural.csv) and [top-15 retrieval](supplement/S3B_retrieval.csv), with distinct common-case denominators. |
| S3C | [Threshold counts](supplement/S3C_threshold.csv), [availability](supplement/S3C_overlap.csv), [Mopsi scores](supplement/S3C_mopsi_scores.csv), [common Mopsi outputs](supplement/S3C_mopsi_common.csv), [current position](supplement/S3C_current_position.csv), [neural differences](supplement/S3C_neural.csv) and [common retrieval cases](supplement/S3C_retrieval.csv). The residual error rate divides issued EAD errors by issued forecasts. |
| S4 | [Ranges](supplement/S4_ranges.csv) over 48 single-block variants per dataset, plus the separate `q_both` check. [Matched counts](supplement/S4_matched.csv) pool accepted cases across the 17 emission variants. These are extrema, not confidence intervals. |

[Rebuild and verify](../scripts/REPRODUCTION.md#4-supplement-and-verification) with regenerated outputs or inspect the published aggregates offline. The original 40 CSVs are covered by `reference/SHA256SUMS`; Mopsi, endpoint summaries and TransGTE seed means are covered by `reference/ADDITIONAL_SHA256SUMS`.
