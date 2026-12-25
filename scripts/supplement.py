"""Export S1--S4 from regenerated aggregates or, explicitly, the public reference."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANELS = {"geolife": "both", "simdrive100": "chronological"}
METRICS = ["ead", "dest250", "dest1km", "short1km", "route"]


def main_panel(df):
    return df[df.panel.eq(df.dataset.map(PANELS))].copy()


def contrast(scores, pairs, keys, left, right, method="method"):
    """Match the two user-weighted values to the original paired intervals."""
    ids = keys + ["metric"]
    metrics = METRICS + (["coverage"] if "coverage" in scores else [])
    frame = pairs[pairs.metric.isin(metrics)][
        ids + ["users", "delta_pp", "lo95", "hi95"]
    ]
    for name, col in ((left, "selective"), (right, "control")):
        v = scores[scores[method].eq(name)].melt(
            keys + ["cases", "users"], metrics, "metric", col
        )
        frame = frame.merge(
            v,
            on=ids + ["users"] + (["cases"] if col == "control" else []),
            validate="1:1",
            how="left",
        )
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"Incomplete {right} comparison")
    np.testing.assert_allclose(
        frame.selective - frame.control, frame.delta_pp, rtol=0, atol=1e-6
    )
    return frame


def operating(df):
    """Recover integral pooled counts, not counts inferred from user means."""
    rows = []
    for dataset, frame in df[
        (df.group == "all") & (df.scope == "all") & (df.arm == "motion_rank")
    ].groupby("dataset"):
        methods = frame.set_index("policy", verify_integrity=True)
        a, b = methods.loc["admissible"], methods.loc["q048"]
        correct, retained = (round(r.cases * r.pooled_ead / 100) for r in [a, b])
        errors, residual = a.issued - correct, b.issued - retained
        rows.append(
            dict(
                dataset=dataset,
                panel=a.panel,
                cases=a.cases,
                users=a.users,
                admissible=a.issued,
                no_candidate=a.cases - a.issued,
                filtered=a.issued - b.issued,
                issued=b.issued,
                correct=correct,
                retained=retained,
                retained_pct=100 * retained / correct,
                errors=errors,
                withheld=errors - residual,
                withheld_pct=100 * (errors - residual) / errors,
                residual_errors=residual,
                residual_error_pct=100 * residual / b.issued,
            )
        )
    return pd.DataFrame(rows)


def sensitivity(scores, matched):
    rows, counts = [], []
    for ds in PANELS:
        sets = scores[(scores.dataset == ds) & (scores.policy == "q048")].set_index(
            "arm", verify_integrity=True
        )
        base = sets.loc["motion_rank"]
        dif = sets.drop("motion_rank")[["ead", "coverage"]] - base[["ead", "coverage"]]
        blocks = dif.index.str.replace(r"_(?:[1-5]_x(?:80|120)|equal)$", "", regex=True)
        # 48 single-block variants in S4 plus the joint grid/region check.
        if len(dif) != 49 or set(blocks) != {
            "S",
            "G",
            "D",
            "J",
            "q_grid",
            "q_region",
            "q_motion",
            "q_both",
        }:
            raise ValueError("Missing or unexpected sensitivity arm")
        for block, g in dif.groupby(blocks):
            rows.append(
                dict(
                    dataset=ds,
                    block=block,
                    variants=len(g),
                    ead_min=g.ead.min(),
                    ead_max=g.ead.max(),
                    coverage_min=g.coverage.min(),
                    coverage_max=g.coverage.max(),
                )
            )
        fixed = matched[
            (matched.dataset == ds) & matched.arm.str.startswith("q_")
        ].set_index("arm", verify_integrity=True)
        if (
            set(fixed.index) != set(dif.index[dif.index.str.startswith("q_")])
            or not fixed.issued.eq(base.issued).all()
        ):
            raise ValueError("Inconsistent matched-coverage panel")
        counts.append(
            dict(
                dataset=ds,
                issued=int(base.issued),
                variants=len(fixed),
                ead_min=fixed.ead.min(),
                ead_max=fixed.ead.max(),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(counts)


def build(src, city_dir=None):
    def read(name):
        base = (
            city_dir
            if city_dir is not None and name in ("city_metrics", "city_paired")
            else src
        )
        return pd.read_csv(base / (name + ".csv"))

    mp = read("mopsi/performance")
    joint = contrast(
        read("mopsi/joint_performance"),
        read("mopsi/joint_contrasts"),
        ["panel", "group", "scope"],
        "selective",
        "joint",
    )
    pooled = joint[joint.panel == "both"]
    result = {
        "S1_mopsi": joint[
            (joint.scope == "all") & joint.group.isin(["all", "known", "new"])
        ],
        "S3A_returns": pooled[
            (pooled.scope == "all")
            & (pooled.group.eq("all") | pooled.group.str.contains("no_returns"))
        ],
        "S3C_mopsi_common": pooled[(pooled.scope == "common") & pooled.group.eq("all")],
    }
    result["S1_scores"] = read("mopsi/joint_performance").query(
        "scope=='all' and group in ['all','known','new']"
    )[["panel", "group", "method", "users", "cases", "coverage", *METRICS]]
    err = []
    for ds in [*PANELS, "mopsi"]:
        frame = read(f"supplement/{ds}_errors")
        interval = read(f"supplement/{ds}_interval")
        if not frame.dataset.eq(ds).all() or interval.group.tolist() != ["known"]:
            raise ValueError(ds)
        err.append(
            frame.merge(interval, on=["dataset", "group"], how="left", validate="1:1")
        )
    result["S2_endpoint_errors"] = pd.concat(err)
    scores = main_panel(read("retrieval_metrics"))
    pairs = main_panel(read("retrieval_paired"))
    retr = contrast(
        scores,
        pairs,
        ["dataset", "panel", "group", "policy", "scope"],
        "motion_rank",
        "top15_retrieval",
        "arm",
    )
    mr = read("mopsi/contrasts").query("left=='selective' and right=='retrieval'")
    rm = contrast(
        mp, mr, ["panel", "group"], "selective", "retrieval", "policy"
    ).assign(dataset="mopsi", policy="q048", scope="all")
    result["S3B_retrieval"] = (
        pd.concat([retr, rm[rm.panel.eq("both")]])
        .query("group=='known' and policy=='q048'")
        .copy()
    )
    result["S3C_retrieval"] = retr.query("group=='all' and scope=='common'")
    result["S3C_mopsi_scores"] = mp.query(
        "group=='all' and policy in ['selective','retrieval']"
    )[["panel", "policy", "users", "cases", "coverage", *METRICS]]
    result["S3C_current_position"] = read("mopsi/simple_controls").query(
        "group=='all' and scope=='all'"
    )
    base = operating(scores)
    result["S3C_threshold"] = pd.concat(
        [base, read("mopsi/operating").assign(dataset="mopsi")[base.columns]]
    )
    overlap = main_panel(read("retrieval_overlap")).query(
        "group=='all' and policy=='q048'"
    )
    mo = (
        read("mopsi/diagnostics")
        .query("group=='all'")
        .rename(
            columns={
                "common": "both",
                "only_ours": "only_motion_rank",
                "only_top": "only_top15",
            }
        )
        .assign(dataset="mopsi", policy="q048")
    )
    result["S3C_overlap"] = pd.concat([overlap, mo[overlap.columns]])
    # Full GeoLife and urban panels use different column names for the same radii.
    gs = scores.query(
        "dataset=='geolife' and policy=='q048' and scope=='all' and arm=='motion_rank'"
    ).rename(columns={"arm": "method"})
    gt = read("geolife_joint_metrics").assign(method="Joint_Transformer")
    geo = contrast(
        pd.concat([gs, gt]),
        read("geolife_joint_paired").query("group in ['all', 'known']"),
        ["group"],
        "motion_rank",
        "Joint_Transformer",
    ).assign(dataset="geolife", panel="both")
    city = read("city_metrics").query("policy=='q048' and scope=='all'")
    paired = (
        read("city_paired")
        .query("policy=='q048' and scope=='all' and right=='Joint_Transformer'")
        .copy()
    )
    rename = {"dest250m": "dest250", "dest1000m": "dest1km"}
    paired["metric"] = paired.metric.replace(rename)
    city = contrast(
        city.rename(columns=rename),
        paired,
        ["panel", "group"],
        "motion_rank",
        "Joint_Transformer",
    )
    city["dataset"] = city.panel.str.split("_").str[0]
    neural = pd.concat([geo, city])
    result["S3B_neural"] = pd.concat(
        [
            neural.query("dataset!='beijing'"),
            pooled.query("scope=='all'").drop(columns="scope").assign(dataset="mopsi"),
        ]
    ).query("group=='known'")
    result["S3C_neural"] = neural.query("group=='all'")
    result["S4_ranges"], result["S4_matched"] = sensitivity(
        read("weights_metrics"), read("weights_matched")
    )
    result["S3B_neural"] = result["S3B_neural"].query(
        "metric in ['route','short1km','dest250']"
    )
    result["S3C_neural"] = result["S3C_neural"].query(
        "metric in ['dest250','dest1km','short1km']"
    )
    result["S3B_retrieval"] = result["S3B_retrieval"].query("metric in ['ead','route']")
    result["S3A_returns"] = result["S3A_returns"].query("metric=='ead'")
    result["S1_mopsi"] = result["S1_mopsi"].query("metric!='dest1km'")
    result["S3C_retrieval"] = result["S3C_retrieval"].query("metric=='ead'")
    # Neural jobs may finish in a different order. Keep presentation order stable.
    for name in ("S3B_neural", "S3C_neural"):
        result[name] = result[name].sort_values(
            ["dataset", "panel", "metric"], kind="stable"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-reference",
        action="store_true",
        help="Reformat published aggregates without running models",
    )
    args = parser.parse_args()
    src = ROOT / ("results/reference" if args.from_reference else "outputs/tables")
    out = ROOT / "outputs" / ("reference-view" if args.from_reference else "supplement")
    tables = build(src)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table.empty:
            raise ValueError(f"{name}: no rows")
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
        print(name, len(table))


if __name__ == "__main__":
    main()
