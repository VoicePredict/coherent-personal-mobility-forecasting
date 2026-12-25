"""Audit the aggregate release. A reference-only check never runs a predictor."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from supplement import build, ROOT

REF = ROOT / "results/reference"
KEYS = "dataset panel group policy scope arm pct score threshold left left_pct right right_pct metric method split alpha population stage initial_status split_label family geometry seed block".split()


def manifest():
    files = []
    for line in (
        (REF / "SHA256SUMS").read_text()
        + "\n"
        + (REF / "ADDITIONAL_SHA256SUMS").read_text()
    ).splitlines():
        if not line.strip():
            continue
        checksum, name = line.split()
        if (
            name in files
            or hashlib.sha256((REF / name).read_bytes()).hexdigest() != checksum
        ):
            raise ValueError(f"{name}: duplicate or checksum mismatch")
        files.append(name)
    return files


def keyed(path):
    return ordered(pd.read_csv(path), path.name)


def ordered(frame, name):
    if frame.empty or np.isinf(frame.select_dtypes("number")).any().any():
        raise ValueError(f"{name}: empty or infinite")
    keys = [key for key in KEYS if key in frame]
    if name == "confidence_matched.csv":
        keys.append("issued")
    if not keys:
        if len(frame) != 1:
            raise ValueError(f"{name}: no unique key")
        return frame
    return frame.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1)


def check_seeds(seed_path, city_path):
    seed = pd.read_csv(seed_path)
    keys = ["panel", "group"]
    columns = [c for c in seed if c == "ead" or c.startswith("dest")]
    counts = seed.groupby(keys).seed.agg(list)
    if len(counts) != 9 or not all(
        sorted(g) == list(range(20260810, 20260815)) for g in counts
    ):
        raise ValueError("Incomplete TransGTE seeds")
    target = (
        pd.read_csv(city_path)
        .query(
            "method=='TransGTE' and policy=='q048' and scope=='all' and group in ['all','known','new']"
        )
        .set_index(keys, verify_integrity=True)
    )
    if (
        seed[columns].isna().any().any()
        or not (seed[columns].ge(0) & seed[columns].le(100)).all().all()
    ):
        raise ValueError("Non-finite or invalid TransGTE scores")
    strata = seed.merge(
        target.reset_index()[keys + ["cases", "users"]],
        on=keys,
        suffixes=("", "_ref"),
        validate="m:1",
    )
    if (
        len(strata) != len(seed)
        or not (
            strata.cases.eq(strata.cases_ref) & strata.users.eq(strata.users_ref)
        ).all()
    ):
        raise ValueError("TransGTE cohort mismatch")
    by_seed = seed.groupby(keys)[columns].mean()
    pd.testing.assert_frame_equal(
        by_seed, target[columns].sort_index(), check_exact=False, atol=1e-6, rtol=0.0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-reference", action="store_true", help="Validate the published CSVs only"
    )
    parser.add_argument(
        "--archived-rescore",
        type=Path,
        help="Explicit alternate source for three files rebuilt from saved TransGTE forecasts",
    )
    parser.add_argument(
        "--mopsi-only",
        action="store_true",
        help="Compare the Mopsi tables, including the endpoint audit",
    )
    args = parser.parse_args()
    if args.from_reference and args.mopsi_only:
        parser.error("Choose either a reference audit or a Mopsi replay")
    if args.archived_rescore and (args.from_reference or args.mopsi_only):
        parser.error("Archived scores require a full replay comparison")
    src = REF if args.from_reference else ROOT / "outputs/tables"
    files = manifest()
    if args.mopsi_only:
        files = [
            name for name in files if name.startswith(("mopsi/", "supplement/mopsi_"))
        ]

    def path(name):
        if args.archived_rescore and name in (
            "city_metrics.csv",
            "city_paired.csv",
            "transgte/seed_means.csv",
        ):
            return args.archived_rescore / Path(name).name
        return src / name

    print("Source:", src)
    if args.archived_rescore:
        print(
            "Using archived TransGTE rescore for both city tables and seed means:",
            args.archived_rescore,
        )
    failures = []
    for name in files:
        try:
            a = keyed(REF / name)
            if not args.from_reference:
                pd.testing.assert_frame_equal(
                    a,
                    keyed(path(name)),
                    check_dtype=False,
                    check_exact=False,
                    atol=1e-6,
                    rtol=0.0,
                )
        except (ValueError, AssertionError, FileNotFoundError, KeyError) as err:
            print(name, str(err)[:220])
            failures.append(name)
    print(f"{len(files) - len(failures)}/{len(files)} aggregate files verified")
    # Still report the independent supplement check if only retrained
    # TransGTE values differ. Such a run must fail the strict check.
    if not args.mopsi_only and set(failures).issubset(
        {"city_metrics.csv", "city_paired.csv", "transgte/seed_means.csv"}
    ):
        check_seeds(path("transgte/seed_means.csv"), path("city_metrics.csv"))
        for name, frame in build(src, args.archived_rescore).items():
            pd.testing.assert_frame_equal(
                keyed(ROOT / "results/supplement" / (name + ".csv")),
                ordered(frame, name),
                check_dtype=False,
                check_exact=False,
                atol=1e-6,
                rtol=0.0,
            )
        print(
            "TransGTE five-seed means agree with their city scores; S1–S4 verified against published panels"
        )
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))
    if args.from_reference:
        print("Reference integrity only; no models were fitted or rerun.")


if __name__ == "__main__":
    main()
