# Inputs

[SimDrive-100 GPS records](simdrive100/) are included. Follow the [separate road input instructions](../scripts/ROADS.md) for both datasets. Each partition is verified against the manifest before use.

## GeoLife GPS Trajectories, release 1.3

Obtain the dataset from [Microsoft Research](https://www.microsoft.com/en-us/download/details.aspx?id=52367) under its own terms. Choose **one** of these preparation methods from the repository root:

```bash
# Download after accepting the Microsoft terms
python scripts/setup_geolife.py --accept-license

# Or use an existing archive
python scripts/setup_geolife.py --archive "data/private/Geolife Trajectories 1.3.zip"

# Or use the extracted directory containing Data/
python scripts/setup_geolife.py --raw-root "data/private/Geolife Trajectories 1.3"
```

The expected ZIP is 313,164,406 bytes, SHA-256 `1107c5ac064d0a23c8d021a8736a77e53abc75b227062e6260342c6a8d86bdb6`. The archive modes verify this digest. An extracted directory can only be checked for structure and counts: 182 user directories, 18,670 PLT files and 69 label files.

One PLT file is one trip. If a disallowed mode is explicitly labelled, the entire trip is excluded. Allowed modes are train, taxi, walk, bus, subway, car, bike and unknown. Recording gaps and high implied speeds are audited, not used to split trips. The inclusion thresholds are ten valid points, at least five minutes and at least 20 eligible trips per person. The study input has 103 users, 16,764 trips and 23,608,980 observations.

Intermediate files are written to `outputs/private/source_preparation/`. Pass `--force-prepare` to rebuild the local export after changing the input. Keep all GeoLife inputs, processed files and case-level outputs private.
