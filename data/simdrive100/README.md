# SimDrive-100

GPS observations from **100 synthetic drivers** in Berlin, Germany. These are simulated car trips, not measurements of real individuals or a representative sample of Berlin residents.

## Release and provenance

The 90-day simulation started on 5 January 2026. Driver schedules included recurring, occasional and single-visit parking locations. The simulation used OMoSim 2.6.3 for synthetic activity patterns and SUMO 1.29.0 for vehicle movement on an OpenStreetMap-derived network. The road network came from the [Geofabrik Berlin extract](https://download.geofabrik.de/europe/germany/berlin/) dated 16 December 2026 (source MD5: `2f17c89c842ed9a90fb70296acd89b92`). The extract is a simulation input, not a reconstruction of historical traffic.

Of 27,896 simulated trips, 20,841 met the study criteria: at least ten observations, duration at least 300 seconds, and at least 20 eligible trips per driver. This directory contains the complete GPS evaluation input: **15,923,895 observations**. It does not contain the excluded trips, parking identifiers, network, activity labels or simulation state. The [road network](../../scripts/ROADS.md) must be prepared separately for grid-path refinement. No semantic data enter prediction.

## Schema

Each XZ-compressed CSV contains ten complete driver histories. Files have a header, comma separators and one observation per second. Read them directly with Python's `lzma` or `pandas.read_csv(..., float_precision="round_trip")`. See [manifest.json](manifest.json) for SHA-256 checksums and row and trip counts.

| Field | Definition |
| --- | --- |
| driver_id | Synthetic history identifier, 1–100 |
| trip_id | Simulated trip identifier; gaps are expected after eligibility filtering |
| utc_s | Unix timestamp in seconds (UTC) |
| longitude | WGS84 longitude, decimal degrees |
| latitude | WGS84 latitude, decimal degrees |

Group by driver and trip, then order by timestamp. Use elapsed seconds for interpolation and Europe/Berlin local departure time for time-of-day similarity. The chronological split uses the earliest floor(0.75 × trip count) trips per driver for training. This yields 15,592 training and 5,249 test trips.

## Evaluation-only stop groups

[evaluation/stops.csv](evaluation/stops.csv) assigns the retained simulated trips to anonymous arrival groups for the retrospective stop analysis. Join on **both** `driver_id` and `trip_id`. Groups are numbered independently per driver by first appearance in increasing trip ID order. Equal numbers across drivers have no meaning. The file contains neither original parking identifiers nor place types. It is not a GPS input. The [manifest](manifest.json) records its checksum separately from the trajectory partitions.

Drivers 86–100 formed the simulation's designated test group. The resulting 821 chronological cases are a sensitivity analysis within the published cohort, not a second dataset.

## Licence and attribution

SimDrive-100 is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The release comprises the ten GPS partitions and the evaluation-only stop groups.

Contains information from OpenStreetMap, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the ODbL 1.0. Map data obtained from [Geofabrik](https://download.geofabrik.de/europe/germany/berlin/).

Retain this notice when redistributing the database. The software licence in the repository root does not apply to the database.
