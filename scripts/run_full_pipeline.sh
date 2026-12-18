#!/usr/bin/env bash
# The GeoLife preparation step requires the user's separate licence acceptance.
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in simdrive100 geolife; do
    python scripts/run_motion.py "$dataset" --ablations --workers "${WORKERS:-1}"
    python scripts/report.py "$dataset" --ablations
done
