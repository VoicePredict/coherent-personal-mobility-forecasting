# Mopsi Routes 2014

Run from the root of a clean checkout. Use the base interpreter without `-O`; the neural training step uses a separate environment. Only aggregate outputs are intended for distribution. Keep the two real GPS datasets and all individual forecasts private.

## Recordings

Download **Mopsi Routes 2014** from the [University of Eastern Finland](https://cs.uef.fi/mopsi/routes/dataset/). Save the unmodified ZIP (members `routes/<user>/<recording>`) as `data/private/MopsiRoutes2014.zip`, or set `MOPSI_ZIP` to its location. Expected SHA-256:

```text
cd31c5651a5cb98c2c30775a9660d1d8148da68b3048316c11acfc19097e0492
```

The archive is read directly, never extracted. Each file is one recording; no mode is inferred. The same minimum point count, duration and history size as on GeoLife yield 5,722 trips from 32 users. Both chronological and seed-13 random splits have 4,282 training and 1,440 test trips. The pooled 2,880 split cases cover 2,517 distinct test recordings. Departure times use Europe/Helsinki.

## Joensuu road network

Install the graph dependencies in the base environment. Supply an Overpass JSON response as `outputs/mopsi/joensuu.json`. To request the historical snapshot from an Overpass instance with attic data:

```bash
python -m pip install -r requirements.mopsi.txt
mkdir -p outputs/mopsi
curl --fail --get 'https://overpass-api.de/api/interpreter' \
  --data-urlencode 'data=[out:json][timeout:75][date:"2026-12-25T14:44:51Z"];(way["highway"]["area"!="yes"]["access"!="private"](62.48,29.42,62.76,30.10);>;);out body;' \
  -o outputs/mopsi/joensuu.json
```

Source: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. The timestamp is the original response's OSM base time. The original query omitted the date clause. A dated request can return different metadata or ordering. The graph builder uses OSMnx 2.0.7, directed simplification and the article's OSM converter, with a Joensuu-specific working plane (62.62° N, 29.76° E). It does not read the Beijing graph or any GeoLife trajectories.

- Original JSON SHA-256: `54fe365aefcfe24f8762c9398360195c285b86d49aaf21a7d0276e3cf329ed0c`.
- Required prepared index SHA-256 (37,667 directed streets): `d847ce02972c9a5070669b06e12b9d2fbed20da0028e540f803a81e6729e3472`.

The personal stage checks the prepared index, not byte identity of the HTTP response. A different graph can affect route and five-minute scores. For exploratory runs only, execute the six commands in the `mopsi-personal` branch of [reproduce.sh](reproduce.sh) manually, adding `--allow-alternative` to `roads.py`. Do not describe that run as an exact replay.

## Personal and neural runs

In the base environment, with the ZIP and road JSON in place:

```bash
export WORKERS=4
bash scripts/reproduce.sh mopsi-personal
bash scripts/reproduce.sh mopsi-prepare
```

The personal stage runs the fixed method and top-15 retrieval, checks masked inputs and training availability, then computes comparisons and diagnostic counts. No test endpoint or return label enters candidate selection. Returns reach at least 500 m from the origin and end within 200 m of it. They remain in training and testing; S3A excludes them only at scoring time.

Preparation creates two training/test bundles under `outputs/mopsi/joint/`. Test bundles include prefix features but no targets. In the [neural environment](REPRODUCTION.md#2-shared-neural-controls) with CUDA, run:

```bash
bash scripts/reproduce.sh mopsi-train
```

No TransGTE source or training is needed for Mopsi. The shared Joint Transformer trains with five seeds per split. If using a separate machine, handle the bundles as private data, preserve the directory layout, and bring back both `*_pred/` directories and `outputs.sha256`. Use a fresh directory for each training run. In the base environment:

```bash
bash scripts/reproduce.sh mopsi-evaluate
python scripts/verify_release.py --mopsi-only
```

The scoring stage verifies inputs and predictions against local manifests, selects the five-seed medoid and checks trip keys before the paired comparisons. It also recomputes common-case endpoint errors. Compare [11 Mopsi tables](../results/reference/mopsi/) and the two Mopsi files in [the endpoint audit](../results/reference/supplement/). For S1–S4 across all datasets, see [the final checks](REPRODUCTION.md#4-supplement-and-verification).
