# Road inputs

Only the road-refinement step uses a network. No road graphs are distributed. See [Joensuu](MOPSI.md#joensuu-road-network) for Mopsi. No test trajectories, user identifiers or stop locations are needed to prepare a graph. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0.

## Reference files

Run from the repository root in the base environment. Only the relevant input is needed for a single-dataset run. Supply a local filename; `data/private/` is an ignored example directory.

```bash
python scripts/prepare_roads.py geolife data/private/beijing_common_simplified.graphml
python scripts/prepare_roads.py simdrive100 data/private/berlin.net.xml
```

Source SHA-256 values:

- Beijing GraphML: `0e24245ff32db591b2c5bcb85946e5ea9c574aa1adf45fb5624ed6f22354a0e1`
- Berlin SUMO network: `b1be3c42bda93fd1b1f6a82099ae7ad2e5c6807c6320383c99f378365838b317`

The prepared networks and checksums stay under `outputs/roads/`. A missing network or checksum mismatch is an input error, **not** a per-trip grid fallback. The reference checks require the original snapshots. The recipes below rebuild networks from public data; timestamps, map updates, object order and converter versions can change file digests, topology, road choices and timed positions. For a different snapshot use a separate checkout and append `--allow-alternative` to the preparation command. Omit `--check` when reporting those exploratory runs.

## Beijing

The source is a simplified directed OSMnx 2.1.0 graph saved on 17 July 2026 in WGS84. To build a comparable file in an environment with that package installed:

```python
from pathlib import Path
import osmnx as ox

Path("data/private").mkdir(exist_ok=True, parents=True)
graph = ox.graph_from_bbox(
    bbox=(115.75, 39.65, 117.05, 40.30), network_type="all",
    simplify=True, retain_all=True, truncate_by_edge=True,
)
ox.save_graphml(graph, "data/private/beijing_common_simplified.graphml")
```

Preparation retains street classes listed in `prepare_roads.py`, excluding private or prohibited access. Links are joined at directed junctions. The reference conversion yields 492,497 segments, 484,847 in the largest strongly connected component. This contemporary street network is not a map of historical transport modes.

## Berlin

Use the [Geofabrik Berlin extract](https://download.geofabrik.de/europe/germany/berlin/) dated 16 December 2026 (source MD5 `2f17c89c842ed9a90fb70296acd89b92`). Install the optional Python package `osmium` and SUMO 1.29.0 with `netconvert` on PATH. The extraction selects passenger-road classes in the Berlin simulation envelope using the endpoints of OSM ways.

```bash
python scripts/extract_berlin.py data/private/berlin.osm.pbf
netconvert --osm-files outputs/roads/roads.osm.xml \
  --keep-edges.by-vclass passenger --keep-edges.components 1 \
  --roundabouts.guess --ramps.guess --junctions.join --tls.guess-signals \
  --tls.join --tls.default-type static --geometry.remove --no-turnarounds \
  --output-file data/private/berlin.net.xml
```

One passenger lane per directed road and explicit SUMO turning connections are used. The reference graph has 17,196 edges and 29,200 transitions. The network was also used for simulation.
