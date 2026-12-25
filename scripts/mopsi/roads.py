"""Joensuu adapter to the publication's real-data road graph implementation."""

# Load the shared script path and thread settings before numerical imports.
from archive import DATA

import json
import os

import prepare_roads as R

FRAME = "+proj=aeqd +lat_0=62.62 +lon_0=29.76 +datum=WGS84 +units=m +no_defs"
SRC = DATA / "joensuu.json"
NET = DATA / "joensuu.npz"
QUERY = '[out:json][timeout:75];(way["highway"]["area"!="yes"]["access"!="private"](62.48,29.42,62.76,30.10);>;);out body;'
REFERENCE = "d847ce02972c9a5070669b06e12b9d2fbed20da0028e540f803a81e6729e3472"


def network_file(key):
    assert key == "geolife"
    return NET


def configure():
    # Each worker is dedicated to Mopsi, never reuse the Beijing cache.
    R.FRAME["geolife"] = FRAME
    info = json.loads((DATA / "network.json").read_text())
    assert info["frame"] == R.FRAME["geolife"] and info["source"] == R.sha(SRC)
    if info["network"] != REFERENCE:
        print("WARNING: non-reference Joensuu network")
    R.path_for = network_file
    R.EXPECTED["geolife"] = info["source"]
    assert R.sha(R.verified("geolife")) == info["network"]


if __name__ == "__main__":
    R.FRAME["geolife"] = FRAME
    DATA.mkdir(parents=True, exist_ok=True)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-alternative",
        action="store_true",
        help="Use a different map for a non-reference run only",
    )
    args = parser.parse_args()
    os.environ["MPLCONFIGDIR"] = str(DATA / "mpl")
    os.environ["XDG_CACHE_HOME"] = str(DATA / "cache")
    import osmnx as ox

    doc = json.loads(SRC.read_text())
    assert "remark" not in doc
    G = ox.graph._create_graph(iter([doc]), bidirectional=False)
    G = ox.simplification.simplify_graph(G)
    path = DATA / "joensuu.graphml"
    ox.save_graphml(G, filepath=path)
    tmp = NET.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    R.build(path, tmp)
    if R.sha(tmp) != REFERENCE:
        if not args.allow_alternative:
            raise ValueError(
                "Not the reference street index. See MOPSI.md for snapshot details."
            )
        print("WARNING: non-reference road network")
    tmp.replace(NET)
    info = dict(
        source=R.sha(SRC),
        network=R.sha(NET),
        frame=R.FRAME["geolife"],
        query=QUERY,
        osm=doc["osm3s"],
        osmnx=ox.__version__,
    )
    NET.with_suffix(".sha256").write_text(info["source"] + " " + info["network"] + "\n")
    (DATA / "network.json").write_text(json.dumps(info, indent=2) + "\n")
    configure()
