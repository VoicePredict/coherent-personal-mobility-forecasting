"""Build directed Beijing street segments; turns require the same OSM junction."""

import ast
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from pyproj import Transformer

import argparse
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "roads"
BE = P / "berlin.net.xml"
EXPECTED = {
    "geolife": "0e24245ff32db591b2c5bcb85946e5ea9c574aa1adf45fb5624ed6f22354a0e1",
    "simdrive100": "b1be3c42bda93fd1b1f6a82099ae7ad2e5c6807c6320383c99f378365838b317",
}

FRAME = {
    "geolife": "+proj=aeqd +lat_0=39.93 +lon_0=116.375 +datum=WGS84 +units=m +no_defs",
    "berlin": "EPSG:32633",
}
ROADS = {"unclassified", "residential", "living_street", "service", "road"}
for kind in ("motorway", "trunk", "primary", "secondary", "tertiary"):
    ROADS.update([kind, kind + "_link"])


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    value = h.hexdigest()
    return value


def tags(s):
    return set(ast.literal_eval(s)) if s.startswith("[") else {s}


def build(BJ, out):
    nodes, keys, ends, pts, offsets = {}, {}, [], [], [0]
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    for _, e in ET.iterparse(BJ):
        if e.tag == ns + "key":
            keys[e.get("id")] = e.get("attr.name")
        elif e.tag == ns + "node":
            d = {keys[v.get("key")]: v.text for v in e}
            nodes[e.get("id")] = len(nodes), (float(d["x"]), float(d["y"]))
            e.clear()
        elif e.tag == ns + "edge":
            a, b = e.get("source"), e.get("target")
            d = {keys[v.get("key")]: v.text for v in e}
            e.clear()
            if (
                a == b
                or not tags(d.get("highway", "")) <= ROADS
                or tags(d.get("access", "")) & {"no", "private"}
            ):
                continue
            u, xy = nodes[a]
            v, ab = nodes[b]
            if xy == ab:
                continue
            line = [xy, ab]
            if "geometry" in d:
                s = d["geometry"]
                assert s.startswith("LINESTRING (") and s.endswith(")")
                line = [tuple(map(float, p.split())) for p in s[12:-1].split(",")]
                if line[-1] == xy:
                    line.reverse()
                assert line[0] == xy and line[-1] == ab
            ends.append((u, v))
            pts.extend(line)
            offsets.append(len(pts))
        elif e.tag == ns + "graph":
            assert e.get("edgedefault") == "directed"
    points = np.column_stack(
        Transformer.from_crs(4326, FRAME["geolife"], always_xy=True).transform(*np.asarray(pts).T)
    )
    assert np.isfinite(points).all() and len(ends) > 0
    print("nodes, directed streets, shape vertices:", len(nodes), len(ends), len(points))
    with out.open("xb") as f:
        np.savez(f, points=points, ends=np.asarray(ends, dtype=np.int32), ptr=np.array(offsets))


def path_for(dataset):
    return BE if dataset == "simdrive100" else P / "beijing.npz"


def verified(dataset):
    path = path_for(dataset)
    marker = path.with_suffix(".sha256")
    if not path.is_file() or not marker.is_file():
        raise FileNotFoundError(
            f"Prepare the {dataset} network with scripts/prepare_roads.py first"
        )
    source, expected = marker.read_text().split()
    if sha(path) != expected:
        raise ValueError(f"{dataset}: prepared graph checksum mismatch")
    if source != EXPECTED[dataset]:
        print(f"WARNING: {dataset} uses a different road snapshot; not a reference reproduction")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare private road inputs, without reading any trips."
    )
    parser.add_argument("dataset", choices=EXPECTED)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--allow-alternative", action="store_true", help="Allow another map for an exploratory run"
    )
    args = parser.parse_args()
    digest = sha(args.source)
    if EXPECTED[args.dataset] != digest and not args.allow_alternative:
        parser.error(
            f"Non-reference map: SHA-256 {digest}. Use --allow-alternative only for a separate experiment."
        )
    P.mkdir(exist_ok=True, parents=True)
    path = path_for(args.dataset)
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        target = Path(tmp) / path.name
        if args.dataset == "geolife":
            build(args.source, target)
        else:
            if ET.parse(args.source).getroot().tag != "net":
                raise ValueError("Expected SUMO net.xml")
            shutil.copyfile(args.source, target)
        target.replace(path)
        path.with_suffix(".sha256").write_text(f"{digest} {sha(path)}\n")
    print("Prepared", verified(args.dataset).relative_to(ROOT))


if __name__ == "__main__":
    main()
