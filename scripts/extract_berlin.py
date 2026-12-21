"""Extract the SimDrive-100 input streets from a local Berlin OpenStreetMap PBF."""

import argparse
from pathlib import Path
import osmium as o

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pbf", type=Path)
args = parser.parse_args()
src = str(args.pbf)
box = (13.33, 52.46, 13.47, 52.55)
west, south, east, north = box
x = Path("outputs/roads/roads.osm.xml")
x.parent.mkdir(exist_ok=True, parents=True)
roads = {
    "motorway",
    "primary",
    "secondary",
    "trunk",
    "tertiary",
    "residential",
    "unclassified",
    "living_street",
    "motorway_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
    "trunk_link",
}
fp = (
    o.FileProcessor(src)
    .with_locations("flex_mem")
    .with_filter(o.filter.EntityFilter(o.osm.WAY))
    .with_filter(o.filter.TagFilter(*[("highway", k) for k in sorted(roads)]))
)
n = 0
with o.BackReferenceWriter(str(x), src, overwrite=False, remove_tags=False) as wr:
    for w in fp:
        if w.tags.get("access", "") in ("no", "private") or w.tags.get("motor_vehicle", "") in (
            "no",
            "private",
        ):
            continue
        for p in (w.nodes[0], w.nodes[-1]):
            if p.location.valid() and west <= p.lon <= east and south <= p.lat <= north:
                wr.add_way(w)
                n += 1
                break
print("roads", n)
