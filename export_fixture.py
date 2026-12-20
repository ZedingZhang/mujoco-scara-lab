"""Export the exact compiled rails as millimetre STL and replay the friction reversal."""
import csv
from collections import Counter
from itertools import product

import mujoco as mj
import numpy as np

from arm import fixture, trial
from asset_check import rail_vertices
from optimize import BASE, OUT, check
from study import loads, pose, save


def stl(flare, knee):
    m = fixture(flare, knee, .5, .5, .25)
    check(m, flare, knee, .5, .5)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    lines = ["solid rails_mm"]
    for g in np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH):
        mesh = m.geom_dataid[g]
        start = m.mesh_faceadr[mesh]
        vertices = rail_vertices(m, d, g).round(4)
        faces = m.mesh_face[start:start+m.mesh_facenum[mesh]]
        edges = Counter((a, b) for face in faces for a, b in zip(face, np.roll(face, -1)))
        if any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
            raise ValueError("Open or non-manifold rail")
        volume = 0.
        for a, b, c in vertices[faces]:
            normal = np.cross(b-a, c-a)
            volume += a @ normal / 6
            normal /= np.linalg.norm(normal)
            lines += ["  facet normal " + " ".join(f"{v:.9g}" for v in normal),
                      "    outer loop"]
            for point in (a, b, c):
                lines.append("      vertex " + " ".join(f"{v:.4f}" for v in point))
            lines += ["    endloop", "  endfacet"]
        expected = (16*18 - flare*(18-knee)/2)*80
        if not np.isclose(volume, expected, rtol=1e-6):
            raise ValueError(f"Rail volume mismatch: {volume} vs {expected} mm^3")
    return "\n".join([*lines, "endsolid rails_mm", ""])


def diagnostic(designs):
    rows = []
    for (f, k), (rail, table) in product(designs, [(.7, .7), (.7, .3), (.3, .7)]):
        m = fixture(f, k, rail, table, .25)
        check(m, f, k, rail, table)
        end = {}

        def log(model, d, tick, target):
            if tick == 1220:
                end.update({field: round(float(v), 6) for field, v in
                            (pose(d) | loads(model, d)).items()})

        result = trial(m, 1.5, "fixed", on_tick=log)
        rows.append(dict(flare_mm=f, knee_mm=k, rail_mu=rail, table_mu=table,
                         dt_ms=.25, release_z_mm=28) | result | end)
    save(OUT / "diagnostic.csv", rows)


if __name__ == "__main__":
    with (OUT / "ranking.csv").open() as file:
        best = next(csv.DictReader(file))
    selected = int(best["flare_mm"]), int(best["knee_mm"])
    for name, design in [("baseline", BASE), ("selected", selected)]:
        (OUT / (name+".stl")).write_text(stl(*design))
    diagnostic([BASE, selected])
