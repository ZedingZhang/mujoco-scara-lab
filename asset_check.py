"""Preflight for this SCARA cell. All modifications in the fault tests are in memory."""
import copy
import math
from functools import lru_cache

import mujoco as mj
import numpy as np

from arm import DROP, PICK, OPEN, ik, trajectory


@lru_cache(None)
def limits():
    commands = np.array([cmd for height in (.026, .028, .030)
                         for _, cmd in trajectory(DROP, height)])
    return commands.min(axis=0), commands.max(axis=0)


def rail_vertices(m, d, geom):
    """Undo the mesh compiler's centering/rotation. Return fixture-local mm."""
    mesh = int(m.geom_dataid[geom])
    start = m.mesh_vertadr[mesh]
    local = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
    world = local @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
    return (world - d.mocap_pos[0]) * 1000


def inspect(m, flare, knee, rail_mu, table_mu):
    """Return failed checks and the effective coefficients from five static probes."""
    errors, measured = [], {}
    part, body = m.geom("workpiece"), m.body("part")
    size = np.array([.030, .020, .012])
    if part.type[0] != mj.mjtGeom.mjGEOM_BOX or not np.allclose(2*part.size, size):
        errors.append("part_dimensions")
    if not math.isclose(body.mass[0], .020, rel_tol=1e-6):
        errors.append("part_mass")
    inertia = .020 / 12 * ((size**2).sum()-size**2)
    if not np.allclose(body.inertia, inertia, rtol=1e-6, atol=1e-12):
        errors.append("part_inertia")
    lo, hi = limits()
    if (not m.jnt_limited[:6].all() or not np.all(m.jnt_range[:6, 0] <= lo)
            or not np.all(m.jnt_range[:6, 1] >= hi)):
        errors.append("joint_range")

    d = mj.MjData(m)
    d.qpos[:6] = d.ctrl[:] = ik(PICK, .083, OPEN)
    mj.mj_forward(m, d)
    if any(c.dist < -1e-6 for c in d.contact):
        errors.append("initial_overlap")

    probes = {"table": (m.geom("table").id, PICK, .00598, table_mu),
              "pad_l": (m.geom("pad_l").id, PICK-.0081, .083, 1.5),
              "pad_r": (m.geom("pad_r").id, PICK+.0081, .083, 1.5)}
    for sign, name in [(1, "east"), (-1, "west")]:
        ids = np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_MESH) &
                             (m.geom_dataid == m.mesh(name).id))
        if len(ids) != 1:
            errors.append(name+"_mesh")
            continue
        g = int(ids[0])
        verts = rail_vertices(m, d, g)
        # Compare the entire profile, including both end faces, within 0.001 mm.
        profile = [(16, 0), (32, 0), (32, 18), (16+flare, 18)]
        if flare:
            profile.append((16, knee))
        expected = np.array([(sign*x, y, z) for x, z in profile for y in (-40, 40)])
        if (len(verts) != len(expected) or not np.all(
                np.linalg.norm(expected[:, None]-verts, axis=2).min(axis=1) < .001)):
            errors.append(name+"_geometry")
        probes[name] = (g, DROP+sign*.0011, .0061, rail_mu)

    # Controlled overlap on disposable data only. Test actual contact pairs, not tags.
    for name, (geom, x, z, expected_mu) in probes.items():
        d.qpos[6], d.qpos[8] = x, z
        mj.mj_forward(m, d)
        contacts = [c for c in d.contact if {geom, part.id} == set(c.geom)
                    and c.efc_address >= 0]
        if not contacts:
            errors.append(name+"_collision")
        else:
            measured[name] = float(contacts[0].friction[0])
            if any(not np.allclose(c.friction[:2], expected_mu) for c in contacts):
                errors.append(name+"_friction")
    return errors, measured


def faults(model):
    """Each mutation starts from a separate clean model."""
    def mutate(m, code):
        if code == "part_dimensions":
            m.geom("workpiece").size[:] /= 1000
        elif code == "part_mass":
            m.body("part").mass[0] *= 1000
        elif code == "part_inertia":
            m.body("part").inertia[0] *= 2
        elif code == "joint_range":
            m.joint("z").range[1] = .07
        elif code == "pad_l_collision":
            g = m.geom("pad_l")
            g.contype[0] = g.conaffinity[0] = 0
        elif code == "initial_overlap":
            m.qpos0[8] -= .001
        elif code == "east_geometry":
            m.geom_pos[np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_MESH) &
                                      (m.geom_dataid == m.mesh("east").id))[0], 0] += .001
        elif code == "east_friction":
            m.geom("workpiece").friction[0] = .8

    for code in ("part_dimensions", "part_mass", "part_inertia", "joint_range",
                 "pad_l_collision", "initial_overlap", "east_geometry", "east_friction"):
        m = copy.copy(model)
        mutate(m, code)
        errors, _ = inspect(m, 4, 8, .5, .5)
        if code not in errors:
            raise RuntimeError(f"Missed fault {code}: {errors}")
        yield dict(injected=code, detected="|".join(errors))
