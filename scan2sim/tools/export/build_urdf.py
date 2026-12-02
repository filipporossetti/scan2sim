"""Build an ARTICULATED URDF (links + joints + inertias) from machine.yaml and part meshes.

Why it exists: build_physics.py emits N links and ZERO joints — independent rigid bodies,
not a machine. Here you declare the kinematic chain in machine.yaml and this script
assembles it, computing inertias from the real geometry of the scanned parts.

What it does:
  1. reads machine.yaml: links (mesh + mass) and joints (type, axis, ABSOLUTE origin, limits)
  2. validates the structure: exactly one root, no cycles, one parent per child
  3. per link: declared mass (or volume x density), inertia tensor from the shape
  4. converts absolute origins into parent-relative coordinates, as URDF requires
  5. convex collisions with coacd (optional, --collision)
  6. writes scene.urdf + meshes/

Usage:
  python tools/export/build_urdf.py [--spec tools/export/machine.yaml] [--out <dir>] [--collision]
"""
import argparse
import os
import sys

import numpy as np
import trimesh
import yaml


def die(msg):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)


def load_spec(path):
    with open(path) as f:
        spec = yaml.safe_load(f)
    for key in ("links", "joints"):
        if not spec.get(key):
            die(f"machine.yaml: missing section '{key}'")
    return spec


def validate(links, joints):
    """A machine is a tree: one root, one parent per link, no cycles."""
    names = [l["name"] for l in links]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        die(f"duplicate links: {sorted(dup)}")

    roots = [l["name"] for l in links if l.get("root")]
    if len(roots) != 1:
        die(f"exactly one link must have 'root: true', found {len(roots)}: {roots}")
    root = roots[0]

    parent_of = {}
    for j in joints:
        for side in ("parent", "child"):
            if j[side] not in names:
                die(f"joint '{j['name']}': link '{j[side]}' not declared")
        if j["child"] in parent_of:
            die(f"link '{j['child']}' has two parents ({parent_of[j['child']]} e {j['name']})")
        if j["child"] == root:
            die(f"root link '{root}' cannot be a joint child")
        parent_of[j["child"]] = j["name"]

    orfani = set(names) - {root} - set(parent_of)
    if orfani:
        die(f"links with no joint connecting them: {sorted(orfani)}")

    # cycles: walking up from any child must always reach the root
    child_to_parent = {j["child"]: j["parent"] for j in joints}
    for n in names:
        seen, cur = set(), n
        while cur in child_to_parent:
            if cur in seen:
                die(f"kinematic cycle involving '{n}'")
            seen.add(cur)
            cur = child_to_parent[cur]
        if cur != root:
            die(f"'{n}' does not lead back to root '{root}'")
    return root


def inertia_of(mesh, mass):
    """Inertia tensor about the centre of mass, rescaled to the chosen mass.

    A scan mesh is a shell: trimesh treats it as a solid, so the tensor has the right
    SHAPE but the wrong scale. It is normalised onto the true mass.
    """
    m = mesh.copy()
    if not m.is_watertight:
        m.fill_holes()
    vol = abs(m.volume)
    if vol < 1e-9:
        # degenerate: fall back to the bounding-box inertia
        ext = m.extents
        ixx = mass / 12.0 * (ext[1] ** 2 + ext[2] ** 2)
        iyy = mass / 12.0 * (ext[0] ** 2 + ext[2] ** 2)
        izz = mass / 12.0 * (ext[0] ** 2 + ext[1] ** 2)
        return np.diag([ixx, iyy, izz]), m.centroid
    I = m.moment_inertia * (mass / (m.density * vol) if m.density else mass / vol)
    return I, m.center_mass


def xyz(v):
    return " ".join(f"{x:.6f}" for x in v)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--spec", default=os.path.join(here, "machine.yaml"))
    ap.add_argument("--out", default=None, help="default: output/<scene>/urdf")
    ap.add_argument("--collision", action="store_true",
                    help="convex decomposition with coacd (slower, better collisions)")
    args = ap.parse_args()

    spec = load_spec(args.spec)
    base_dir = os.path.dirname(os.path.abspath(args.spec))
    mesh_dir = os.path.join(base_dir, spec.get("mesh_dir", "parts"))
    scene_name = spec.get("name", "machine")
    out = args.out or os.path.normpath(os.path.join(base_dir, "..", "output", scene_name, "urdf"))
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)

    links, joints = spec["links"], spec["joints"]
    root = validate(links, joints)
    print(f"[urdf] structure valid: root '{root}', {len(links)} link, {len(joints)} joints")

    # absolute frame position of each link = the origin of the joint holding it.
    # the root sits at the origin of the gravity-aligned frame.
    origin_abs = {root: np.zeros(3)}
    for _ in range(len(joints)):          # propagate until all are resolved
        for j in joints:
            if j["child"] in origin_abs or j["parent"] not in origin_abs:
                continue
            origin_abs[j["child"]] = np.array(j.get("origin", [0, 0, 0]), float)

    density = float(spec.get("density_default", 1000))
    parts = []
    for l in links:
        name = l["name"]
        src = os.path.join(mesh_dir, l["mesh"])
        if not os.path.exists(src):
            die(f"missing mesh for '{name}': {src}\n"
                f"        segment the scan into moving parts and save them in {mesh_dir}/")
        mesh = trimesh.load(src, force="mesh")
        if mesh.is_empty:
            die(f"empty mesh: {src}")

        mass = l.get("mass_kg")
        if not mass:
            mass = max(abs(mesh.volume) * density, 1e-3)
            print(f"[urdf] {name}: mass not declared -> volume x density = {mass:.1f} kg "
                  f"(WARNING: a scan is a shell, treating it as solid overestimates)")
        mass = float(mass)

        I, com = inertia_of(mesh, mass)
        # each part mesh is exported in its own link frame
        mesh_local = mesh.copy()
        mesh_local.apply_translation(-origin_abs[name])
        rel = os.path.join("meshes", f"{name}.obj")
        mesh_local.export(os.path.join(out, rel))

        collisions = [rel]
        if args.collision:
            try:
                import coacd
                shapes = coacd.run_coacd(coacd.Mesh(mesh_local.vertices, mesh_local.faces))
                collisions = []
                for i, (v, f) in enumerate(shapes):
                    cr = os.path.join("meshes", f"{name}_col{i}.obj")
                    trimesh.Trimesh(v, f).export(os.path.join(out, cr))
                    collisions.append(cr)
                print(f"[urdf] {name}: {len(collisions)} convex hulls")
            except ImportError:
                print(f"[urdf] {name}: coacd unavailable, collision = visual mesh")

        parts.append(dict(name=name, mass=mass, I=I, com=com - origin_abs[name],
                          visual=rel, collisions=collisions))

    # ---- URDF ----
    x = ['<?xml version="1.0"?>', f'<robot name="{scene_name}">']
    for p in parts:
        I, c = p["I"], p["com"]
        x.append(f'  <link name="{p["name"]}">')
        x.append('    <inertial>')
        x.append(f'      <origin xyz="{xyz(c)}" rpy="0 0 0"/>')
        x.append(f'      <mass value="{p["mass"]:.4f}"/>')
        x.append(f'      <inertia ixx="{I[0,0]:.6f}" ixy="{I[0,1]:.6f}" ixz="{I[0,2]:.6f}"'
                 f' iyy="{I[1,1]:.6f}" iyz="{I[1,2]:.6f}" izz="{I[2,2]:.6f}"/>')
        x.append('    </inertial>')
        x.append('    <visual><origin xyz="0 0 0" rpy="0 0 0"/>'
                 f'<geometry><mesh filename="{p["visual"]}"/></geometry></visual>')
        for c_rel in p["collisions"]:
            x.append('    <collision><origin xyz="0 0 0" rpy="0 0 0"/>'
                     f'<geometry><mesh filename="{c_rel}"/></geometry></collision>')
        x.append('  </link>')

    for j in joints:
        # URDF wants the origin RELATIVE to the parent frame
        rel_o = origin_abs[j["child"]] - origin_abs[j["parent"]]
        x.append(f'  <joint name="{j["name"]}" type="{j["type"]}">')
        x.append(f'    <parent link="{j["parent"]}"/>')
        x.append(f'    <child link="{j["child"]}"/>')
        x.append(f'    <origin xyz="{xyz(rel_o)}" rpy="0 0 0"/>')
        if j["type"] in ("prismatic", "revolute", "continuous"):
            x.append(f'    <axis xyz="{xyz(j.get("axis", [0, 0, 1]))}"/>')
        if j["type"] in ("prismatic", "revolute"):
            lim = j.get("limits") or die(f"joint '{j['name']}' of type {j['type']} has no 'limits'")
            x.append(f'    <limit lower="{lim["lower"]}" upper="{lim["upper"]}"'
                     f' effort="{lim.get("effort", 1000)}" velocity="{lim.get("velocity", 1.0)}"/>')
        x.append('  </joint>')
    x.append('</robot>')

    dest = os.path.join(out, "scene.urdf")
    with open(dest, "w") as f:
        f.write("\n".join(x) + "\n")
    print(f"[urdf] wrote {dest}")
    print(f"[urdf] total mass {sum(p['mass'] for p in parts):.1f} kg")
    print(f"[urdf] check in Genesis:  python tools/checks/genesis_check.py {dest}")


if __name__ == "__main__":
    main()
