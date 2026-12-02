"""Package an environment for a simulator: one folder holding both graphics and physics.

A simulator needs two different things from the same room, and they have opposite
requirements. The VISUAL mesh should look like the photograph and is never queried for
contacts, so it can be dense but must still fit in a viewport. The COLLISION geometry is
queried every step and must be cheap, but its shape has to be honest: a single convex
hull of a room fills its own doorways and walls the robot in, so the room is decomposed
into many convex pieces instead - cheap to test, and still full of holes to drive through.

Writes both a URDF (Isaac, ROS) and an MJCF (MuJoCo, Genesis) pointing at the same
meshes, so the folder is self-contained and portable: copy it and it still works.

Usage:
  python tools/export/export_sim.py <environment.ply> <out_dir> [--visual-faces 2500000]
                                 [--collision-faces 120000] [--hulls 192]
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
import trimesh


URDF = """<?xml version="1.0"?>
<robot name="{name}">
  <link name="world"/>
  <link name="{name}">
    <visual><geometry><mesh filename="meshes/visual.obj"/></geometry></visual>
{collisions}  </link>
  <joint name="fixed_to_world" type="fixed">
    <parent link="world"/><child link="{name}"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"""

# A body you pick up: no joint to the world, and the mass properties that a fixed body
# can do without. URDF has no free joint - a link with no parent joint IS floating, and
# the importer is told so (Isaac: "fix base link" off).
URDF_DYNAMIC = """<?xml version="1.0"?>
<robot name="{name}">
  <link name="{name}">
    <inertial>
      <origin xyz="{com}" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia {inertia}/>
    </inertial>
    <visual><geometry><mesh filename="meshes/visual.obj"/></geometry></visual>
{collisions}  </link>
</robot>
"""

MJCF = """<mujoco model="{name}">
  <compiler meshdir="meshes" angle="radian"/>
  <option gravity="0 0 -9.81"{grip}/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1"/></default>
    <default class="collision"><geom group="3"/></default>
  </default>
  <asset>
{assets}  </asset>
  <worldbody>
    <light pos="3 3 8" dir="-0.3 -0.3 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="-3 -3 8" dir="0.3 0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="{half} {half} 0.1" pos="0 0 0"
          rgba="0.82 0.82 0.80 1" condim="3"/>
    <body name="{name}" pos="0 0 0">
{joint}{geoms}    </body>
  </worldbody>
</mujoco>
"""


def solid_surface(mesh, voxel):
    """A closed, consistently oriented surface around the VOLUME the mesh encloses.

    coacd decomposes a volume, and finds it by asking which side of the surface is
    inside. A reconstruction does not always say: the scatola came out of the crop with
    its underside cut open, faces wound both ways and a few non-manifold edges. coacd then
    remeshes it itself, and its remesher wraps each SURFACE in a thin envelope rather than
    filling the volume between them - every wall, 1.3 to 2.8 cm of solid plastic in the
    mesh, became two 5 mm skins with a void in between. A finger closing on it went
    through the outer skin, into the void, and was pushed out the far side at 200 N.

    So the volume is rebuilt first: the cut is capped, every point of a `voxel` grid is
    asked whether it lies inside (ray parity, which a few leftover holes do not break),
    and the surface is read off the solid voxels, one outward quad per solid-empty face.
    Blocky at `voxel`, closed and outward-facing by construction.
    """
    capped = o3d.t.geometry.TriangleMesh.from_legacy(mesh).fill_holes(hole_size=10.0)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(capped)
    V = np.asarray(mesh.vertices)
    lo = V.min(0) - 2 * voxel
    n = np.ceil((V.max(0) + 2 * voxel - lo) / voxel).astype(int)
    grid = np.stack(np.meshgrid(*[lo[i] + voxel * (np.arange(n[i]) + 0.5) for i in range(3)],
                                indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    occ = sc.compute_occupancy(o3d.core.Tensor(grid), nsamples=5).numpy().reshape(n) > 0.5
    # Nothing beyond the mesh's own extent is inside it. The parity test says otherwise
    # right under the cap, which lies exactly on the cut: grazing rays miscount it, and a
    # 2 mm layer of "solid" under the scatola's base had it resting 4 mm off the floor.
    zc = lo[2] + voxel * (np.arange(n[2]) + 0.5)
    occ[:, :, (zc < V[:, 2].min()) | (zc > V[:, 2].max())] = False
    P = np.pad(occ, 1).astype(np.int8)
    quads = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        d = np.diff(P, axis=ax)
        for sgn in (1, -1):                  # +1 empty -> solid along +ax: faces -ax
            c = np.argwhere(d == sgn)
            corners = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                k = c.copy()
                k[:, ax] += 1
                k[:, u] += du
                k[:, v] += dv
                corners.append(k)
            q = np.stack(corners, 1)
            quads.append(q[:, ::-1] if sgn == 1 else q)
    q = np.concatenate(quads)
    Vq, inv = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    F = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]])
    return trimesh.Trimesh((Vq - 1) * voxel + lo, F, process=True), occ.sum() * voxel**3


def mass_properties(hulls, mass):
    """Centre of mass and inertia tensor of `mass` kg spread over the convex pieces.

    The pieces give the SHAPE of the mass distribution and nothing else. Their volume
    times a density would give a mass too, but a wrong one: a decomposition bounds a 2 mm
    plastic wall with pieces a centimetre thick, so the scatola's hulls hold 1.7 litres -
    1.6 kg of polypropylene for a bin that weighs a fifth of that. So the density is
    whatever makes the total come out at the mass that was weighed.

    Each piece's own inertia is about its own centroid; the parallel axis theorem moves
    it onto the common one, I + m (|d|^2 E - d d^T), before they are added up.
    """
    vols = np.array([h.volume for h in hulls])
    rho = mass / vols.sum()
    coms = np.array([h.center_mass for h in hulls])
    com = (vols[:, None] * coms).sum(0) / vols.sum()
    I = np.zeros((3, 3))
    for h, v, c in zip(hulls, vols, coms):
        d = c - com
        I += rho * h.moment_inertia + rho * v * (d @ d * np.eye(3) - np.outer(d, d))
    return com, I


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh"); ap.add_argument("out_dir")
    ap.add_argument("--visual-faces", type=int, default=2_500_000,
                    help="faces kept for the mesh you look at (default: 2500000). It is "
                         "never queried for contacts, so the only limits are the viewport "
                         "and the file size; too low and the photographic detail that "
                         "justified the whole reconstruction is thrown away")
    ap.add_argument("--collision-faces", type=int, default=120_000,
                    help="faces fed to the convex decomposition (default: 120000)")
    ap.add_argument("--hulls", type=int, default=192,
                    help="maximum convex pieces (default: 192). Too few and each piece "
                         "spans metres, bulging into the gaps between the objects it is "
                         "meant to bound - at 64 it puts a 86 cm block on open floor. Too "
                         "many and the engine runs out of memory building a distance field "
                         "per piece: 512 asked for a billion cells and was refused")
    ap.add_argument("--plane-z", type=float, default=-0.005,
                    help="height of the synthetic floor plane, so it can be held out of "
                         "the visual decimation")
    ap.add_argument("--floor-plane", type=float, default=0.05,
                    help="keep geometry below this height out of the convex decomposition "
                         "and declare an analytic ground plane instead. The floor is flat "
                         "and we know exactly where it is; making a solver approximate it "
                         "with hulls spanning metres puts the ground tens of centimetres "
                         "off, which a robot feels immediately")
    ap.add_argument("--name", default="environment",
                    help="what the body is called in the URDF and the MJCF. A scene is an "
                         "environment; a single machine is not, and the name is what you "
                         "address the body by once it is loaded")
    ap.add_argument("--mass", type=float, default=None,
                    help="kg. Makes the body DYNAMIC - free, with this mass and the inertia "
                         "of the convex pieces - so it can be picked up and pushed. Without "
                         "it the body is static, fixed to the world: right for a room or a "
                         "machine, and the only thing a robot can do with it is bump into it")
    ap.add_argument("--friction", type=float, default=0.6,
                    help="sliding friction of the collision pieces, dynamic body only "
                         "(default 0.6: moulded plastic against a rubber finger pad)")
    ap.add_argument("--solid-collision", type=float, default=None, metavar="VOXEL",
                    help="decompose the VOLUME the mesh encloses, rebuilt on a grid of this "
                         "size (metres), not the mesh itself. For an object that will be "
                         "grasped: see solid_surface() for how its walls otherwise come out "
                         "hollow. 0.002 on a bin")
    ap.add_argument("--threshold", type=float, default=0.02,
                    help="coacd concavity threshold: lower means more, tighter pieces")
    a = ap.parse_args()

    os.makedirs(f"{a.out_dir}/meshes/collision", exist_ok=True)
    m = o3d.io.read_triangle_mesh(a.mesh)
    n0 = len(m.triangles)
    ext = np.asarray(m.vertices).max(0) - np.asarray(m.vertices).min(0)
    print(f"[sim] in : {n0:,} faces, {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} m")

    # The floor plane must be held out of the decimation. Quadric simplification is
    # right to collapse a flat surface - a plane really is two triangles - but it
    # destroys the boundary while doing it, and the floor comes back as two triangles
    # covering a quarter of the room. Decimate what stands on the floor, keep the floor.
    if n0 > a.visual_faces:
        cz = np.asarray(m.vertices)[np.asarray(m.triangles)].mean(1)[:, 2]
        is_plane = np.abs(cz - a.plane_z) < 1e-3
        if is_plane.any():
            floor = o3d.geometry.TriangleMesh(m.vertices, m.triangles)
            floor.vertex_colors = m.vertex_colors
            floor.remove_triangles_by_mask(~is_plane); floor.remove_unreferenced_vertices()
            rest = o3d.geometry.TriangleMesh(m.vertices, m.triangles)
            rest.vertex_colors = m.vertex_colors
            rest.remove_triangles_by_mask(is_plane); rest.remove_unreferenced_vertices()
            budget = max(1000, a.visual_faces - len(floor.triangles))
            vis = rest.simplify_quadric_decimation(budget) + floor
            print(f"[sim] floor kept whole: {len(floor.triangles):,} faces held out of "
                  f"the decimation")
        else:
            vis = m.simplify_quadric_decimation(a.visual_faces)
    else:
        vis = m
    vis.compute_vertex_normals()
    o3d.io.write_triangle_mesh(f"{a.out_dir}/meshes/visual.obj", vis)
    # NOT o3d.io.write_triangle_mesh(...).glb: open3d 0.19's glTF writer miscomputes the
    # index buffer view on a mesh this size and writes a file that reports itself as
    # corrupt to every other reader (assimp: "buffer view ... out of range") - silently,
    # no error on write, only on the next thing that tries to open it. Every .glb this
    # pipeline had written, back to the first version, was affected. trimesh's writer
    # does not have the bug and this project already depends on it for the collision
    # pieces below.
    trimesh.Trimesh(np.asarray(vis.vertices), np.asarray(vis.triangles),
                    vertex_colors=np.asarray(vis.vertex_colors)
                    ).export(f"{a.out_dir}/meshes/visual.glb")
    print(f"[sim] visual   : {len(vis.triangles):,} faces")

    col = m.simplify_quadric_decimation(a.collision_faces) if n0 > a.collision_faces else m
    if a.floor_plane > 0:
        cv = np.asarray(col.vertices); cf = np.asarray(col.triangles)
        above = cv[cf].mean(1)[:, 2] > a.floor_plane
        print(f"[sim] excluding {(~above).sum():,} floor faces from the decomposition: "
              f"an analytic plane replaces them")
        col.triangles = o3d.utility.Vector3iVector(cf[above])
        col.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(f"{a.out_dir}/meshes/_collision_input.obj", col)
    tm = trimesh.load(f"{a.out_dir}/meshes/_collision_input.obj", force="mesh")
    preprocess = "auto"
    if a.solid_collision:
        tm, vol = solid_surface(col, a.solid_collision)
        preprocess = "off"                   # closed by construction: remeshing only undoes it
        print(f"[sim] solid: {vol * 1e6:.0f} cm3 enclosed, on a {a.solid_collision * 1000:g} mm grid")
    print(f"[sim] decomposing {len(tm.faces):,} faces into at most {a.hulls} convex "
          f"pieces...")
    import coacd
    parts = coacd.run_coacd(coacd.Mesh(tm.vertices, tm.faces), threshold=a.threshold,
                            max_convex_hull=a.hulls, preprocess_mode=preprocess)
    names = []
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).export(f"{a.out_dir}/meshes/collision/piece_{i:03d}.obj")
        names.append(f"piece_{i:03d}")
    print(f"[sim] collision: {len(names)} convex pieces")
    os.remove(f"{a.out_dir}/meshes/_collision_input.obj")

    # A static run must not leave a dynamic run's mass behind: isaac_scene.sh reads the
    # file's presence as "make it a rigid body".
    inertia_json = f"{a.out_dir}/inertia.json"
    if os.path.exists(inertia_json):
        os.remove(inertia_json)
    if a.mass is not None:
        com, I = mass_properties([trimesh.Trimesh(v, f) for v, f in parts], a.mass)
        evals, evecs = np.linalg.eigh(I)
        if np.linalg.det(evecs) < 0:          # a rotation, not a reflection
            evecs[:, 2] *= -1
        q = trimesh.transformations.quaternion_from_matrix(
            np.block([[evecs, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
        json.dump({"mass": a.mass, "center_of_mass": com.tolist(), "inertia": I.tolist(),
                   "principal_moments": evals.tolist(), "principal_axes_wxyz": q.tolist(),
                   "friction": a.friction,
                   "note": "body frame = mesh frame; inertia about the centre of mass, kg m2"},
                  open(inertia_json, "w"), indent=2)
        print(f"[sim] dynamic: {a.mass:g} kg, centre of mass {np.round(com, 3).tolist()} m, "
              f"principal inertia {np.round(evals * 1e3, 3).tolist()} g m2")

    # MJCF gets an analytic plane for the ground; URDF has no such primitive, so there
    # it is a thin box instead. Either way the ground is exact, and only the geometry
    # standing on it goes through the decomposition.
    urdf_names = list(names)
    if a.floor_plane > 0:
        box = trimesh.creation.box(extents=(ext[0] * 1.2, ext[1] * 1.2, 0.10))
        box.apply_translation((0, 0, -0.05))
        box.export(f"{a.out_dir}/meshes/collision/ground.obj")
        urdf_names.append("ground")
    coll = "".join(f'    <collision><geometry>'
                   f'<mesh filename="meshes/collision/{n}.obj"/></geometry></collision>\n'
                   for n in urdf_names)
    if a.mass is None:
        urdf = URDF.format(name=a.name, collisions=coll)
    else:
        urdf = URDF_DYNAMIC.format(
            name=a.name, collisions=coll, mass=f"{a.mass:g}",
            com=" ".join(f"{x:.6f}" for x in com),
            inertia=(f'ixx="{I[0,0]:.8g}" ixy="{I[0,1]:.8g}" ixz="{I[0,2]:.8g}" '
                     f'iyy="{I[1,1]:.8g}" iyz="{I[1,2]:.8g}" izz="{I[2,2]:.8g}"'))
    open(f"{a.out_dir}/{a.name}.urdf", "w").write(urdf)

    assets = '    <mesh name="visual" file="visual.obj"/>\n' + "".join(
        f'    <mesh name="{n}" file="collision/{n}.obj"/>\n' for n in names)
    # Dynamic: an explicit <inertial> so MuJoCo does not derive one from the pieces' volume
    # (the 1.6 kg of the docstring above), and friction on the pieces, where contacts are.
    fr = f' friction="{a.friction:g} 0.005 0.0001"' if a.mass is not None else ""
    geoms = '      <geom type="mesh" mesh="visual" class="visual"/>\n' + "".join(
        f'      <geom type="mesh" mesh="{n}" class="collision"{fr}/>\n' for n in names)
    joint = ""
    if a.mass is not None:
        joint = (f'      <freejoint name="{a.name}_free"/>\n'
                 f'      <inertial pos="{" ".join(f"{x:.6f}" for x in com)}" mass="{a.mass:g}" '
                 f'fullinertia="{I[0,0]:.8g} {I[1,1]:.8g} {I[2,2]:.8g} '
                 f'{I[0,1]:.8g} {I[0,2]:.8g} {I[1,2]:.8g}"/>\n')
    open(f"{a.out_dir}/scene.xml", "w").write(
        # elliptic cone and impratio 10, MuJoCo's own advice for grasping: with the default
        # pyramidal cone friction is soft and a held object creeps down through the fingers
        # - the scatola slid 18 mm in a 5 N pinch that 2 x 0.6 x 5 N = 6 N of friction holds
        MJCF.format(name=a.name, assets=assets, geoms=geoms, joint=joint,
                    grip=' cone="elliptic" impratio="10"' if a.mass is not None else "",
                    half=f"{max(ext[:2]) :.1f}"))

    if a.mass is None:
        body_line = "Import as a STATIC body: it is one fixed joint to world, with no mass and no inertia."
    else:
        body_line = f"""Import as a DYNAMIC body: turn "fix base link" OFF. It is one free link of
  {a.mass:g} kg, centre of mass at {np.round(com, 3).tolist()} m, the full inertia tensor
  written in the <inertial> tag (and in inertia.json, with its principal axes). The
  inertia is the SHAPE of the convex pieces scaled to the weighed mass, not their volume
  times a density: the pieces are much thicker than the real walls. Friction is not in
  URDF - set {a.friction:g} on the physics material. In the MJCF it is on every piece already."""
    plane_line = (f"an analytic plane in the MJCF, a {0.10:.2f} m box (ground.obj) in the URDF"
                  if a.floor_plane > 0 else "part of the decomposed geometry")
    open(f"{a.out_dir}/README.txt", "w").write(f"""\
{a.name.upper()} FOR SIMULATION - graphics and physics, self-contained in this folder.

  size   {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} m, floor at z = 0, up is +Z, metres.

WHAT TO LOAD
  Isaac / ROS   import {a.name}.urdf
  MuJoCo        mujoco.viewer on scene.xml
  Genesis       scene.add_entity(gs.morphs.MJCF(file="scene.xml"))

  Load ONE of them, and nothing else. Both files describe the same body and point at
  the same meshes, so the folder can be copied anywhere as long as it is copied whole -
  the paths inside are relative. Do not also load the source .ply: it would put a
  second body on top of this one, and a physics engine ejects overlapping bodies.

WHAT IS IN IT, AND WHY THERE ARE TWO GEOMETRIES
  meshes/visual.obj        {len(vis.triangles):,} faces. This is what a camera sees, and it is
                           never queried for contacts.
  meshes/collision/        {len(names)} convex pieces. This is what the robot hits, and it is
                           never drawn.

  The split is not an optimisation, it is a necessity. Rendering happens once a frame on
  a GPU that eats millions of triangles without noticing. Contact is queried by the
  solver many times per step, and against convex shapes it is a cheap algorithm - against
  {len(vis.triangles):,} arbitrary triangles it is not possible at all. So the room is
  described twice: once to look at, once to touch, in the same coordinates.

  The room is broken into many convex pieces rather than one. A single convex hull of a
  room fills its own doorways and the gaps between its machines, and walls the robot in.

THE FLOOR
  The floor is {plane_line}.
  It is exact by construction, so nothing sinks through it and nothing hovers.

  The reconstructed floor is deliberately NOT used: photogrammetry on a featureless
  concrete floor domes it upwards - by a median of 25 cm on the scene this pipeline was
  built for - and a robot would drive over dunes. It is replaced by the plane.

IN ISAAC, CHECK THE IMPORTER
  Collision approximation must be CONVEX HULL. The pieces are already convex, so
  "convex decomposition" redoes work already done, and "bounding box" would replace the
  room with {len(names)} boxes.
  {body_line}

IF THE ROBOT STILL HITS FLOOR THAT IS NOT THERE
  Convex pieces bulge into concave space - it is what convex means - so the largest ones
  swallow the floor between the furniture they enclose. Use heightfield.npz instead, written
  beside this folder (Genesis: gs.morphs.Terrain): exact on the ground, and with no
  volume it cannot bulge into anywhere. What it cannot represent is an overhang, so the
  space under a table becomes solid. For a robot that drives on the floor that is the
  safe direction to be wrong in.

COLOURS
  visual.obj carries colour per vertex, in the extended OBJ form: six numbers on each
  v line, three of position and three of colour. There is no .mtl and no texture.
  Genesis reads it. Blender needs a Color Attribute node to show it. If a viewer shows
  the room grey, the colours are still there and it is the reader that ignores them; the
  robust fix is baking them into a UV texture.
""")
    print(f"[sim] -> {a.out_dir}/{a.name}.urdf and scene.xml")


if __name__ == "__main__":
    main()
