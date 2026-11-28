"""Render a learned locomotion trajectory in Blender (Cycles, headless).

    blender -b --factory-startup -P tools/blender/render_motion.py -- traj.json out_dir [--samples 16] [--res 960x540] [--every 2]

Input: trajectory written by tools/gym/evaluate.py --trajectory (per frame,
world-space capsules [x0 y0 z0 x1 y1 z1 r] in MuJoCo coordinates, z-up) and
optionally the Primeva terrain heightmap it was trained on. Each capsule is
rebuilt as a mesh object and keyframed; the camera tracks the torso.
"""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    opts = {"samples": 16, "res": "960x540", "every": 2}
    i = 2
    while i < len(a):
        k = a[i].lstrip("-")
        if k in opts and i + 1 < len(a):
            opts[k] = type(opts[k])(a[i + 1])
            i += 2
        else:
            i += 1
    return a[0], a[1], opts


def capsule_mesh(name, length, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=max(1e-4, length))
    cyl = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=radius, location=(0, 0, length / 2))
    s1 = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=radius, location=(0, 0, -length / 2))
    s2 = bpy.context.object
    for o in (cyl, s1, s2):
        o.select_set(True)
    bpy.context.view_layer.objects.active = cyl
    bpy.ops.object.join()
    cyl.name = name
    cyl.data.materials.append(mat)
    for p in cyl.data.polygons:
        p.use_smooth = True
    return cyl


def terrain_mesh(path, size, n, mat):
    import array
    h = array.array("f")
    with open(path + ".f32", "rb") as f:
        h.frombytes(f.read())
    verts, faces = [], []
    half = size / 2
    step = max(1, n // 160)
    idx = list(range(0, n, step))
    for j in idx:
        for i in idx:
            verts.append((-half + i * size / (n - 1), -half + j * size / (n - 1), h[j * n + i]))
    m = len(idx)
    for j in range(m - 1):
        for i in range(m - 1):
            a = j * m + i
            faces.append((a, a + 1, a + m + 1, a + m))
    me = bpy.data.meshes.new("terrain")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("terrain", me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def principled(name, color, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def main():
    src, out_dir, o = args()
    data = json.loads(Path(src).read_text())
    frames = data["frames"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    skin = principled("skin", (0.42, 0.33, 0.22), 0.7)
    ground = principled("ground", (0.36, 0.30, 0.24), 0.95)
    if data.get("terrain"):
        terrain_mesh(data["terrain"], data["terrain_size_m"], data["terrain_samples"], ground)
    else:
        bpy.ops.mesh.primitive_plane_add(size=60)
        bpy.context.object.data.materials.append(ground)

    caps = []
    for k, c in enumerate(frames[0]):
        a, b, r = Vector(c[0:3]), Vector(c[3:6]), c[6]
        caps.append(capsule_mesh(f"seg{k}", (b - a).length, r, skin))
    torso = caps[0]
    for f, frame in enumerate(frames):
        for ob, c in zip(caps, frame):
            a, b = Vector(c[0:3]), Vector(c[3:6])
            d = b - a
            rot = Vector((0, 0, 1)).rotation_difference(d.normalized()) if d.length > 1e-6 else Matrix.Identity(3).to_quaternion()
            ob.location = (a + b) / 2
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = rot
            ob.keyframe_insert("location", frame=f + 1)
            ob.keyframe_insert("rotation_quaternion", frame=f + 1)
    scene.frame_start, scene.frame_end = 1, len(frames)

    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.65, 0.8, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 35
    scene.collection.objects.link(cam)
    scene.camera = cam
    track = cam.constraints.new("TRACK_TO")
    track.target = torso
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    for f, frame in enumerate(frames):
        c = frame[0]
        mid = (Vector(c[0:3]) + Vector(c[3:6])) / 2
        cam.location = mid + Vector((-1.2, -2.6, 0.9))
        cam.keyframe_insert("location", frame=f + 1)

    w, h = (int(v) for v in o["res"].split("x"))
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = o["samples"]
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.view_settings.view_transform = "AgX"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for f in range(1, len(frames) + 1, o["every"]):
        scene.frame_set(f)
        scene.render.filepath = str(Path(out_dir) / f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("PRIMEVA_MOTION_OK", out_dir)


if __name__ == "__main__":
    main()
