"""Run inside Blender: the skull ('Plane', mirror and subdivision applied) -> skull_mesh.npz (positions, UVs, faces).

usage: blender --background --factory-startup --disable-autoexec gator_skull.blend --python export.py -- skull_mesh.npz
Teeth get their UVs in the strip u > 0.91 so the texture can colour them apart from the bone.
"""
import sys
import bmesh, bpy
import numpy as np

out = sys.argv[sys.argv.index('--') + 1]
# 'Plane' = the bone (mirror + subdivision), 'Object_194' = the teeth
depsgraph = bpy.context.evaluated_depsgraph_get()
merged, is_tooth = bmesh.new(), []
for name in ('Plane', 'Object_194'):
    source = bpy.data.objects[name]
    part = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph))
    part.transform(source.matrix_world)
    before = len(merged.verts)
    merged.from_mesh(part)
    merged.verts.ensure_lookup_table()
    is_tooth += [name == 'Object_194'] * (len(merged.verts) - before)
bmesh.ops.triangulate(merged, faces=merged.faces)
mesh = bpy.data.meshes.new('skull')
merged.to_mesh(mesh)
merged.free()
obj = bpy.data.objects.new('skull', mesh)
bpy.context.scene.collection.objects.link(obj)
for o in bpy.context.view_layer.objects:
    o.select_set(o == obj)
bpy.context.view_layer.objects.active = obj
while mesh.uv_layers:
    mesh.uv_layers.remove(mesh.uv_layers[0])
mesh.uv_layers.new(name='UVMap')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.003)
bpy.ops.object.mode_set(mode='OBJECT')

co = np.array([v.co for v in mesh.vertices])
tooth = np.array(is_tooth)
assert len(tooth) == len(co)
uvs = mesh.uv_layers.active.data
xyz, uv, faces, seen = [], [], [], {}
for poly in mesh.polygons:
    face = []
    for li in poly.loop_indices:
        v = mesh.loops[li].vertex_index
        u, w = uvs[li].uv
        u = 0.92 + 0.07 * u if tooth[v] else 0.9 * u
        key = (v, round(u, 5), round(w, 5))
        if key not in seen:
            seen[key] = len(xyz)
            xyz.append(co[v])
            uv.append((u, 1 - w))
        face.append(seen[key])
    faces.append(face)
np.savez(out, xyz=np.array(xyz), uv=np.array(uv), faces=np.array(faces))
print('EXPORT', len(xyz), 'vertices', len(faces), 'triangles', int(tooth.sum()), 'tooth vertices')
