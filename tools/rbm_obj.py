"""Round trip between a skinned .rbm (one block) and a Wavefront OBJ, to reshape a model in Blender.

usage: python rbm_obj.py export in.rbm out.obj [texture.png]   OBJ (v, vt, f) + .mtl, one OBJ vertex per rbm vertex
       python rbm_obj.py import template.rbm in.obj out.rbm   new positions from the OBJ into the template
       python rbm_obj.py check in.rbm                         recompute normals/tangents and compare with the file

import keeps the template's topology: the OBJ must have the same vertex count and triangles (move, scale, sculpt
or proportional-edit vertices in Blender, do not add or delete any; in Blender's OBJ export keep "Triangulated
mesh" and untick "Apply modifiers" side effects that add vertices). Only positions are taken from the OBJ: the
vertex normal, tangent and binormal (second stream, 3 packed u8x3 + pad) are recomputed from the new geometry and
the template's UVs (smooth normals, averaged over vertices that share a position so UV seams do not show), (which slot holds which vector, and its sign, is read from the template itself: the coyote skull stores N, T, -B), and the
file's bounding box (header +21, 6 floats) is updated. File size and everything else stay the same.
"""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from render_rbm import GENERAL_BLOCK


def layout(d):
    """Offsets of the single skinned block: (vstart, nv, sstart, faces array, fstart)."""
    p = 4 + 5 + 12 + 24
    nb = struct.unpack_from('<I', d, p)[0]; p += 4
    assert nb == 1, f'{nb} blocks: only single-block models are supported'
    assert struct.unpack_from('<I', d, p)[0] != GENERAL_BLOCK, 'static (general) block: not supported'
    p += 4 + 29
    for _ in range(8):
        p += 4 + struct.unpack_from('<I', d, p)[0]
    p += 4
    nv = struct.unpack_from('<I', d, p)[0]; p += 4
    vstart = p; p += nv * 20
    n2 = struct.unpack_from('<I', d, p)[0]; p += 4
    assert n2 == nv
    sstart = p; p += n2 * 20
    nbt = struct.unpack_from('<I', d, p)[0]; p += 4
    for _ in range(nbt):
        p += 12 + 2 * struct.unpack_from('<I', d, p + 8)[0]
    nf = struct.unpack_from('<I', d, p)[0]; p += 4
    faces = np.array(struct.unpack_from(f'<{nf}H', d, p)).reshape(-1, 3)
    return vstart, nv, sstart, faces


def read(d):
    vstart, nv, sstart, faces = layout(d)
    xyz = np.array([struct.unpack_from('<3f', d, vstart + i * 20) for i in range(nv)])
    uv = np.array([struct.unpack_from('<2f', d, sstart + i * 20 + 12) for i in range(nv)])
    frames = np.array([[list(d[sstart + i * 20 + 4 * j: sstart + i * 20 + 4 * j + 3]) for j in range(3)]
                       for i in range(nv)], float) / 127.5 - 1
    return xyz, uv, faces, frames


def compute_frames(xyz, uv, faces):
    """Per-vertex normal, tangent, binormal (unit), smooth over shared positions."""
    n = len(xyz)
    p0, p1, p2 = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)                         # area-weighted face normals
    e1, e2 = p1 - p0, p2 - p0
    t1, t2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]
    r = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    ft = (e1 * t2[:, 1:2] - e2 * t1[:, 1:2]) / r[:, None]
    fb = (e2 * t1[:, 0:1] - e1 * t2[:, 0:1]) / r[:, None]
    N, T, B = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(3):
        np.add.at(N, faces[:, k], fn)
        np.add.at(T, faces[:, k], ft)
        np.add.at(B, faces[:, k], fb)
    # smooth normals across UV seams: sum over vertices at the same position
    key = np.round(xyz, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    S = np.zeros((inv.max() + 1, 3))
    np.add.at(S, inv, N)
    N = S[inv]
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    N = unit(N)
    T = unit(T - N * np.sum(T * N, axis=1, keepdims=True))
    B = unit(B - N * np.sum(B * N, axis=1, keepdims=True))
    return N, T, B


def write(template, xyz, order):
    d = bytearray(template)
    vstart, nv, sstart, faces = layout(d)
    assert len(xyz) == nv, f'{len(xyz)} vertices in the OBJ, the model has {nv}'
    _, uv, _, old = read(bytes(d))
    N, T, B = compute_frames(xyz, uv, faces)
    vecs = {'N': N, 'T': T, 'B': B}
    for i in range(nv):
        struct.pack_into('<3f', d, vstart + i * 20, *xyz[i])
        for j, name in enumerate(order):
            vec = -vecs[name[1:]][i] if name.startswith('-') else vecs[name][i]
            v = np.clip(np.round((vec + 1) * 127.5), 0, 255).astype(int)
            d[sstart + i * 20 + 4 * j: sstart + i * 20 + 4 * j + 3] = bytes(v.tolist())
    struct.pack_into('<6f', d, 21, *xyz.min(0), *xyz.max(0))
    return bytes(d)


def frame_order(d):
    """Which stored vector is the normal, the tangent and the binormal (and their signs), from the file itself."""
    xyz, uv, faces, frames = read(d)
    N, T, B = compute_frames(xyz, uv, faces)
    order, score = [], []
    for j in range(3):
        best = max((abs(np.mean(np.sum(frames[:, j] * v, axis=1))), name, np.sign(np.mean(np.sum(frames[:, j] * v, axis=1))))
                   for name, v in (('N', N), ('T', T), ('B', B)))
        order.append(best[1] if best[2] > 0 else '-' + best[1])
        score.append(round(best[0], 3))
    return order, score


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'export':
        src, out = sys.argv[2:4]
        xyz, uv, faces, _ = read(open(src, 'rb').read())
        mtl = os.path.splitext(out)[0] + '.mtl'
        with open(out, 'w') as f:
            f.write(f'# from {os.path.basename(src)}: keep the vertex count and the triangles\n')
            f.write(f'mtllib {os.path.basename(mtl)}\no {os.path.splitext(os.path.basename(src))[0]}\nusemtl skin\n')
            f.writelines(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in xyz)
            f.writelines(f'vt {u:.6f} {1 - v:.6f}\n' for u, v in uv)
            f.writelines(f'f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n' for a, b, c in faces)
        with open(mtl, 'w') as f:
            f.write('newmtl skin\n' + (f'map_Kd {os.path.basename(sys.argv[4])}\n' if len(sys.argv) > 4 else ''))
        print(f'{out}: {len(xyz)} vertices, {len(faces)} triangles')
    elif cmd == 'check':
        print(frame_order(open(sys.argv[2], 'rb').read()))
    elif cmd == 'import':
        template, obj, out = sys.argv[2:5]
        tpl = open(template, 'rb').read()
        order, score = frame_order(tpl)
        assert sorted(o.lstrip('-') for o in order) == ['B', 'N', 'T'] and min(score) > 0.75, (order, score)
        vs, fs = [], []
        for line in open(obj):
            if line.startswith('v '):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                fs.append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
        _, _, faces = layout(tpl)[0], None, layout(tpl)[3]
        assert len(fs) == len(faces) and all(len(f) == 3 for f in fs), 'the triangles changed (count or quads)'
        assert sorted(map(tuple, np.sort(np.array(fs), axis=1))) == sorted(map(tuple, np.sort(faces, axis=1))), \
            'the triangles changed (vertex order or topology)'
        open(out, 'wb').write(write(tpl, np.array(vs), order))
        print(f'{out}: {len(vs)} vertices from {os.path.basename(obj)}, frames recomputed ({"/".join(order)})')
