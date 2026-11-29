"""Placeholder alligator mesh skinned to the ALLIGATOR skeleton (alligator_reference.skeleton), for the in-game test of
the new skeleton and clips. Same lofted construction as ../build_mesh.py (elliptical body rings along z, tube legs),
but every joint comes from the new skeleton: low long body, sprawled legs, 15 tail bones, jaw hinge behind the eyes.
Written with tools/rbm_write.split() (blocks of <= 42 bones).

usage: python test_mesh.py <skeleton> <out.rbm> [obj]      python API: build(skeleton) -> xyz, uv, faces, weights, bones
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..'))
import skeleton_world, rbm_write
import build_mesh as BM

TEMPLATE = BM.TEMPLATE
# z, half width, half height, centre height
STATIONS = [
    (-0.585, 0.004, 0.004, 0.122), (-0.570, 0.022, 0.012, 0.124), (-0.540, 0.034, 0.016, 0.126),
    (-0.500, 0.040, 0.018, 0.127), (-0.460, 0.046, 0.020, 0.128), (-0.420, 0.056, 0.026, 0.132),
    (-0.390, 0.064, 0.030, 0.134), (-0.360, 0.068, 0.034, 0.134), (-0.330, 0.066, 0.036, 0.132),
    (-0.290, 0.074, 0.040, 0.130), (-0.240, 0.090, 0.046, 0.128), (-0.170, 0.110, 0.052, 0.126),
    (-0.090, 0.122, 0.056, 0.124), (-0.010, 0.126, 0.057, 0.124), (0.070, 0.122, 0.055, 0.125),
    (0.150, 0.105, 0.050, 0.126), (0.220, 0.085, 0.046, 0.124), (0.300, 0.068, 0.042, 0.120),
    (0.400, 0.052, 0.038, 0.114), (0.500, 0.040, 0.034, 0.106), (0.600, 0.030, 0.030, 0.097),
    (0.700, 0.022, 0.026, 0.088), (0.800, 0.015, 0.020, 0.078), (0.900, 0.009, 0.014, 0.068),
    (0.970, 0.003, 0.004, 0.060),
]
CHAIN = ['Head', 'Neck03', 'Neck02', 'Neck01', 'Neck', 'Spine3', 'Spine2', 'Spine1', 'Spine', 'Hips', 'Tail',
         'Tail01', 'Tail02', 'Tail03', 'Tail04', 'Tail05', 'Tail06'] + [f'Tail{i:02d}' for i in range(7, 15)]
LEGS = {'FL': ('Spine3', 'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandIndex1'),
        'FR': ('Spine3', 'RightArm', 'RightForeArm', 'RightHand', 'RightHandIndex1'),
        'BL': ('Hips', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftFootMiddle1'),
        'BR': ('Hips', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightFootMiddle1')}
JAW_Z = -0.378


def tube(points, radii, m=8):
    """Rings perpendicular to the polyline through points."""
    pts = np.array(points, float)
    rings = []
    for i, p in enumerate(pts):
        tg = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        tg /= np.linalg.norm(tg)
        a = np.cross(tg, [0, 1, 0]) if abs(tg[1]) < 0.9 else np.cross(tg, [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(tg, a)
        rw, rh = radii[i]
        rings.append([p + rw * math.cos(2 * math.pi * j / m) * a + rh * math.sin(2 * math.pi * j / m) * b
                      for j in range(m)])
    verts = [v for r in rings for v in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            a_, b_ = i * m + j, i * m + (j + 1) % m
            c_, d_ = (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            faces += [(a_, c_, b_), (b_, c_, d_)]
    return np.array(verts), np.array(faces), m


def build(skeleton):
    names, parents, pos, _ = skeleton_world.world(skeleton)
    P = {n: pos[i] for i, n in enumerate(names)}
    BM.STATIONS = STATIONS                                       # reuse build_mesh's ring/loft on our stations
    bv, bf, buv, zs = BM.body()
    chain_z = [P[n][2] for n in CHAIN]
    parts, skin = [(bv, bf, buv)], []
    for x, y, z in bv:
        wts = {}
        for k, wk in BM.tent(z, chain_z).items():
            wts[CHAIN[k]] = wts.get(CHAIN[k], 0) + wk
        if z < JAW_Z:                                            # lower jaw: under the mouth line
            line = BM.lerp(STATIONS, z, 3) - 0.003
            j = float(np.clip((line - y) / 0.008, 0, 1))
            wts = {'Head': 1 - j, 'Jaw': j} if j > 0 else {'Head': 1.0}
        skin.append(wts)
    for tag, chain in LEGS.items():
        body_bone, b1, b2, b3, b4 = chain
        side = np.sign(P[b1][0])
        root = P[b1] - np.array([0.05 * side, -0.005, 0.0])        # inside the body
        pts = [root, P[b1], P[b2], P[b3], P[b4] + (P[b4] - P[b3]) * 0.4]
        radii = [(0.040, 0.034), (0.030, 0.026), (0.022, 0.020), (0.016, 0.012), (0.024, 0.006)]
        lv, lf, m = tube(pts, radii)
        ring_bones = [{body_bone: 1.0}, {body_bone: 0.3, b1: 0.7}, {b1: 0.5, b2: 0.5}, {b2: 0.4, b3: 0.6}, {b3: 1.0}]
        for i in range(len(pts)):
            skin += [ring_bones[i]] * m
        u0 = {'FL': 0.0, 'FR': 0.25, 'BL': 0.5, 'BR': 0.75}[tag]
        luv = [(u0 + 0.25 * j / m, 0.75 + 0.25 * i / (len(pts) - 1)) for i in range(len(pts)) for j in range(m)]
        parts.append((lv, lf, np.array(luv)))
    for side in ('Left', 'Right'):
        ev, ef, euv = BM.eye(0, tuple(P[side + 'Eye'] - np.array([0, 0.004, 0])), r=0.014)
        parts.append((ev, ef, euv))
        skin += [{'Head': 1.0}] * len(ev)
    xyz = np.concatenate([p[0] for p in parts])
    uv = np.concatenate([p[2] for p in parts])
    faces, off = [], 0
    for v, f, _ in parts:
        faces.append(f + off)
        off += len(v)
    faces = np.concatenate(faces)
    bone = {n: i for i, n in enumerate(names)}
    weights, bones = np.zeros((len(xyz), 4)), np.zeros((len(xyz), 4), int)
    for i, w in enumerate(skin):
        top = sorted(w.items(), key=lambda kv: -kv[1])[:4]
        for k, (n, wk) in enumerate(top):
            weights[i, k], bones[i, k] = wk, bone[n]
    return xyz, uv, faces, weights, bones


def write(skeleton, textures):
    xyz, uv, faces, weights, bones = build(skeleton)
    blocks = rbm_write.split(xyz, uv, faces, weights, bones)
    for b in blocks:
        b['textures'] = textures
    return rbm_write.build_blocks(TEMPLATE, blocks), xyz, uv, faces, blocks


if __name__ == '__main__':
    data, xyz, uv, faces, blocks = write(sys.argv[1], ['wolverine_tset0_dif.dds', 'wolverine_nrm.dds', 'wolverine_mpm.dds'])
    open(sys.argv[2], 'wb').write(data)
    print(f'{len(xyz)} vertices, {len(faces)} triangles, {len(blocks)} block(s) '
          f'{[len(b["palette"]) for b in blocks]} bones, {len(data):,} bytes -> {sys.argv[2]}')
    if len(sys.argv) > 3:
        BM.write_obj(sys.argv[3], xyz, uv, faces)
