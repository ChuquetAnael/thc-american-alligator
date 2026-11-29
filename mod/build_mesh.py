"""Procedural low-poly American alligator, skinned to the WOLVERINE skeleton (so its clips, ragdolls and state machines
can be reused), written as a game .rbm (tools/rbm_write.py) and as an OBJ for Blender.

The body is a loft of elliptical rings along z (head toward -z, tail toward +z, y up, metres, the wolverine's frame):
snout, skull with eye ridges, neck, trunk with a row of dorsal scutes, a long tapering tail; four splayed legs are
lofted tubes ending in a flat foot. Skin weights: "tent" functions along z for the central chain (Jaw, Head, Neck*,
Spine*, Hips, Tail*), along the leg's height for the legs (body -> Arm/UpLeg -> ForeArm/Leg -> Hand/Foot).

usage: python build_mesh.py [out_dir]     writes alligator.rbm, alligator.obj, alligator_check.png (needs numpy, PIL)
Everything is a first draft meant to be refined (Blender: export OBJ, edit WITHOUT changing vertex order if the
weights are to be kept; a new writer pass can re-skin any OBJ).
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
import rbm_write, skeleton_world

SKELETON = os.path.join(HERE, '..', '..', 'analysis', 'wolverine', 'model', 'wolverine_reference.skeleton')
TEMPLATE = os.path.join(HERE, '..', 'mandarin_model', 'mandarin_duck_female_lod1-a.rbm')
NAMES, PARENTS, BONE_POS, _ = skeleton_world.world(SKELETON)
BONE = {n: i for i, n in enumerate(NAMES)}
RING = 16

# stations: z, half width, half height, centre height, flat-belly exponent
STATIONS = [
    (-0.640, 0.004, 0.004, 0.150), (-0.625, 0.020, 0.012, 0.152), (-0.590, 0.036, 0.020, 0.156),
    (-0.540, 0.042, 0.024, 0.160), (-0.490, 0.046, 0.026, 0.164), (-0.440, 0.054, 0.030, 0.170),
    (-0.400, 0.070, 0.038, 0.178), (-0.360, 0.088, 0.050, 0.188), (-0.320, 0.092, 0.060, 0.194),
    (-0.280, 0.088, 0.064, 0.192), (-0.230, 0.092, 0.070, 0.188), (-0.170, 0.110, 0.080, 0.184),
    (-0.100, 0.130, 0.090, 0.182), (-0.020, 0.145, 0.096, 0.180), (0.060, 0.150, 0.098, 0.180),
    (0.140, 0.146, 0.096, 0.180), (0.210, 0.126, 0.088, 0.178), (0.280, 0.100, 0.076, 0.174),
    (0.340, 0.078, 0.064, 0.170), (0.400, 0.058, 0.052, 0.164), (0.450, 0.042, 0.042, 0.158),
    (0.495, 0.028, 0.032, 0.152), (0.530, 0.014, 0.020, 0.147), (0.552, 0.004, 0.006, 0.144),
]
SPINE_JOINTS = ['Jaw', 'Head', 'Neck03', 'Neck02', 'Neck01', 'Neck', 'Spine3', 'Spine2', 'Spine1', 'Spine', 'Hips',
                'Tail', 'Tail01', 'Tail02', 'Tail03', 'Tail04', 'Tail05', 'Tail06']
SPINE_Z = [BONE_POS[BONE[n]][2] for n in SPINE_JOINTS]
LEGS = {   # side sign, end of the trunk (z), the leg's chain, foot spread
    'FL': (-1, -0.115, ['Spine3', 'LeftArm', 'LeftForeArm', 'LeftHand']),
    'FR': (1, -0.115, ['Spine3', 'RightArm', 'RightForeArm', 'RightHand']),
    'BL': (-1, 0.150, ['Hips', 'LeftUpLeg', 'LeftLeg', 'LeftFoot']),
    'BR': (1, 0.150, ['Hips', 'RightUpLeg', 'RightLeg', 'RightFoot']),
}


def lerp(table, z, k):
    zs = [s[0] for s in table]
    return float(np.interp(z, zs, [s[k] for s in table]))


def ring(z, k, ridge=0.0):
    """One elliptical ring of the body at z: positions (RING, 3) and the angle of every point."""
    w, h, cy = lerp(STATIONS, z, 1), lerp(STATIONS, z, 2), lerp(STATIONS, z, 3)
    pts = []
    for j in range(RING):
        a = 2 * math.pi * j / RING
        c, s = math.cos(a), math.sin(a)
        p = 2.0 if s > 0 else 3.4                           # the belly is flatter than the back
        x = w * math.copysign(abs(c) ** (2 / p), c)
        y = h * math.copysign(abs(s) ** (2 / p), s)
        if s > 0.7 and abs(c) < 0.55:                       # dorsal scutes: a bump on every other ring
            y += ridge
        pts.append((x, cy + y, z))
    return pts


def loft(rings, close_start=True, close_end=True):
    n = len(rings)
    verts = [p for r in rings for p in r]
    faces = []
    for i in range(n - 1):
        for j in range(RING):
            a, b = i * RING + j, i * RING + (j + 1) % RING
            c, d = (i + 1) * RING + j, (i + 1) * RING + (j + 1) % RING
            faces += [(a, c, b), (b, c, d)]
    return verts, faces


def body():
    zs = list(np.arange(STATIONS[0][0], STATIONS[-1][0] + 1e-6, 0.026))
    zs = sorted(set(zs + [s[0] for s in STATIONS if s[0] > -0.62]))
    rings = []
    for i, z in enumerate(zs):
        ridge = 0.012 if (i % 2 == 0 and -0.30 < z < 0.46) else 0.0
        rings.append(ring(z, i, ridge))
    v, f = loft(rings)
    uv = [(i / (len(zs) - 1), 0.0 + 0.7 * j / RING) for i in range(len(zs)) for j in range(RING)]
    return np.array(v), np.array(f), np.array(uv), zs


def leg(tag):
    side, z0, chain = LEGS[tag]
    cx = 0.115 * side
    joints = [(cx, 0.140, z0), (cx + 0.055 * side, 0.085, z0 - 0.006), (cx + 0.085 * side, 0.040, z0 - 0.012),
              (cx + 0.095 * side, 0.012, z0 - 0.045)]
    radii = [(0.052, 0.048), (0.040, 0.036), (0.032, 0.030), (0.052, 0.012)]     # (half width, half height)
    rings = []
    m = 8
    for (x, y, z), (rw, rh) in zip(joints, radii):
        rings.append([(x + rw * math.cos(2 * math.pi * j / m), y + rh * math.sin(2 * math.pi * j / m), z + 0.0)
                      for j in range(m)])
    verts = [p for r in rings for p in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            faces += [(a, c, b), (b, c, d)]
    t = np.array([i / (len(rings) - 1) for i in range(len(rings)) for _ in range(m)])
    u0 = {'FL': 0.0, 'FR': 0.25, 'BL': 0.5, 'BR': 0.75}[tag]
    uv = [(u0 + 0.25 * j / m, 0.75 + 0.25 * i / (len(rings) - 1)) for i in range(len(rings)) for j in range(m)]
    return np.array(verts), np.array(faces), np.array(uv), t


def eye(side, pos=(0.0, 0.0, 0.0), r=0.016):
    """A small flattened sphere on the skull (eye ridge)."""
    cx, cy, cz = pos
    verts, faces = [(cx, cy + r, cz)], []
    rows, m = 3, 8
    for i in range(1, rows + 1):
        phi = math.pi / 2 * i / rows
        for j in range(m):
            th = 2 * math.pi * j / m
            verts.append((cx + r * math.sin(phi) * math.cos(th), cy + r * 0.6 * math.cos(phi), cz + r * math.sin(phi) * math.sin(th)))
    for j in range(m):
        faces.append((0, 1 + j, 1 + (j + 1) % m))
    for i in range(rows - 1):
        for j in range(m):
            a, b = 1 + i * m + j, 1 + i * m + (j + 1) % m
            c, d = 1 + (i + 1) * m + j, 1 + (i + 1) * m + (j + 1) % m
            faces += [(a, b, c), (b, d, c)]
    return np.array(verts), np.array(faces), np.array([(0.02, 0.725)] * len(verts))


def tent(z, knots):
    """Tent weights of a chain of joints at z (knots ascending): returns {knot index: weight}."""
    if z <= knots[0]:
        return {0: 1.0}
    if z >= knots[-1]:
        return {len(knots) - 1: 1.0}
    i = int(np.searchsorted(knots, z) - 1)
    t = (z - knots[i]) / (knots[i + 1] - knots[i])
    return {i: 1 - t, i + 1: t}


def build():
    bv, bf, buv, zs = body()
    parts = [(bv, bf, buv)]
    skin = []                                                    # one {bone name: weight} per vertex
    head_cy = lerp(STATIONS, -0.36, 3)
    for v in bv:
        x, y, z = v
        wts = {}
        for k, wk in tent(z, SPINE_Z).items():
            wts[SPINE_JOINTS[k]] = wts.get(SPINE_JOINTS[k], 0) + wk
        if z < -0.30:                                            # the lower jaw: everything under the mouth line
            line = lerp(STATIONS, z, 3) - 0.004
            j = float(np.clip((line - y) / 0.012, 0, 1))
            if j > 0:
                wts = {n: w * (1 - j) for n, w in wts.items()}
                wts['Jaw'] = wts.get('Jaw', 0) + j
                if z < -0.40:
                    wts = {n: w for n, w in wts.items() if n in ('Jaw', 'Head')}
                    wts['Head'] = wts.get('Head', 0) + (1 - j) * 1e-3
        skin.append(wts)
    for tag in LEGS:
        lv, lf, luv, t = leg(tag)
        chain = LEGS[tag][2]
        knots = [0.0, 0.35, 0.7, 1.0]
        for tt in t:
            wts = {}
            for k, wk in tent(tt, knots).items():
                wts[chain[k]] = wts.get(chain[k], 0) + wk
            skin.append(wts)
        parts.append((lv, lf, luv))
    for side in (-1, 1):
        ev, ef, euv = eye(side, (0.052 * side, lerp(STATIONS, -0.355, 3) + 0.058, -0.355))
        parts.append((ev, ef, euv))
        skin += [{'Head': 1.0}] * len(ev)
    xyz = np.concatenate([p[0] for p in parts])
    uv = np.concatenate([p[2] for p in parts])
    faces, off = [], 0
    for v, f, _ in parts:
        faces.append(f + off)
        off += len(v)
    faces = np.concatenate(faces)
    palette = sorted({n for w in skin for n in w}, key=lambda n: BONE[n])
    assert len(palette) <= 42, palette
    weights = np.zeros((len(xyz), 4))
    local = np.zeros((len(xyz), 4), int)
    for i, w in enumerate(skin):
        top = sorted(w.items(), key=lambda kv: -kv[1])[:4]
        for k, (n, wk) in enumerate(top):
            weights[i, k] = wk
            local[i, k] = palette.index(n)
    return xyz, uv, faces, weights, local, [BONE[n] for n in palette], palette


def write_obj(path, xyz, uv, faces):
    with open(path, 'w') as f:
        f.write('o alligator\n')
        f.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in xyz)
        f.writelines(f'vt {u:.5f} {1 - v:.5f}\n' for u, v in uv)
        f.writelines(f'f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n' for a, b, c in faces)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'build')
    os.makedirs(out, exist_ok=True)
    xyz, uv, faces, weights, local, palette, names = build()
    data = rbm_write.build(TEMPLATE, ['alligator_tset0_dif.dds', 'alligator_nrm.dds', 'alligator_mpm.dds'],
                           xyz, uv, faces, weights, local, palette)
    open(os.path.join(out, 'alligator.rbm'), 'wb').write(data)
    write_obj(os.path.join(out, 'alligator.obj'), xyz, uv, faces)
    print(f'{len(xyz)} vertices, {len(faces)} triangles, {len(palette)} palette bones, {len(data)} bytes -> {out}')
