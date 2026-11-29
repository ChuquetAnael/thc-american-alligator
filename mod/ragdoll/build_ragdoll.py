"""The alligator's body ragdoll (Havok 5.5 XML): Avalanche's wolverine ragdoll moved onto the alligator.

History (owner's tests, 2026-11-25 to 11-27): the plain wolverine file (wrong proportions, extra tail unmapped) only
made the tail wild; every ragdoll built from scratch here (24 or 43 bodies of our own, our own joint limits and masses)
crumpled, went limp, or folded into a ball at death. The files checked out (pivots, rest angles, references), so the
layout itself was dropped. Now only what must change does:
- kept from the wolverine file: its 32 bodies and their order, orientations, joints (friction, constraint frames in
  the child; the angle limits are widened, see LIMITS), body settings, and both skeleton mappers' layout (which bones are simple, chain or unmapped);
- moved: every body to the matching bone of the alligator (the alligator skeleton has the wolverine's 93 bones, same
  names and order, plus Tail07..Tail14), the joint offsets with them, the animation skeleton (the alligator's) and the
  mappers' transforms;
- the tail's 5 bodies are spread along the alligator's long tail (Tail01, 03, 06, 09, 12) with 4 more chains;
- the legs' bent rest angles of the wolverine are not kept (every joint rests on the alligator's own rest pose);
- shapes: a box fitted to the mesh around each body; mass: the boxes' total volume x DENSITY shared equally (like
  Avalanche's one mass per body), so it grows with the animal's size: every size is built here, not scaled.

usage: python build_ragdoll.py <template ragdoll .hkx (XML)> <game .skeleton (XML)> <scene.gltf> <size %> <out.hkx>
python API: build(template_text, skeleton_path, gltf_path, size, mesh=None) -> XML text
"""
import math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, os.path.join(HERE, '..', 'skeleton'))

# the wolverine ragdoll's bodies, in its order: (body name, alligator animation bone, parent body index)
_LAYOUT = (
    ('Hips', 'Hips', None), ('LeftPelvis', 'LeftPelvis', 'Hips'), ('RightPelvis', 'RightPelvis', 'Hips'),
    ('Spine', 'Spine', 'Hips'), ('Tail01', 'Tail01', 'Hips'), ('LeftUpLeg', 'LeftUpLeg', 'LeftPelvis'),
    ('Spine1', 'Spine1', 'Spine'), ('RightUpLeg', 'RightUpLeg', 'RightPelvis'), ('Tail02', 'Tail03', 'Tail01'),
    ('Spine2', 'Spine2', 'Spine1'), ('LeftLeg', 'LeftLeg', 'LeftUpLeg'), ('RightLeg', 'RightLeg', 'RightUpLeg'),
    ('Tail03', 'Tail06', 'Tail02'), ('RightFoot', 'RightFoot', 'RightLeg'), ('LeftFoot', 'LeftFoot', 'LeftLeg'),
    ('Spine3', 'Spine3', 'Spine2'), ('Tail04', 'Tail09', 'Tail03'), ('Neck', 'Neck', 'Spine3'),
    ('RightShoulder01', 'RightClavicle', 'Spine3'), ('LeftShoulder01', 'LeftClavicle', 'Spine3'),
    ('Tail05', 'Tail12', 'Tail04'), ('RightShoulder02', 'RightShoulder', 'RightShoulder01'),
    ('Neck01', 'Neck01', 'Neck'), ('LeftShoulder02', 'LeftShoulder', 'LeftShoulder01'),
    ('RightArm', 'RightArm', 'RightShoulder02'), ('LeftArm', 'LeftArm', 'LeftShoulder02'),
    ('Neck03', 'Neck03', 'Neck01'), ('RightForeArm', 'RightForeArm', 'RightArm'), ('Head', 'Head', 'Neck03'),
    ('LeftForeArm', 'LeftForeArm', 'LeftArm'), ('RightHand', 'RightHand', 'RightForeArm'),
    ('LeftHand', 'LeftHand', 'LeftForeArm'),
)
_NAMES = [n for n, _, _ in _LAYOUT]
BODIES = [(f'ragdoll_{n}', bone, -1 if parent is None else _NAMES.index(parent)) for n, bone, parent in _LAYOUT]
# the wolverine's tail bones -> where its tail bodies sit on the alligator's tail
TAIL_AT = {'Tail01': 'Tail01', 'Tail02': 'Tail03', 'Tail03': 'Tail06', 'Tail04': 'Tail09', 'Tail05': 'Tail12'}
TAIL_CHAINS = [('Tail01', 'Tail02'), ('Tail02', 'Tail03'), ('Tail03', 'Tail04'), ('Tail04', 'Tail05')]  # body names
BEYOND_TAIL = ('Tail13', 'Tail14')          # past the last tail body: keep their pose
ROOT_NAME = ('Wolverine_Reference', 'Alligator_Reference')     # the game's copy of the skeleton is renamed (trophy.py)
DENSITY = 900.0      # kg/m3: floats with the back and the eyes out, like a live alligator
# joint ranges in degrees (twist and plane: +/-, cone: max) by body name without side and number. The wolverine's own are
# tiny (spine 3, legs 5, tail 10 / 20): "very stiff" on the alligator (owner 2026-11-28). Widened in moderation: wide
# joints are how a ragdoll folds into a ball. The girdles (pelvis, first shoulder body) keep the wolverine's.
LIMITS = {'Spine': (5, 8, 7), 'Neck': (10, 16, 14), 'Head': (8, 14, 12), 'Tail': (10, 32, 24),
          'UpLeg': (12, 35, 28), 'Leg': (8, 32, 28), 'Foot': (8, 22, 18), 'Shoulder02': (12, 35, 28),
          'Arm': (12, 35, 28), 'ForeArm': (8, 32, 28), 'Hand': (8, 22, 18)}

# ------------------------------------------------------------------------------------------------ math
def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matq(m):
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[3] >= 0 else -1)


def f6(v):
    return f'{0.0 if abs(v) < 5e-7 else v:.6f}'


def vec(v):
    return '(' + ' '.join(f6(x) for x in v) + ')'


def hk_transform(R, t):
    """hkTransform as Havok's XML writes it: the three rotation COLUMNS then the translation."""
    return ''.join(vec(R[:, i]) for i in range(3)) + vec(t)


def qs_transform(t, q):
    return f'{vec(t)}{vec(q)}(1.000000 1.000000 1.000000)'


# ------------------------------------------------------------------------------------------------ skeleton
def read_skeleton(path):
    txt = open(path, encoding='latin-1', newline='').read().replace('\r\n', '\n')
    sk_obj = re.search(r'<hkobject name="(#\d+)" class="hkaSkeleton".*?\n\t\t</hkobject>', txt, re.S)
    bones = {m.group(1): m.group(0) for m in re.finditer(r'<hkobject name="(#\d+)" class="hkaBone".*?\n\t\t</hkobject>', txt, re.S)}
    obj = sk_obj.group(0)
    ids = re.findall(r'#\d+', re.search(r'<hkparam name="bones"[^>]*>([^<]*)<', obj).group(1))
    names = [re.search(r'<hkparam name="name">([^<]*)<', bones[i]).group(1) for i in ids]
    parents = [int(x) for x in re.search(r'<hkparam name="parentIndices"[^>]*>([^<]*)<', obj).group(1).split()]
    pose = re.findall(r'\(([^)]*)\)\(([^)]*)\)\(([^)]*)\)',
                      re.search(r'<hkparam name="referencePose"[^>]*>(.*?)</hkparam>', obj, re.S).group(1))
    local = [(np.array([float(v) for v in a.split()]), np.array([float(v) for v in b.split()])) for a, b, c in pose]
    return dict(obj=obj, id=sk_obj.group(1), bone_ids=ids, bones=bones, names=names, parents=parents, local=local)


def world_of(sk, scale):
    W = []
    for i, (t, q) in enumerate(sk['local']):
        R, tt = qmat(q), t * scale
        if sk['parents'][i] < 0:
            W.append((R, tt))
        else:
            PR, Pt = W[sk['parents'][i]]
            W.append((PR @ R, Pt + PR @ tt))
    return W


# ------------------------------------------------------------------------------------------------ mesh
def mesh_points(gltf, skel_names):
    """Rest vertices of the WildMesh model (game frame) and the index of each vertex's main bone."""
    import from_wildmesh as F, gltf_read
    model = gltf_read.load(gltf)
    T = F.fit(model)
    pts, main = [], []
    for prim in model['prims'][:1]:                       # the body (the eyes are inside the head)
        Wt, B = F.skin(model, prim, skel_names, T)
        pts.append(F.conv(prim['pos']))
        main.append(np.asarray(B)[np.arange(len(B)), np.argmax(np.asarray(Wt), axis=1)])
    return np.concatenate(pts), np.concatenate(main)


# ------------------------------------------------------------------------------------------------ the build
def objects(text):
    return {m.group(1): (m.group(2), m.group(0)) for m in re.finditer(
        r'<hkobject name="(#\d+)" class="(\w+)"[^>]*>.*?\n\t\t</hkobject>', text, re.S)}


def _param(obj, name):
    m = re.search(rf'<hkparam name="{name}"[^>]*>(.*?)</hkparam>', obj, re.S)
    assert m, name
    return m.group(1).strip()


def _sub(obj, name, value):
    new, n = re.subn(rf'(<hkparam name="{name}"[^>]*>)[^<]*(<)', lambda m: m.group(1) + value + m.group(2), obj, count=1)
    assert n == 1, name
    return new


def _numbers(text):
    return np.array([float(v) for v in re.findall(r'-?\d+\.\d+(?:e[-+]?\d+)?', text)])


def _transform(text):
    """(rotation, translation) of an hkTransform as the XML writes it (columns, then translation)."""
    v = _numbers(text).reshape(4, -1)[:, :3]
    return np.column_stack(v[:3]), v[3]


def limit_group(body):
    """'ragdoll_LeftUpLeg' -> 'UpLeg', 'ragdoll_Spine2' -> 'Spine', 'ragdoll_RightShoulder02' -> 'Shoulder02'."""
    name = re.sub(r'^ragdoll_(Left|Right)?', '', body)
    return name if name.startswith('Shoulder') else name.rstrip('0123456789')


def _limits(data, twist, cone, plane):
    """The joint's angle ranges (the cone's minimum, -100, stays)."""
    for atom, lo, hi in (('twistLimit', -twist, twist), ('coneLimit', None, cone), ('planesLimit', -plane, plane)):
        start = data.index(f'<hkparam name="{atom}">')
        end = data.index('</hkobject>', start)
        part = data[start:end]
        if lo is not None:
            part = _sub(part, 'minAngle', f6(math.radians(lo)))
        part = _sub(part, 'maxAngle', f6(math.radians(hi)))
        data = data[:start] + part + data[end:]
    return data


def _box_shape(shape, corners, axes, lo_hi, centre):
    """A convex vertices shape for an oriented box: corners and face axes in the body frame."""
    ext = np.abs(corners - corners.mean(0)).max(0)
    shape = _sub(shape, 'aabbHalfExtents', vec([*ext, 0.0]))
    shape = _sub(shape, 'aabbCenter', vec([*corners.mean(0), 0.0]))
    rv = ''.join(f'\n\t\t\t\t<hkobject>\n\t\t\t\t\t<hkparam name="x">{vec(g[:, 0])}</hkparam>\n'
                 f'\t\t\t\t\t<hkparam name="y">{vec(g[:, 1])}</hkparam>\n\t\t\t\t\t<hkparam name="z">{vec(g[:, 2])}</hkparam>\n'
                 f'\t\t\t\t</hkobject>' for g in (corners[:4], corners[4:]))
    shape, n = re.subn(r'<hkparam name="rotatedVertices" numelements="\d+">.*?\n\t\t\t</hkparam>',
                       f'<hkparam name="rotatedVertices" numelements="2">{rv}\n\t\t\t</hkparam>', shape, count=1, flags=re.S)
    assert n == 1
    shape = _sub(shape, 'numVertices', '8')
    lo, hi = lo_hi
    planes = []
    for k in range(3):
        a = axes[:, k]
        d = float(a @ centre)                         # centre = the box frame's origin in the body frame
        planes += [(*(-a), lo[k] + d), (*a, -(hi[k] + d))]
    pe = ''.join(f'\n\t\t\t\t{vec(pl)}' for pl in planes)
    shape, n = re.subn(r'<hkparam name="planeEquations" numelements="\d+">.*?</hkparam>',
                       f'<hkparam name="planeEquations" numelements="6">{pe}\n\t\t\t</hkparam>', shape, count=1, flags=re.S)
    assert n == 1
    return shape


def build(tpl, skeleton_path, gltf, size, mesh=None):
    s = size / 100.0
    sk = read_skeleton(skeleton_path)
    names, parents = sk['names'], sk['parents']
    idx = {n: i for i, n in enumerate(names)}
    W = world_of(sk, s)
    T = objects(tpl)
    of_class = lambda c: [(k, o) for k, (cc, o) in T.items() if cc == c]

    # ---- the template: bodies, its animation skeleton (the wolverine's rest pose, at size 100)
    ragdoll_instance = of_class('hkaRagdollInstance')[0][1]
    body_ids = re.findall(r'#\d+', _param(ragdoll_instance, 'rigidBodies'))
    assert [_param(T[b][1], 'name') for b in body_ids] == [n for n, _, _ in BODIES], 'unexpected wolverine ragdoll'
    skeletons = of_class('hkaSkeleton')
    anim_k, anim_obj = next((k, o) for k, o in skeletons if 'ragdoll_' not in _param(o, 'name'))
    rag_k, rag_obj = next((k, o) for k, o in skeletons if 'ragdoll_' in _param(o, 'name'))
    old_bone_ids = re.findall(r'#\d+', _param(anim_obj, 'bones'))
    wolf_names = [_param(T[b][1], 'name') for b in old_bone_ids]
    wolf_parents = [int(x) for x in _param(anim_obj, 'parentIndices').split()]
    triples = re.findall(r'\(([^)]*)\)\(([^)]*)\)\(([^)]*)\)',
                         re.search(r'<hkparam name="referencePose"[^>]*>(.*?)</hkparam>', anim_obj, re.S).group(1))
    wolf = world_of({'local': [(np.array([float(v) for v in a.split()]), np.array([float(v) for v in b.split()]))
                               for a, b, _ in triples], 'parents': wolf_parents}, 1.0)
    assert wolf_names[1:] == names[1:len(wolf_names)], 'the alligator skeleton must start with the wolverine bones'
    widx = {n: i for i, n in enumerate(wolf_names)}
    wolf_bone = lambda an: next((w for w, a in TAIL_AT.items() if a == an), an)       # alligator bone -> wolverine's

    # ---- body frames: the wolverine body's orientation relative to its bone, at the alligator's bone
    old_frames = [_transform(_param(T[b][1], 'transform')) for b in body_ids]
    frames = []
    for (bn, an, p), (R, t) in zip(BODIES, old_frames):
        WR, Wt = wolf[widx[wolf_bone(an)]]
        AR, At = W[idx[an]]
        turn = AR @ WR.T
        U, _, Vt = np.linalg.svd(turn @ R)
        frames.append((U @ Vt, At + turn @ (t - Wt) * s))

    # ---- shapes: an oriented box (x toward the next body) fitted to the mesh around the body
    mapped = {idx[an]: i for i, (_, an, _) in enumerate(BODIES)}
    owner = []
    for j in range(len(names)):
        k = j
        while k >= 0 and k not in mapped:
            k = parents[k]
        owner.append(mapped.get(k, 0))
    pts, main = mesh if mesh is not None else mesh_points(gltf, names)
    pts = pts * s
    owner_of_point = np.array([owner[b] for b in main])
    boxes = []
    for i, (bn, an, p) in enumerate(BODIES):
        o = W[idx[an]][1]
        side = bn.startswith(('ragdoll_Left', 'ragdoll_Right'))
        kids = [c for c, (cn, _, cp) in enumerate(BODIES)
                if cp == i and (side or not cn.startswith(('ragdoll_Left', 'ragdoll_Right')))]
        if bn == 'ragdoll_Hips':
            target = W[idx['Spine']][1]
        elif kids:
            target = W[idx[BODIES[kids[0]][1]]][1]
        else:
            desc = [j for j in range(len(names)) if _is_desc(parents, j, idx[an])]
            target = max((W[j][1] for j in desc), key=lambda v: np.linalg.norm(v - o)) if desc else o + W[idx[an]][0][:, 0] * 0.03 * s
        x = target - o
        reach = float(np.linalg.norm(x))
        x = x / reach
        up = np.array([0.0, 1.0, 0.0]) if abs(x[1]) < 0.8 else np.array([0.0, 0.0, -1.0])
        z = np.cross(x, up); z /= np.linalg.norm(z)
        F = np.column_stack([x, np.cross(z, x), z])
        loc = (pts[owner_of_point == i] - o) @ F
        if len(loc) >= 12:
            lo, hi = np.percentile(loc, 2, axis=0), np.percentile(loc, 98, axis=0)
        else:                                             # a girdle bone with (almost) no vertex of its own
            lo, hi = np.array([0.0, -0.015, -0.015]) * s, np.array([0.03, 0.015, 0.015]) * s
        if kids:                                          # up to the next body of the chain, not over it
            hi[0] = reach
            if bn != 'ragdoll_Hips':                      # (the hips also cover the root of the tail)
                lo[0] = max(lo[0], -0.01 * s)
        elif bn != 'ragdoll_Hips':
            lo[0] = max(lo[0], -0.01 * s)
        lo, hi = np.minimum(lo, hi - 0.01 * s), hi
        boxes.append((F, o, lo, hi))
    mass = sum(float(np.prod(hi - lo)) for _, _, lo, hi in boxes) * DENSITY / len(BODIES)

    out = tpl

    def replace(k, new):
        nonlocal out
        assert out.count(T[k][1]) == 1, k
        out = out.replace(T[k][1], new)

    # ---- bodies and shapes
    shape_tpl = next(o for k, o in of_class('hkpConvexVerticesShape'))
    for i, b in enumerate(body_ids):
        R, t = frames[i]
        F, o, lo, hi = boxes[i]
        axes = R.T @ F                                    # box axes and origin in the body frame
        origin = R.T @ (o - t)
        corners = np.array([origin + axes @ np.array([x, y, z])
                            for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        body = T[b][1]
        sid = _param(body, 'shape')
        shape = re.sub(r'<hkobject name="#\d+"', f'<hkobject name="{sid}"', shape_tpl, count=1)
        replace(sid, _box_shape(shape, corners, axes, (lo, hi), origin))
        centre = corners.mean(0)
        dims = np.abs((corners - centre) @ np.eye(3)).max(0) * 2          # the box's size along the body axes
        inertia = [max(mass / 12 * (dims[j] ** 2 + dims[k] ** 2), mass * 0.0009 * s * s)
                   for j, k in ((1, 2), (0, 2), (0, 1))]
        com = t + R @ centre
        q = matq(R)
        body = _sub(body, 'transform', hk_transform(R, t))
        body = _sub(body, 'centerOfMass0', vec([*com, 0.0]))
        body = _sub(body, 'centerOfMass1', vec([*com, 0.0]))
        body = _sub(body, 'rotation0', vec(q))
        body = _sub(body, 'rotation1', vec(q))
        body = _sub(body, 'centerOfMassLocal', vec([*centre, 0.0]))
        body = _sub(body, 'objectRadius', f6(float(max(np.linalg.norm(c - centre) for c in corners))))
        depth = float(_param(body, 'allowedPenetrationDepth'))
        if depth < 1e30:
            body = _sub(body, 'allowedPenetrationDepth', f6(depth * s))
        body = _sub(body, 'inertiaAndMassInv', vec([1 / v for v in inertia] + [1 / mass]))
        replace(b, body)

    # ---- joints: the wolverine's, their frame in the parent moved so each rests on the alligator's rest pose
    number = {b: i for i, b in enumerate(body_ids)}
    done = {}
    for k, con in of_class('hkpConstraintInstance'):
        a, b = re.findall(r'#\d+', _param(con, 'entities'))
        child, parent = number[a], number[b]
        assert BODIES[child][2] == parent
        did = _param(con, 'data')
        data = T[did][1]
        QA, pA = _transform(_param(data, 'transformA'))
        (RC, tC), (RP, tP) = frames[child], frames[parent]
        RB, pB = RP.T @ RC @ QA, RP.T @ (RC @ pA + tC - tP)
        data = _sub(data, 'transformB', hk_transform(RB, pB))
        data = _sub(data, 'targetFrameAinB', ''.join(vec(RB[:, j]) for j in range(3)))
        if limit_group(BODIES[child][0]) in LIMITS:
            data = _limits(data, *LIMITS[limit_group(BODIES[child][0])])
        done[did] = data
    assert len(done) == 2 * (len(BODIES) - 1), len(done)
    for did, data in done.items():
        replace(did, data)

    # ---- ragdoll skeleton (local poses = parent body^-1 x body)
    local = []
    for i, (bn, an, p) in enumerate(BODIES):
        R, t = frames[i]
        if p < 0:
            local.append((t, matq(R)))
        else:
            RP, tP = frames[p]
            local.append((RP.T @ (t - tP), matq(RP.T @ R)))
    replace(rag_k, _list(rag_obj, 'referencePose', [qs_transform(t, q) for t, q in local], per_line=1))

    # ---- animation skeleton: the alligator's, at this size, under the template skeleton's id
    nid = [max(int(k[1:]) for k in T)]
    renum = {sk['id']: anim_k}
    for b in sk['bone_ids']:
        nid[0] += 1
        renum[b] = f'#{nid[0]:04d}'
    swap = lambda text: re.sub(r'#\d+', lambda m: renum.get(m.group(0), m.group(0)), text)
    anim = swap(sk['obj'])

    def scale_pose(m):
        return f'({" ".join(f6(float(v) * s) for v in m.group(1).split())})({m.group(2)})({m.group(3)})'
    pm = re.search(r'(<hkparam name="referencePose"[^>]*>)(.*?)(</hkparam>)', anim, re.S)
    anim = anim[:pm.start(2)] + re.sub(r'\(([^)]*)\)\(([^)]*)\)\(([^)]*)\)', scale_pose, pm.group(2)) + anim[pm.end(2):]
    bones = [swap(sk['bones'][b]) for b in sk['bone_ids']]
    for b in old_bone_ids:
        out = out.replace(T[b][1], '')
    replace(anim_k, '\n\n\t\t'.join(x.strip() for x in [anim] + bones))
    out = out.replace(ROOT_NAME[0] + '<', ROOT_NAME[1] + '<')

    # ---- mappers: the wolverine's layout (names), with the alligator's transforms and tail
    def inv(a):
        return a[0].T, -a[0].T @ a[1]

    def mul(a, b):
        return a[0] @ b[0], a[0] @ b[1] + a[1]

    def qs(a, b):
        """The transform that takes bone frame a to bone frame b, as the XML's (translation, quaternion)."""
        R, t = mul(inv(a), b)
        return t, matq(R)

    rag_names = [n for n, _, _ in BODIES]
    anim_frame = lambda i: W[i]
    mappers = of_class('hkaSkeletonMapper')
    assert len(mappers) == 2
    for direction, (mk, mapper) in enumerate(mappers):          # 0: animation -> ragdoll, 1: ragdoll -> animation
        src_names, dst_names = (wolf_names, rag_names) if direction == 0 else (rag_names, wolf_names)
        simple = re.findall(r'name="boneA">(\d+)<.*?name="boneB">(\d+)<', mapper, re.S)
        chains = re.findall(r'name="startBoneA">(\d+)<.*?name="endBoneA">(\d+)<.*?name="startBoneB">(\d+)<'
                            r'.*?name="endBoneB">(\d+)<', mapper, re.S)
        # every link as (animation bone of the alligator, body index)
        anim_at = lambda wolf_index: idx[TAIL_AT.get(wolf_names[wolf_index], wolf_names[wolf_index])]
        link = lambda a, b: (anim_at(int(a)), int(b)) if direction == 0 else (anim_at(int(b)), int(a))
        links = [link(a, b) for a, b in simple]            # (alligator bone, body)
        rows = []
        for ab, body in links:
            if direction == 0:
                rows.append((ab, body, *qs(anim_frame(ab), frames[body])))
            else:
                rows.append((body, ab, *qs(frames[body], anim_frame(ab))))
        chain_list = []
        for sa, ea, sb, eb in chains:
            if direction == 0:
                chain_list.append((anim_at(int(sa)), anim_at(int(ea)), int(sb), int(eb)))
            else:
                chain_list.append((anim_at(int(sb)), anim_at(int(eb)), int(sa), int(ea)))
        for first, last in TAIL_CHAINS:
            b0, b1 = rag_names.index('ragdoll_' + first), rag_names.index('ragdoll_' + last)
            chain_list.append((idx[TAIL_AT[first]], idx[TAIL_AT[last]], b0, b1))
        out_chains = []
        for a0, a1, b0, b1 in chain_list:                  # (anim start, anim end, body start, body end)
            if direction == 0:
                out_chains.append((a0, a1, b0, b1, qs(anim_frame(a0), frames[b0]), qs(anim_frame(a1), frames[b1])))
            else:
                out_chains.append((b0, b1, a0, a1, qs(frames[b0], anim_frame(a0)), qs(frames[b1], anim_frame(a1))))
        unmapped = []
        if direction == 1:
            used = {ab for ab, _ in links}
            for a0, a1, _, _ in chain_list:
                k = parents[a1]
                while k != a0:
                    assert k >= 0, 'a chain whose start is not above its end'
                    used.add(k)
                    k = parents[k]
            unmapped = [j for j in range(len(names)) if j not in used]
            assert all(idx[n] in unmapped for n in BEYOND_TAIL)
        skeleton_a, skeleton_b = (anim_k, rag_k) if direction == 0 else (rag_k, anim_k)
        body_xml = _mapping_xml(skeleton_a, skeleton_b, rows, unmapped, out_chains)
        mm = re.search(r'(<hkparam name="mapping">\s*<hkobject>\n)(.*?)(\n\t\t\t\t</hkobject>\s*</hkparam>)', mapper, re.S)
        replace(mk, mapper[:mm.start(2)] + body_xml + mapper[mm.end(2):])
    return re.sub(r'\n(\s*\n){2,}', '\n\n', out)


def _is_desc(parents, j, a):
    p = parents[j]
    while p >= 0:
        if p == a:
            return True
        p = parents[p]
    return False


def _ancestors(parents, b):
    out, p = [], parents[b]
    while p >= 0:
        out.append(p)
        p = parents[p]
    return out


def _list(obj, param, items, per_line=16):
    rows = [' '.join(items[k:k + per_line]) for k in range(0, len(items), per_line)]
    body = ''.join(f'\n\t\t\t\t{r}' for r in rows) + '\n\t\t\t'
    new, n = re.subn(rf'<hkparam name="{param}" numelements="\d+">.*?</hkparam>',
                     lambda m: f'<hkparam name="{param}" numelements="{len(items)}">{body}</hkparam>', obj, count=1, flags=re.S)
    assert n == 1, param
    return new


def _mapping_xml(a_id, b_id, rows, unmapped_bones, chains=(), indent='\t\t\t\t\t'):
    lines = [f'{indent}<hkparam name="skeletonA">{a_id}</hkparam>', f'{indent}<hkparam name="skeletonB">{b_id}</hkparam>',
             f'{indent}<hkparam name="simpleMappings" numelements="{len(rows)}">']
    for ba, bb, t, q in rows:
        lines += [f'{indent}\t<hkobject>', f'{indent}\t\t<hkparam name="boneA">{ba}</hkparam>',
                  f'{indent}\t\t<hkparam name="boneB">{bb}</hkparam>',
                  f'{indent}\t\t<hkparam name="aFromBTransform">{qs_transform(t, q)}</hkparam>', f'{indent}\t</hkobject>']
    lines += [f'{indent}</hkparam>']
    if chains:
        lines += [f'{indent}<hkparam name="chainMappings" numelements="{len(chains)}">']
        for sa, ea, sb, eb, (ts, qs), (te, qe) in chains:
            lines += [f'{indent}\t<hkobject>', f'{indent}\t\t<hkparam name="startBoneA">{sa}</hkparam>',
                      f'{indent}\t\t<hkparam name="endBoneA">{ea}</hkparam>', f'{indent}\t\t<hkparam name="startBoneB">{sb}</hkparam>',
                      f'{indent}\t\t<hkparam name="endBoneB">{eb}</hkparam>',
                      f'{indent}\t\t<hkparam name="startAFromBTransform">{qs_transform(ts, qs)}</hkparam>',
                      f'{indent}\t\t<hkparam name="endAFromBTransform">{qs_transform(te, qe)}</hkparam>', f'{indent}\t</hkobject>']
        lines += [f'{indent}</hkparam>']
    else:
        lines += [f'{indent}<hkparam name="chainMappings" numelements="0"></hkparam>']
    if unmapped_bones:
        r16 = [' '.join(map(str, unmapped_bones[k:k + 16])) for k in range(0, len(unmapped_bones), 16)]
        lines += [f'{indent}<hkparam name="unmappedBones" numelements="{len(unmapped_bones)}">'] + \
                 [f'{indent}\t{r}' for r in r16] + [f'{indent}</hkparam>']
    else:
        lines += [f'{indent}<hkparam name="unmappedBones" numelements="0"></hkparam>']
    lines += [f'{indent}<hkparam name="keepUnmappedLocal">true</hkparam>']
    return '\n'.join(lines)


if __name__ == '__main__':
    tpl_path, skel, gltf, size, out = sys.argv[1:6]
    xml = build(open(tpl_path, encoding='latin-1').read(), skel, gltf, int(size))
    open(out, 'w', encoding='latin-1', newline='').write(xml)
    print(f'{len(BODIES)} bodies, size {size} -> {out} ({len(xml):,} bytes)')
