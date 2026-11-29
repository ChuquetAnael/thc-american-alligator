"""The alligator's internal-organ ragdoll: the wolverine's (Wolverine_intorg_100.hkx, Havok 5.5 XML) warped onto the
alligator's skeleton.

The organ ragdoll tells the game which organ a bullet crosses: its bodies carry convex shapes whose userData is the
organ (heart, lungs, liver, stomach, intestines, spine and neck vertebrae, skull, brain...). The wolverine's are placed
for a 0.20 m high, 0.16 m wide trunk whose back line runs at 0.29 m; the alligator's trunk is 0.23 m high and 0.22 m
wide with its back line at ~0.23 m, its neck and head further forward.

Warp of a wolverine point (x, y, z) (rest pose, size 100):
- along the body: piecewise linear between the two skeletons' spine landmarks (Hips, Spine..Spine3, Neck..Neck03,
  Head), past the head unscaled (the skull and the brain keep their size, behind the eyes);
- height: one linear map that puts the wolverine's organ envelope (y 0.166-0.353 m: vertebrae to the bottom of the
  lungs) inside the alligator's trunk (0.065-0.275 m, 1 cm inside the belly and the back); it also lands the neck
  vertebrae, the skull and the brain inside the alligator's neck and head. (Two first tries: the distance to the spine
  bones put the vertebrae 2 cm above the back; a belly-to-back fraction of the trunk boxes put the lungs below the
  belly, the wolverine's organs reaching lower than its boxes.)
- width: x' = x x SX (trunk), x HEAD_SX past the neck.
Every body keeps its rotation, its origin is warped too; shape vertices are rewritten in the new body
frames, plane equations recomputed from the warped hulls (scipy ConvexHull), AABBs refreshed; joints keep their
frames' rotations with the pivots warped; the animation skeleton is the alligator's and every mapper transform is
recomputed from the two reference poses (the mapped bone indices are the same: the alligator skeleton keeps the
wolverine's 93 bones in their order).

usage: python build_intorg.py <Wolverine_intorg_100.hkx (XML)> <alligator .skeleton> <out.hkx>
python API: build(template_text, skeleton_path) -> XML text (size 100; tools/ragdoll_scale.py makes the others)
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_ragdoll as BR

SX, HEAD_SX = 1.35, 1.3
Y_MAP = ((0.166, 0.065), (0.353, 0.275))      # wolverine y -> alligator y (organ envelope -> trunk interior)
Y_B = (Y_MAP[1][1] - Y_MAP[0][1]) / (Y_MAP[1][0] - Y_MAP[0][0])
Y_A = Y_MAP[0][1] - Y_MAP[0][0] * Y_B
# The skull zone (organ 29) is the whole head, snout and jaws included (owner's request 2026-11-27); not the wolverine's
# shape warped, but the head's own outline, measured on the model in the rest pose (just inside the skin, and inside the
# head body of the body ragdoll, which reaches z -0.737): z, underside, top, half width. The brain stays inside it.
SKULL_ORGAN = 29
HEAD_PROFILE = ((-0.465, 0.080, 0.258, 0.074), (-0.52, 0.098, 0.258, 0.071), (-0.56, 0.122, 0.248, 0.067),
                (-0.60, 0.136, 0.237, 0.058), (-0.66, 0.149, 0.231, 0.047), (-0.72, 0.170, 0.234, 0.033),
                (-0.736, 0.202, 0.224, 0.013))


def head_points():
    """An octagon per slice of the head."""
    out = []
    for z, low, high, half in HEAD_PROFILE:
        mid, h = (low + high) / 2, (high - low) / 2
        out += [(sx * x, mid + sy * y, z) for x, y in ((half, h / 2), (half / 2, h)) for sx in (-1, 1) for sy in (-1, 1)]
    return np.array(out)


# The chest sits at the front legs (owner's request 2026-11-27: the warped wolverine organs lay 9 cm behind the
# alligator's shoulders, z -0.35, in the middle of the trunk). organ: (move along z, new height range or None, width
# factor); the heights keep the organs above the chest's underside (y 0.07 - 0.11 there). Liver and spleen follow, and
# the intestines are stretched forward to meet them, so no gap is left in the belly.
CHEST = {1: (-0.09, (0.092, 0.178), 1.0),                       # heart: between the front legs
         2: (-0.10, (0.092, 0.245), 0.85), 3: (-0.10, (0.092, 0.245), 0.85),           # lungs
         24: (-0.06, (0.090, 0.236), 0.9),                      # shoulder blades
         4: (-0.09, None, 1.0), 7: (-0.09, None, 1.0)}          # spleen, liver
INTESTINES, INTESTINES_FORWARD = 6, 0.09


def place(organ, points):
    """Warped points of an organ -> its place in the alligator."""
    out = points.copy()
    if organ in CHEST:
        dz, heights, sx = CHEST[organ]
        out[:, 2] += dz
        out[:, 0] *= sx
        if heights:
            low, high = out[:, 1].min(), out[:, 1].max()
            out[:, 1] = heights[0] + (out[:, 1] - low) * (heights[1] - heights[0]) / (high - low)
    elif organ == INTESTINES:
        front, back = out[:, 2].min(), out[:, 2].max()
        out[:, 2] = back - (back - out[:, 2]) * (back - front + INTESTINES_FORWARD) / (back - front)
    return out


LANDMARKS = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'Neck01', 'Neck02', 'Neck03', 'Head']


def _floats(s):
    return np.array([float(v) for v in s.split()])


def _skel_from_file(text, sk_obj):
    bones = {m.group(1): m.group(0) for m in re.finditer(r'<hkobject name="(#\d+)" class="hkaBone".*?\n\t\t</hkobject>', text, re.S)}
    ids = re.findall(r'#\d+', re.search(r'<hkparam name="bones"[^>]*>([^<]*)<', sk_obj).group(1))
    names = [re.search(r'<hkparam name="name">([^<]*)<', bones[i]).group(1) for i in ids]
    parents = [int(x) for x in re.search(r'<hkparam name="parentIndices"[^>]*>([^<]*)<', sk_obj).group(1).split()]
    pose = re.findall(r'\(([^)]*)\)\(([^)]*)\)\(([^)]*)\)',
                      re.search(r'<hkparam name="referencePose"[^>]*>(.*?)</hkparam>', sk_obj, re.S).group(1))
    local = [(_floats(a), _floats(b)) for a, b, c in pose]
    return dict(names=names, parents=parents, local=local, bone_ids=ids)


class Warp:
    def __init__(self, wolf, ours):
        """wolf/ours: name -> world position of the landmarks."""
        self.zw = np.array([wolf[n][2] for n in LANDMARKS])
        self.zo = np.array([ours[n][2] for n in LANDMARKS])

    def __call__(self, p):
        x, y, z = p
        zw, zo = self.zw, self.zo                         # both decrease from the hips to the head
        if z >= zw[0]:                                    # behind the hips: first segment's ratio
            k = (zo[1] - zo[0]) / (zw[1] - zw[0])
            z2, sx = zo[0] + (z - zw[0]) * k, SX
        elif z <= zw[-1]:                                 # past the head: unscaled
            z2, sx = zo[-1] + (z - zw[-1]), HEAD_SX
        else:
            i = next(j for j in range(len(zw) - 1) if zw[j] >= z >= zw[j + 1])
            u = (z - zw[i]) / (zw[i + 1] - zw[i])
            z2 = zo[i] + u * (zo[i + 1] - zo[i])
            sx = SX if i < 5 else SX + (HEAD_SX - SX) * (i - 4) / 4
        return np.array([x * sx, Y_A + Y_B * y, z2])


def build(tpl, skeleton_path):
    from scipy.spatial import ConvexHull
    O = BR.objects(tpl)
    out = tpl

    def replace_obj(old, new):
        nonlocal out
        assert out.count(old) == 1
        out = out.replace(old, new)

    # ---- skeletons
    sk_objs = [(k, o) for k, (c, o) in O.items() if c == 'hkaSkeleton']
    rag_k, rag_obj = next((k, o) for k, o in sk_objs if 'ragdoll_' in re.search(r'name="name">([^<]*)<', o).group(1))
    anim_k, anim_obj = next((k, o) for k, o in sk_objs if k != rag_k)
    wolf = _skel_from_file(tpl, anim_obj)
    Ww = BR.world_of(wolf, 1.0)
    ours = BR.read_skeleton(skeleton_path)
    Wo = BR.world_of(ours, 1.0)
    assert ours['names'][:len(wolf['names'])] == wolf['names'], 'the alligator skeleton must start with the wolverine bones'
    warp = Warp({n: Ww[wolf['names'].index(n)][1] for n in LANDMARKS}, {n: Wo[ours['names'].index(n)][1] for n in LANDMARKS})

    # ---- bodies: new origin = warped old origin; rotation kept
    bodies = {}
    for k, (c, o) in O.items():
        if c == 'hkpRigidBody' and 'pPlane1' not in o:
            tr = [_floats(x) for x in re.findall(r'\(([^)]*)\)', re.search(r'name="transform">([^<]*)<', o).group(1))]
            R, p = np.column_stack(tr[:3]), tr[3]
            bodies[k] = dict(R=R, p=p, p2=warp(p), obj=o)

    # ---- shapes (convex leaves of each body's shape tree)
    def leaves(sid):
        c, o = O[sid]
        if c == 'hkpListShape':
            return [x for s in re.findall(r'name="shape">(#\d+)<', o) for x in leaves(s)]
        return [sid]
    new_shapes, lists = {}, {}
    for k, b in bodies.items():
        root = re.search(r'name="shape">(#\d+)<', b['obj']).group(1)
        for sid in leaves(root):
            c, sh = O[sid]
            assert c == 'hkpConvexVerticesShape', c
            n = int(re.search(r'numVertices">(\d+)', sh).group(1))
            V = np.array([[x, y, z] for g in re.finditer(r'name="x">\(([^)]*)\)</hkparam>\s*<hkparam name="y">\(([^)]*)\)</hkparam>\s*<hkparam name="z">\(([^)]*)\)', sh)
                          for x, y, z in zip(_floats(g.group(1)), _floats(g.group(2)), _floats(g.group(3)))])[:n]
            Wv = V @ b['R'].T + b['p']
            organ = int(re.search(r'userData">(\d+)', sh).group(1))
            W2 = head_points() if organ == SKULL_ORGAN else place(organ, np.array([warp(v) for v in Wv]))
            V2 = (W2 - b['p2']) @ b['R']
            hull = ConvexHull(V2)
            V2 = V2[hull.vertices]
            eqs = []
            for e in hull.equations:
                if not any(np.allclose(e, f, atol=1e-5) for f in eqs):
                    eqs.append(e)
            lo, hi = V2.min(0), V2.max(0)
            groups = [V2[i:i + 4] for i in range(0, len(V2), 4)]
            if len(groups[-1]) < 4:
                groups[-1] = np.vstack([groups[-1]] + [groups[-1][-1:]] * (4 - len(groups[-1])))
            rv = ''.join(f'\n\t\t\t\t<hkobject>\n\t\t\t\t\t<hkparam name="x">{BR.vec(g[:, 0])}</hkparam>\n'
                         f'\t\t\t\t\t<hkparam name="y">{BR.vec(g[:, 1])}</hkparam>\n\t\t\t\t\t<hkparam name="z">{BR.vec(g[:, 2])}</hkparam>\n'
                         f'\t\t\t\t</hkobject>' for g in groups)
            s2 = re.sub(r'<hkparam name="rotatedVertices" numelements="\d+">.*?\n\t\t\t</hkparam>',
                        lambda m: f'<hkparam name="rotatedVertices" numelements="{len(groups)}">{rv}\n\t\t\t</hkparam>', sh, count=1, flags=re.S)
            s2 = re.sub(r'(numVertices">)\d+', lambda m: m.group(1) + str(len(V2)), s2, count=1)
            pe = ''.join(f'\n\t\t\t\t{BR.vec(e)}' for e in eqs)
            s2 = re.sub(r'<hkparam name="planeEquations" numelements="\d+">.*?</hkparam>',
                        lambda m: f'<hkparam name="planeEquations" numelements="{len(eqs)}">{pe}\n\t\t\t</hkparam>', s2, count=1, flags=re.S)
            r_old = re.search(r'aabbHalfExtents">\(([^)]*)\)', sh).group(1).split()[3]
            s2 = re.sub(r'(aabbHalfExtents">)\([^)]*\)', lambda m: m.group(1) + BR.vec([*((hi - lo) / 2), float(r_old)]), s2, count=1)
            c_old = re.search(r'aabbCenter">\(([^)]*)\)', sh).group(1).split()[3]
            s2 = re.sub(r'(aabbCenter">)\([^)]*\)', lambda m: m.group(1) + BR.vec([*((hi + lo) / 2), float(c_old)]), s2, count=1)
            s2 = re.sub(r'<hkparam name="connectivity">[^<]*</hkparam>', '<hkparam name="connectivity">null</hkparam>', s2)
            new_shapes[sid] = (sh, s2, lo, hi)
        if O[root][0] == 'hkpListShape':
            lists[root] = leaves(root)
    for sid, (old, new, lo, hi) in new_shapes.items():
        replace_obj(old, new)
    for lid, kids in lists.items():
        old = O[lid][1]
        lo = np.min([new_shapes[k][2] for k in kids], axis=0)
        hi = np.max([new_shapes[k][3] for k in kids], axis=0)
        new = re.sub(r'(aabbHalfExtents">)\(([^)]*)\)', lambda m: m.group(1) + BR.vec([*((hi - lo) / 2), float(m.group(2).split()[3])]), old, count=1)
        new = re.sub(r'(aabbCenter">)\(([^)]*)\)', lambda m: m.group(1) + BR.vec([*((hi + lo) / 2), float(m.group(2).split()[3])]), new, count=1)
        replace_obj(old, new)

    # ---- rigid bodies
    for k, b in bodies.items():
        o = b['obj']
        R, p2 = b['R'], b['p2']
        com_l = _floats(re.search(r'centerOfMassLocal">\(([^)]*)\)', o).group(1))[:3]
        root = re.search(r'name="shape">(#\d+)<', o).group(1)
        kids = lists.get(root, [root])
        lo = np.min([new_shapes[s][2] for s in kids], axis=0)
        hi = np.max([new_shapes[s][3] for s in kids], axis=0)
        com_l = (lo + hi) / 2
        com_w = p2 + R @ com_l
        n = o
        n = re.sub(r'(name="transform">)[^<]*', lambda m: m.group(1) + BR.hk_transform(R, p2), n, count=1)
        for prm in ('centerOfMass0', 'centerOfMass1'):
            n = re.sub(rf'({prm}">)[^<]*', lambda m: m.group(1) + BR.vec([*com_w, 0.0]), n, count=1)
        n = re.sub(r'(centerOfMassLocal">)[^<]*', lambda m: m.group(1) + BR.vec([*com_l, 0.0]), n, count=1)
        n = re.sub(r'(objectRadius">)[^<]*', lambda m: m.group(1) + BR.f6(float(np.linalg.norm(hi - lo) / 2 + np.linalg.norm(com_l))), n, count=1)
        replace_obj(o, n)

    # ---- joints: rotations kept, pivots warped
    for k, (c, o) in O.items():
        if c != 'hkpConstraintInstance':
            continue
        a, bb = re.search(r'entities">([^<]*)<', o).group(1).split()
        did = re.search(r'name="data">(#\d+)<', o).group(1)
        d = O[did][1]
        if a not in bodies or bb not in bodies:
            continue
        ta = [_floats(x) for x in re.findall(r'\(([^)]*)\)', re.search(r'transformA">([^<]*)<', d).group(1))]
        tb = [_floats(x) for x in re.findall(r'\(([^)]*)\)', re.search(r'transformB">([^<]*)<', d).group(1))]
        A, B = bodies[a], bodies[bb]
        pivot_w = A['R'] @ ta[3] + A['p']
        pivot2 = warp(pivot_w)
        nta = A['R'].T @ (pivot2 - A['p2'])
        ntb = B['R'].T @ (pivot2 - B['p2'])
        d2 = re.sub(r'(transformA">)[^<]*', lambda m: m.group(1) + BR.hk_transform(np.column_stack(ta[:3]), nta), d, count=1)
        d2 = re.sub(r'(transformB">)[^<]*', lambda m: m.group(1) + BR.hk_transform(np.column_stack(tb[:3]), ntb), d2, count=1)
        if d2 != d and out.count(d) == 1:
            replace_obj(d, d2)
            O[did] = ('hkpRagdollConstraintData', d2)

    # ---- ragdoll skeleton: local = parent body^-1 x body (bodies in ragdoll-bone order from the ragdoll instance)
    inst = next(o for c, o in O.values() if c == 'hkaRagdollInstance')
    order = re.findall(r'#\d+', re.search(r'name="rigidBodies"[^>]*>([^<]*)<', inst).group(1))
    rparents = [int(x) for x in re.search(r'parentIndices"[^>]*>([^<]*)<', rag_obj).group(1).split()]
    b2r = [int(x) for x in re.search(r'boneToRigidBodyMap"[^>]*>([^<]*)<', inst).group(1).split()]
    frames = [(bodies[order[b2r[i]]]['R'], bodies[order[b2r[i]]]['p2']) for i in range(len(b2r))]
    rows = []
    for i, (R, p) in enumerate(frames):
        if rparents[i] < 0:
            rows.append(BR.qs_transform(p, BR.matq(R)))
        else:
            PR, Pp = frames[rparents[i]]
            rows.append(BR.qs_transform(PR.T @ (p - Pp), BR.matq(PR.T @ R)))
    new_rag = BR._list(rag_obj, 'referencePose', rows, per_line=1)
    replace_obj(rag_obj, new_rag)

    # ---- animation skeleton: the alligator's (same ids for the first bones, new ones for the extra tail bones)
    next_id = max(int(x[1:]) for x in O) + 1
    ids = list(wolf['bone_ids'])
    extra = []
    for j in range(len(wolf['names']), len(ours['names'])):
        nid = f'#{next_id:04d}'; next_id += 1
        ids.append(nid)
        bone = re.sub(r'<hkobject name="#\d+"', f'<hkobject name="{nid}"', ours['bones'][ours['bone_ids'][j]], count=1)
        extra.append(bone)
    a2 = BR._list(anim_obj, 'parentIndices', [str(p) for p in ours['parents']])
    a2 = BR._list(a2, 'bones', ids)
    a2 = BR._list(a2, 'referencePose', [BR.qs_transform(t, q) for t, q in ours['local']], per_line=1)
    replace_obj(anim_obj, a2)
    end = out.rindex('\n\t</hksection>')
    out = out[:end] + ''.join('\n\n\t\t' + e.strip() for e in extra) + out[end:]

    # ---- mappers: recompute every transform from the two reference poses
    def T_of(skel, i):
        R, p = (frames[i] if skel == 'rag' else Wo[i])
        return R, p

    def rel(a, b):                                        # a^-1 * b as (t, q)
        (Ra, pa), (Rb, pb) = a, b
        return BR.qs_transform(Ra.T @ (pb - pa), BR.matq(Ra.T @ Rb))
    for k, (c, o) in list(O.items()):
        if c != 'hkaSkeletonMapper':
            continue
        sa = re.search(r'skeletonA">(#\d+)<', o).group(1)
        A_is_rag = sa == rag_k

        def side(is_a):
            return 'rag' if (is_a == A_is_rag) else 'anim'
        n = o
        n = re.sub(r'(<hkparam name="boneA">(\d+)</hkparam>\s*<hkparam name="boneB">(\d+)</hkparam>\s*<hkparam name="aFromBTransform">)[^<]*',
                   lambda m: m.group(1) + rel(T_of(side(True), int(m.group(2))), T_of(side(False), int(m.group(3)))), n)
        n = re.sub(r'(<hkparam name="startBoneA">(\d+)</hkparam>\s*<hkparam name="endBoneA">(\d+)</hkparam>\s*'
                   r'<hkparam name="startBoneB">(\d+)</hkparam>\s*<hkparam name="endBoneB">(\d+)</hkparam>\s*'
                   r'<hkparam name="startAFromBTransform">)[^<]*(</hkparam>\s*<hkparam name="endAFromBTransform">)[^<]*',
                   lambda m: m.group(1) + rel(T_of(side(True), int(m.group(2))), T_of(side(False), int(m.group(4)))) +
                   m.group(6) + rel(T_of(side(True), int(m.group(3))), T_of(side(False), int(m.group(5)))), n)
        if A_is_rag:          # ragdoll -> animation: the alligator's extra tail bones are unmapped too (keep their local)
            um = re.search(r'<hkparam name="unmappedBones" numelements="\d+">([^<]*)</hkparam>', n)
            have = [int(v) for v in um.group(1).split()]
            allb = sorted(set(have) | set(range(len(wolf['names']), len(ours['names']))))
            rows = ' '.join(map(str, allb))
            n = n[:um.start()] + f'<hkparam name="unmappedBones" numelements="{len(allb)}">\n\t\t\t\t\t\t{rows}\n\t\t\t\t\t</hkparam>' + n[um.end():]
        replace_obj(o, n)
    return out


if __name__ == '__main__':
    tpl_path, skel, out_path = sys.argv[1:4]
    xml = build(open(tpl_path, encoding='latin-1').read(), skel)
    open(out_path, 'w', encoding='latin-1', newline='').write(xml)
    print(f'-> {out_path} ({len(xml):,} bytes)')
