"""The WildMesh 3D alligator (Sketchfab, CC BY-NC 4.0, see ../MODEL_PLAN.md) converted to the game: our alligator skeleton
is fitted to its joints and its skinning is transferred to our bones.

Credit (must ship with the mod): This work is based on "ALLIGATOR - Realistic 3D Model (DEMO FREE)"
(https://sketchfab.com/3d-models/alligator-realistic-3d-model-demo-free-80af5463728149baba78b12f70f6ff5c) by WildMesh 3D
(https://sketchfab.com/WildMesh_3D) licensed under CC-BY-NC-4.0 (http://creativecommons.org/licenses/by-nc/4.0/).
Modified: converted to theHunter Classic, scaled, re-rigged on our skeleton.

Their frame: metres, y up, head toward +z, the animal's left at +x, 3.9 m long. Ours (the wolverine's): y up, head toward
-z, left at -x; the model is scaled by SCALE (the game scales it again by the animal size).
Their joints sit one step "lower" than the wolverine names: their Shoulder02 is the shoulder joint (our Arm), their Arm the
elbow (our ForeArm), their Pelvis the hip joint (our UpLeg), their UpLeg the knee (our Leg), their Leg the ankle (our Foot).
Our skeleton keeps the wolverine's bone names/order/rest orientations (the game and the clips need them): only the bone
positions come from their joints (POS), and every vertex weight on one of their joints goes to the bone at the same place
(WEIGHT). Their 8 tail joints are re-weighted along our 15 tail bones by the vertex position along the tail (smoother
bending). Bones they have no joint for (face details, Pelvis, Shoulder, breathing) are placed from nearby joints.

usage: python -I from_wildmesh.py <scene.gltf> <wolverine_reference.skeleton> <out dir>
       writes alligator_reference.skeleton, alligator_wm.rbm (game texture names) and alligator_wm_preview.rbm
       (block textures = the source PNG names, for tools/render_rbm.py --block-textures)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..', 'skeleton'))
import gltf_read, rbm_write, skeleton_world
import build_skeleton

SCALE = 0.40
TEMPLATE = os.path.join(HERE, '..', '..', 'mandarin_model', 'mandarin_duck_female_lod1-a.rbm')
TEX_BODY = ['wolverine_tset0_dif.dds', 'wolverine_nrm.dds', 'wolverine_mpm.dds']
TEX_EYE = ['wolverine_fur_tset0_dif.dds', 'wolverine_fur_nrm.dds', 'wolverine_fur_mpm.dds']   # the container's spare
# fur slots: the cdoll swaps fur_tsetN per coat like the body's, so each coat gets its own eye colour

# our bone <- the position of their joint
POS = {'Hips': 'Hips', 'Spine': 'Spine', 'Spine1': 'Spine1', 'Spine2': 'Spine2', 'Spine3': 'Spine3', 'Neck': 'Spine4',
       'Neck01': 'Neck01', 'Neck02': 'Neck02', 'Neck03': 'Neck03', 'Head': 'Head', 'Jaw': 'fJaw'}
for S in ('Left', 'Right'):
    POS.update({S + 'Eye': f'f{S}Eye', S + 'UpperEyeLid': f'f{S}UpperEyeLid', S + 'BottomEyeLid': f'f{S}BottomEyeLid',
                S + 'MouthCorner': f'f{S}CornerLip', S + 'Clavicle': S + 'Shoulder01', S + 'Arm': S + 'Shoulder02',
                S + 'ForeArm': S + 'Arm', S + 'Hand': S + 'Hand', S + 'HandIndex1': S + 'HandIndex1',
                S + 'HandIndex2': S + 'HandIndex2', S + 'HandMiddle1': S + 'HandMiddle1', S + 'HandRing1': S + 'HandRing1',
                S + 'HandPinky1': S + 'HandPinky1', S + 'UpLeg': S + 'Pelvis', S + 'Leg': S + 'UpLeg', S + 'Foot': S + 'Leg',
                S + 'ToeBase': S + 'ToeBase', S + 'FootIndex1': S + 'FootIndex1', S + 'FootMiddle1': S + 'FootMiddle1',
                S + 'FootRing1': S + 'FootRing1', S + 'FootPinky1': S + 'FootPinky1'})
# their joint -> our bone, for the weights (the joints of POS, plus the ones folded into a neighbour)
WEIGHT = {v: k for k, v in POS.items()}
for S in ('Left', 'Right'):
    WEIGHT.update({f'f{S}Eye_membrane': S + 'Eye', S + 'ForeArm': S + 'ForeArm', S + 'HandThumb1': S + 'HandIndex1',
                   S + 'HandThumb2': S + 'HandIndex1', S + 'HandIndex3': S + 'HandIndex2',
                   S + 'HandMiddle2': S + 'HandMiddle1', S + 'HandRing2': S + 'HandRing1', S + 'HandPinky2': S + 'HandPinky1',
                   S + 'Foot': S + 'Foot', S + 'FootIndex2': S + 'FootIndex1', S + 'FootMiddle2': S + 'FootMiddle1',
                   S + 'FootRing2': S + 'FootRing1', S + 'FootPinky2': S + 'FootPinky1'})
for k in ('_rootJoint', 'Reference', 'TargetRef1', 'TargetRef2'):
    WEIGHT[k] = 'Hips'
THEIR_TAIL = [f'Tail{i:02d}' for i in range(1, 9)]
OUR_TAIL = build_skeleton.TAIL_BONES + build_skeleton.EXTRA_TAIL


def base_name(n):
    head, _, tail = n.rpartition('_')
    return head if tail.isdigit() and head else n


def conv(p):
    p = np.asarray(p, float)
    return np.stack([-p[..., 0], p[..., 1], -p[..., 2]], axis=-1) * SCALE


def polyline_at(pts, s):
    """Point at arc length fraction s (0..1) of a polyline."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    d = s * cum[-1]
    i = min(int(np.searchsorted(cum, d, side='right') - 1), len(seg) - 1)
    t = (d - cum[i]) / seg[i]
    return pts[i] + (pts[i + 1] - pts[i]) * t


def fit(model):
    """Our skeleton's target positions (bone name -> xyz) from their bind pose."""
    J = {base_name(n): conv(model['bind'][i][:3, 3]) for i, n in enumerate(model['joints'])}
    T = {ours: tuple(J[theirs]) for ours, theirs in POS.items()}
    allp = conv(np.concatenate([p['pos'] for p in model['prims']]))
    snout = allp[np.argmin(allp[:, 2])]
    for S, sx in (('Left', -1.0), ('Right', 1.0)):
        hip, up = J['Hips'], np.array(T[S + 'UpLeg'])
        T[S + 'Pelvis'] = tuple(hip + (up - hip) * 0.5)
        cl, arm = np.array(T[S + 'Clavicle']), np.array(T[S + 'Arm'])
        T[S + 'Shoulder'] = tuple(cl + (arm - cl) * 0.5)
        sp2 = np.array(T['Spine2'])
        T[S + 'Breathe'] = tuple(sp2 + np.array([sx * 0.06, -0.03, 0.0]))
        eye = np.array(T[S + 'Eye'])
        for k, dz in ((1, -0.010), (2, 0.0), (3, 0.010)):
            T[f'{S}Eyebrow{k}'] = tuple(eye + np.array([0.0, 0.010, dz]))
        T[S + 'Ear'] = tuple(eye + np.array([sx * 0.008, -0.006, 0.025]))
        T[S + 'Ear2'] = tuple(eye + np.array([sx * 0.009, -0.006, 0.036]))
        mc = np.array(T[S + 'MouthCorner'])
        T[S + 'Cheek'] = tuple(mc + np.array([0.0, 0.012, -0.030]))
        T[S + 'Nose'] = tuple(snout + np.array([sx * 0.012, 0.012, 0.016]))
    T['LowerStomach'] = tuple(np.array(T['Spine1']) * np.array([1, 0.5, 1]))
    jaw = np.array(T['Jaw'])
    for k in range(4):
        T[f'Tongue0{k + 1}'] = tuple(jaw + (snout - jaw) * (0.2 + 0.18 * k) + np.array([0, -0.01, 0]))
    T['UpperLip'] = tuple(snout + np.array([0.0, 0.006, 0.010]))
    tail_pts = np.array([J['Hips']] + [J[t] for t in THEIR_TAIL])[1:]
    for i, nm in enumerate(OUR_TAIL):
        T[nm] = tuple(polyline_at(tail_pts, 0.93 * i / (len(OUR_TAIL) - 1)))
    return T


def skin(model, prim, names, T):
    """Per-vertex (weights, bone ids) on our skeleton, at most 4 influences."""
    bone = {n: i for i, n in enumerate(names)}
    jnames = [base_name(n) for n in model['joints']]
    parents = model['parents']

    def ours(j):
        while j >= 0:
            b = jnames[j]
            if b in WEIGHT or b in THEIR_TAIL:
                return b
            j = parents[j]
        return 'Hips'
    jmap = [ours(j) for j in range(len(jnames))]
    tail = np.array([T[n] for n in OUR_TAIL])
    seg = tail[1:] - tail[:-1]
    pos = conv(prim['pos'])
    W, B = np.zeros((len(pos), 4)), np.zeros((len(pos), 4), int)
    for v in range(len(pos)):
        acc, tail_w = {}, 0.0
        for k in range(4):
            w = prim['weights'][v, k]
            if w <= 0:
                continue
            t = jmap[prim['joints'][v, k]]
            if t in THEIR_TAIL:
                tail_w += w
            else:
                acc[WEIGHT[t]] = acc.get(WEIGHT[t], 0.0) + w
        if tail_w > 0:                                   # tent weights along our tail chain
            p = pos[v]
            best = None
            for i in range(len(seg)):
                t = float(np.clip(np.dot(p - tail[i], seg[i]) / np.dot(seg[i], seg[i]), 0, 1))
                d = np.linalg.norm(tail[i] + seg[i] * t - p)
                if best is None or d < best[0]:
                    best = (d, i, t)
            _, i, t = best
            for nm, w in ((OUR_TAIL[i], 1 - t), (OUR_TAIL[i + 1], t)):
                acc[nm] = acc.get(nm, 0.0) + tail_w * w
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top) or 1.0
        for k, (nm, w) in enumerate(top):
            W[v, k], B[v, k] = w / tot, bone[nm]
    return W, B


def _rot(m):
    """Rotation part of a 4x4 (columns normalised: removes the scale)."""
    r = m[:3, :3]
    return r / np.linalg.norm(r, axis=0, keepdims=True)


def _mat_quat(r):
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[i] = 0.25 * s
        q[j] = (r[j, i] + r[i, j]) / s
        q[k] = (r[k, i] + r[i, k]) / s
        q[3] = (r[k, j] - r[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _slerp(a, b, t):
    return gltf_read._qslerp(np.asarray(a, float), np.asarray(b, float), t)


C180 = np.diag([-1.0, 1.0, -1.0])          # their frame -> ours (rotation of 180 degrees about y)


def anim_poses(model, anim, sk, T, frames, jaw_closing=0.0, in_place=True, window=None, raw=False):
    """Their animation `anim` retargeted to our skeleton (make_clips.Skel): per our bone, the WORLD rotation change of the
    joint it was fitted on (their bind -> animated), turned into our frame and applied as model-space deltas (parent
    first); our 15 tail bones interpolate their 8 tail joints; the hips translation follows theirs (scaled), with the
    forward drift removed when in_place (the game moves the animal by the clip's root motion). The source's bind pose has
    the mouth open (jaw_closing radians, see close_jaw): the jaw's change is taken relative to the closed mouth.
    The whole animation is resampled to `frames` frames (first and last = its start and end), or only the time window
    (start, span) in seconds, wrapping around the end (the source clips loop)."""
    names = [base_name(n) for n in model['joints']]
    jn = model['joint_nodes']
    rest = gltf_read.world_at(model, None, 0.0)
    Ginv = np.eye(4)            # glTF: a skinned mesh node's own transform is ignored: skin space = the world frame
    src = {ours: names.index(theirs) for ours, theirs in POS.items()}
    tail_j = [names.index(t) for t in THEIR_TAIL]
    tail_pts = np.array([T[n] for n in OUR_TAIL])
    jt = np.array([conv(model['bind'][j][:3, 3]) for j in tail_j])
    seg = np.linalg.norm(np.diff(jt, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    tail_param = []
    for p in tail_pts:                                            # position of each of our tail bones on their chain
        d = [np.linalg.norm(p - q) for q in jt]
        i = int(np.argmin(d))
        tail_param.append(min(cum[i] / cum[-1] + 1e-6, 1.0))
    hips_j = names.index('Hips')
    hips_rest = conv(model['bind'][hips_j][:3, 3])
    out, hips_off = [], []
    dur = model['anims'][anim]['duration']
    for f in range(frames):
        if window:
            t = (window[0] + window[1] * f / (frames - 1)) % dur
        else:
            t = (f / (frames - 1)) * dur if frames > 1 else 0.0
        W = gltf_read.world_at(model, anim, t)
        A = {}
        for j in set(src.values()) | set(tail_j):
            ra = _rot(Ginv @ W[jn[j]])                                 # animated, skin space
            rb = _rot(model['bind'][j])                                # bind pose (the mesh's), skin space
            A[j] = C180 @ (ra @ rb.T) @ C180
        absq = {ours: _mat_quat(A[j]) for ours, j in src.items()}
        absq.pop('Jaw')                       # mouth kept closed: the source clips hold it open (bind) or gape
        for nm, u in zip(OUR_TAIL, tail_param):
            d = u * cum[-1]
            i = min(int(np.searchsorted(cum, d, side='right') - 1), len(seg) - 1)
            k = (d - cum[i]) / seg[i]
            absq[nm] = _slerp(_mat_quat(A[tail_j[i]]), _mat_quat(A[tail_j[i + 1]]), k)
        # model-space deltas relative to the nearest ancestor that has one
        D = {}
        for i, nm in enumerate(sk.names):
            if nm not in absq:
                continue
            p = sk.parents[i]
            while p >= 0 and sk.names[p] not in absq:
                p = sk.parents[p]
            if p < 0:
                D[nm] = absq[nm]
            else:
                pa = absq[sk.names[p]]
                D[nm] = _qmul(_qconj(pa), absq[nm])
        hp = conv((Ginv @ W[jn[hips_j]])[:3, 3])
        hips_off.append(hp - hips_rest)
        out.append(D)
    hips_off = np.array(hips_off)
    if in_place and len(hips_off) > 1:                             # remove the steady forward drift
        drift = np.linspace(0, 1, len(hips_off))[:, None] * (hips_off[-1] - hips_off[0])
        hips_off = hips_off - drift
        hips_off[:, 2] -= hips_off[:, 2].mean()
    if raw:                                                       # (deltas, hips offset) stream for anims/library.py
        return list(zip(out, hips_off))
    poses = []
    hi = sk.index['Hips']
    for D, off in zip(out, hips_off):
        poses.append(sk.pose(D, {'Hips': sk.rest_t[hi] + off}))
    return poses


def _qmul(a, b):
    return skeleton_world.qmul(a, b)


def _qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


CLIPS = {   # game clip <- (source animation, frames[, time window]): durations of the wolverine clips they replace
    # (root motion kept). The source idle lies belly down, raises its head 2-4 s in: the calm part loops as the main
    # idle, the whole 6 s is an idle variant.
    'a_wolverine_idle.ban': ('AmericanAlligator_Idle', 46, (4.6, 1.5)),
    'a_wolverine_idle_2.ban': ('AmericanAlligator_Idle', 181),
    'a_wolverine_trot.ban': ('AmericanAlligator_Trot_F', 25),
    'a_wolverine_runfwd.ban': ('AmericanAlligator_Trot_F', 13),
    'a_wolverine_sprintfwd.ban': ('AmericanAlligator_Trot_F', 13),
}


def replace_clips(gltf, skel_path, wolf_clip_dir, clip_dir, jaw_closing):
    """Overwrite some retargeted clips of clip_dir with the source's animations (CLIPS); root motion from the wolverine
    clip of the same name (the AI's speeds are tuned on them)."""
    import struct
    sys.path.insert(0, os.path.join(HERE, '..', 'anims'))
    import make_clips, ban_write
    model = gltf_read.load(gltf)
    T = fit(model)
    sk = make_clips.Skel(skel_path)
    anim_index = {n.split('|')[-1]: i for i, n in enumerate(model['animations'])}
    for clip, spec in CLIPS.items():
        anim, frames = spec[0], spec[1]
        window = spec[2] if len(spec) > 2 else None
        src = os.path.join(wolf_clip_dir, clip)
        secs, chunks, cnames = ban_write.parse(open(src, 'rb').read())
        ref = chunks[cnames.index('hkaDefaultAnimatedReferenceFrame')]
        cnt = struct.unpack_from('<i', ref.data, 56)[0]
        motion = [struct.unpack_from('<4f', ref.data, 64 + 16 * k) for k in range(cnt)]
        if len(motion) != frames:                                  # resample the root motion to our frame count
            motion = [motion[min(int(round(k * (cnt - 1) / (frames - 1))), cnt - 1)] for k in range(frames)]
        poses = anim_poses(model, anim_index[anim], sk, T, frames, jaw_closing, window=window)
        open(os.path.join(clip_dir, clip), 'wb').write(ban_write.write(src, sk.names, poses, motion))
        print(f'  {clip} <- {anim} ({frames} frames)')


def jaw_weight(W, B, jaw_i):
    return np.sum(W * (B == jaw_i), axis=1)


def jaw_closing_angle(xyz, W, B, jaw_i, head_i, hinge, gap_deg=1.5):
    """The source is modelled with the mouth open: angle (about the x axis through the jaw hinge) that brings the tip
    of the lower jaw up under the tip of the upper jaw."""
    wj = jaw_weight(W, B, jaw_i)
    wh = np.sum(W * (B == head_i), axis=1)
    lower = xyz[wj > 0.95]
    upper = xyz[wh > 0.95]
    tip_l = lower[np.argmin(lower[:, 2])]
    tip_u = upper[np.argmin(upper[:, 2])]
    # elevation of each tip seen from the hinge (forward = -z)
    a_l = np.arctan2(tip_l[1] - hinge[1], -(tip_l[2] - hinge[2]))
    under_u = upper[upper[:, 2] < tip_u[2] + 0.03]                   # underside of the snout tip
    a_u = np.arctan2(under_u[:, 1].min() - hinge[1], -(tip_u[2] - hinge[2]))
    return max(0.0, a_u - a_l - np.radians(gap_deg))


def close_jaw(xyz, W, B, jaw_i, hinge, angle):
    """Rotate every vertex by angle x its Jaw weight about the hinge's x axis (the tip goes up)."""
    wj = jaw_weight(W, B, jaw_i)
    out = xyz.copy()
    rel = xyz - hinge
    a = angle * wj
    c, s = np.cos(a), np.sin(a)
    # rotation about +x raising a point in front (z < 0): y' = y c - z s ... with forward = -z, up = +y
    out[:, 1] = hinge[1] + rel[:, 1] * c - rel[:, 2] * s
    out[:, 2] = hinge[2] + rel[:, 1] * s + rel[:, 2] * c
    return out


def convert(gltf, wolf_skeleton, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model = gltf_read.load(gltf)
    T = fit(model)
    xml, names, parents, _ = build_skeleton.build(wolf_skeleton, T)
    skel = os.path.join(out_dir, 'alligator_reference.skeleton')
    open(skel, 'w', encoding='latin-1', newline='\r\n').write(xml)
    blocks_game, blocks_prev = [], []
    jaw_i, head_i = names.index('Jaw'), names.index('Head')
    hinge = np.array(T['Jaw'])
    body_W, body_B = skin(model, model['prims'][0], names, T)
    closing = jaw_closing_angle(conv(model['prims'][0]['pos']), body_W, body_B, jaw_i, head_i, hinge)
    print(f'mouth closed by {np.degrees(closing):.1f} deg about the jaw hinge')
    for prim, tex, img in zip(model['prims'], (TEX_BODY, TEX_EYE), model['images']):
        W, B = skin(model, prim, names, T)
        xyz = close_jaw(conv(prim['pos']), W, B, jaw_i, hinge, closing)
        tri = prim["tri"]                                # counter-clockwise front, like the game's own models (checked 2026-11-25)
        for b in rbm_write.split(xyz, prim['uv'], tri, W, B):
            blocks_game.append(dict(b, textures=tex))
            blocks_prev.append(dict(b, textures=[os.path.basename(img)]))
    game = rbm_write.build_blocks(TEMPLATE, blocks_game)
    open(os.path.join(out_dir, 'alligator_wm.rbm'), 'wb').write(game)
    open(os.path.join(out_dir, 'alligator_wm_preview.rbm'), 'wb').write(rbm_write.build_blocks(TEMPLATE, blocks_prev))
    ntri = sum(len(b['faces']) for b in blocks_game)
    print(f'{len(names)} bones, {ntri} triangles, {len(blocks_game)} blocks '
          f'{[len(b["palette"]) for b in blocks_game]} bones each, {len(game):,} bytes -> {out_dir}')
    convert.jaw_closing = closing
    return skel


if __name__ == '__main__':
    convert(*sys.argv[1:4])
