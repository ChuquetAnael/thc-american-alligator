"""Alligator animation skeleton (Havok XML .skeleton), derived from the wolverine's.

Keeps the wolverine's 93 bones (same names, order, parents and REST ORIENTATIONS: the game hardcodes some bone names and
the wolverine's clips stay playable on it) and moves them to an alligator's proportions: long flat skull with the jaw
hinge behind the eyes, raised eyes and nostrils, a long low trunk, legs sprawled sideways (upper arm/thigh horizontal,
forearm/shin vertical), and a tail of 15 bones (Tail..Tail06 + appended Tail07..Tail14) making half of the length.
Only translations change; the new local translation of a bone = its parent's world rotation^-1 x (new world position
- parent's new world position).

Frame (the wolverine's): metres, y up, head toward -z, the animal's LEFT is -x. The model is scaled in game by the
animal size like any species.

usage: python build_skeleton.py <wolverine_reference.skeleton (XML)> <out.skeleton> [--json out.json]
python API: TARGET (bone name -> world position), EXTRA_TAIL (appended bone names), build(src_xml) -> (xml, names,
parents, world positions)
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import skeleton_world as SW

TAIL_BONES = ['Tail', 'Tail01', 'Tail02', 'Tail03', 'Tail04', 'Tail05', 'Tail06']
EXTRA_TAIL = [f'Tail{i:02d}' for i in range(7, 15)]


def _sym(name, x, y, z):
    """'Left*' bones at -x, 'Right*' at +x."""
    return {'Left' + name: (-x, y, z), 'Right' + name: (x, y, z)}


# v3 (2026-11-25, the owner's side-view photos): the trunk is ~0.20 deep (belly 0.07, back 0.27), so the spine sits
# high in it (y ~0.20); the head is deep at the back (mouth line 0.145, skull top 0.21); shoulder/hip joints at 0.155
TARGET = {'Hips': (0.0, 0.200, 0.150)}
TARGET.update(_sym('Pelvis', 0.050, 0.185, 0.160))
TARGET.update(_sym('UpLeg', 0.090, 0.155, 0.160))          # hip joint
TARGET.update(_sym('Leg', 0.165, 0.120, 0.125))            # knee, out to the side and forward
TARGET.update(_sym('Foot', 0.185, 0.030, 0.200))           # ankle, behind the knee
TARGET.update(_sym('ToeBase', 0.200, 0.012, 0.170))
TARGET.update(_sym('FootIndex1', 0.170, 0.008, 0.120))
TARGET.update(_sym('FootMiddle1', 0.200, 0.008, 0.112))
TARGET.update(_sym('FootRing1', 0.225, 0.008, 0.118))
TARGET.update(_sym('FootPinky1', 0.245, 0.008, 0.130))
TARGET.update({'Spine': (0.0, 0.205, 0.070), 'Spine1': (0.0, 0.208, -0.010), 'LowerStomach': (0.0, 0.120, 0.000),
               'Spine2': (0.0, 0.207, -0.090), 'Spine3': (0.0, 0.200, -0.170)})
TARGET.update(_sym('Breathe', 0.090, 0.170, -0.090))
TARGET.update(_sym('Clavicle', 0.045, 0.180, -0.210))
TARGET.update(_sym('Shoulder', 0.075, 0.170, -0.235))
TARGET.update(_sym('Arm', 0.090, 0.155, -0.240))           # shoulder joint
TARGET.update(_sym('ForeArm', 0.155, 0.118, -0.195))       # elbow, out to the side and back
TARGET.update(_sym('Hand', 0.172, 0.026, -0.245))          # wrist, in front of the elbow
TARGET.update(_sym('HandIndex1', 0.175, 0.010, -0.272))
TARGET.update(_sym('HandIndex2', 0.158, 0.008, -0.300))
TARGET.update(_sym('HandMiddle1', 0.180, 0.008, -0.302))
TARGET.update(_sym('HandRing1', 0.200, 0.008, -0.296))
TARGET.update(_sym('HandPinky1', 0.215, 0.008, -0.282))
TARGET.update({'Neck': (0.0, 0.198, -0.250), 'Neck01': (0.0, 0.197, -0.280), 'Neck02': (0.0, 0.196, -0.310),
               'Neck03': (0.0, 0.194, -0.340), 'Head': (0.0, 0.190, -0.370),
               'Jaw': (0.0, 0.158, -0.375),                       # hinge at the back of the skull
               'Tongue01': (0.0, 0.148, -0.420), 'Tongue02': (0.0, 0.149, -0.455),
               'Tongue03': (0.0, 0.149, -0.490), 'Tongue04': (0.0, 0.149, -0.520),
               'UpperLip': (0.0, 0.162, -0.560)})
TARGET.update(_sym('Eye', 0.038, 0.228, -0.415))
TARGET.update(_sym('UpperEyeLid', 0.038, 0.236, -0.415))
TARGET.update(_sym('BottomEyeLid', 0.038, 0.220, -0.415))
TARGET.update(_sym('Eyebrow1', 0.030, 0.238, -0.425))
TARGET.update(_sym('Eyebrow2', 0.038, 0.240, -0.415))
TARGET.update(_sym('Eyebrow3', 0.046, 0.238, -0.405))
TARGET.update(_sym('Ear', 0.046, 0.218, -0.388))           # ear slits behind the eyes
TARGET.update(_sym('Ear2', 0.048, 0.218, -0.376))
TARGET.update(_sym('Cheek', 0.064, 0.178, -0.425))
TARGET.update(_sym('MouthCorner', 0.068, 0.158, -0.395))
TARGET.update(_sym('Nose', 0.013, 0.186, -0.570))         # nostrils on top of the snout tip
# tail: 15 bones from the hips to 0.95 m, sinking toward the ground
for i, nm in enumerate(TAIL_BONES + EXTRA_TAIL):
    u = i / 14
    TARGET[nm] = (0.0, 0.195 - 0.125 * u ** 1.3, 0.250 + 0.700 * u)


def build(src, target=None):
    """target: bone name -> world position (default TARGET)."""
    T = TARGET if target is None else target
    txt = open(src, encoding='latin-1').read()
    names, parents, pose = SW.parse(src)
    _, _, wpos, wrot = SW.world(src)
    n0 = len(names)
    names = list(names) + EXTRA_TAIL
    parents = list(parents) + [names.index('Tail06')] + [n0 + i for i in range(len(EXTRA_TAIL) - 1)]
    n = len(names)
    rot = np.zeros((n, 4))
    rot[:n0] = wrot
    pos = np.zeros((n, 3))
    local_q = [pose[i, 3:7] for i in range(n0)] + [np.array([0.0, 0.0, 0.0, 1.0])] * len(EXTRA_TAIL)
    for i in range(n0, n):
        rot[i] = rot[parents[i]]                                    # identity local rotation
    missing = [nm for nm in names[1:] if nm not in T and 'IKTarget' not in nm and 'TargetRef' not in nm]
    assert not missing, missing
    local_t = []
    for i, nm in enumerate(names):
        if parents[i] < 0 or nm not in T:                      # root and IK helpers: unchanged
            t = pose[i, :3] if i < n0 else np.zeros(3)
            pos[i] = t if parents[i] < 0 else pos[parents[i]] + SW.qrot(rot[parents[i]], t)
        else:
            pos[i] = T[nm]
            p = parents[i]
            q = rot[p]
            t = SW.qrot(np.array([-q[0], -q[1], -q[2], q[3]]), pos[i] - pos[p])
        local_t.append(np.asarray(t, float))

    pose_txt = '\n'.join(f'\t\t\t\t({t[0]:.6f} {t[1]:.6f} {t[2]:.6f})({q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f})'
                         f'(1.000000 1.000000 1.000000)' for t, q in zip(local_t, local_q))
    par_txt = '\n'.join('\t\t\t\t' + ' '.join(str(x) for x in parents[k:k + 16]) for k in range(0, n, 16))
    ids = re.findall(r'#\d+', re.search(r'<hkparam name="bones" numelements="\d+">(.*?)</hkparam>', txt, re.S).group(1))
    top = max(int(x[1:]) for x in re.findall(r'name="(#\d+)"', txt))
    new_ids = [f'#{top + 1 + i:04d}' for i in range(len(EXTRA_TAIL))]
    all_ids = ids + new_ids
    bones_txt = '\n'.join('\t\t\t\t' + ' '.join(all_ids[k:k + 16]) for k in range(0, n, 16))
    txt = re.sub(r'<hkparam name="parentIndices" numelements="\d+">[^<]*</hkparam>',
                 f'<hkparam name="parentIndices" numelements="{n}">\n{par_txt}\n\t\t\t</hkparam>', txt)
    txt = re.sub(r'<hkparam name="bones" numelements="\d+">.*?</hkparam>',
                 f'<hkparam name="bones" numelements="{n}">\n{bones_txt}\n\t\t\t</hkparam>', txt, flags=re.S)
    txt = re.sub(r'<hkparam name="referencePose" numelements="\d+">[^<]*</hkparam>',
                 f'<hkparam name="referencePose" numelements="{n}">\n{pose_txt}\n\t\t\t</hkparam>', txt)
    extra = ''.join(f'\t\t<hkobject name="{i}" class="hkaBone" signature="0xa74011f0">\n'
                    f'\t\t\t<hkparam name="name">{nm}</hkparam>\n'
                    f'\t\t\t<hkparam name="lockTranslation">false</hkparam>\n\t\t</hkobject>\n\n'
                    for i, nm in zip(new_ids, EXTRA_TAIL))
    k = txt.rindex('\t</hksection>')
    txt = txt[:k] + extra + txt[k:]
    return txt, names, parents, pos


if __name__ == '__main__':
    xml, names, parents, pos = build(sys.argv[1])
    open(sys.argv[2], 'w', encoding='latin-1', newline='\n').write(xml)
    n2, p2, w2, r2 = SW.world(sys.argv[2])                          # re-read: every placed bone where it was meant
    err = max(float(np.abs(w2[i] - np.array(TARGET[nm])).max()) for i, nm in enumerate(n2) if nm in TARGET)
    print(f'{len(n2)} bones, worst placement error {err * 1000:.3f} mm -> {sys.argv[2]}')
    if '--json' in sys.argv:
        json.dump({'names': n2, 'parents': p2, 'pos': w2.tolist(), 'rot': r2.tolist()},
                  open(sys.argv[sys.argv.index('--json') + 1], 'w'))
