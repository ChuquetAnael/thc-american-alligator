"""World-space rest positions of the bones of a Havok XML .skeleton (translation + rotation chain).
usage: python skeleton_world.py a.skeleton [--json out.json]
prints index, name, parent, world position; the JSON holds {names, parents, pos (n x 3), rot (n x 4 xyzw)}.
"""
import json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def parse(path):
    txt = open(path, encoding='latin-1').read()
    objs = {m.group(1): m.group(2) for m in re.finditer(r'<hkobject name="(#\d+)" class="hkaBone"[^>]*>(.*?)</hkobject>', txt, re.S)}
    m = re.search(r'<hkparam name="bones" numelements="\d+">(.*?)</hkparam>', txt, re.S)
    ids = re.findall(r'#\d+', m.group(1))
    names = [re.search(r'<hkparam name="name">([^<]*)<', objs[i]).group(1) for i in ids]
    par = re.search(r'<hkparam name="parentIndices" numelements="\d+">([^<]*)<', txt)
    parents = [int(x) for x in par.group(1).split()]
    pose = re.search(r'<hkparam name="referencePose" numelements="\d+">([^<]*)<', txt)
    # each transform: (tx ty tz) (qx qy qz qw) (sx sy sz)
    nums = [float(x) for x in re.findall(r'-?\d+\.?\d*(?:[eE][-+]?\d+)?', pose.group(1))]
    return names, parents, np.array(nums).reshape(-1, 10)


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def qrot(q, v):
    qv = np.array([*v, 0.0])
    inv = np.array([-q[0], -q[1], -q[2], q[3]])
    return qmul(qmul(q, qv), inv)[:3]


def world(path):
    names, parents, pose = parse(path)
    n = len(names)
    pos, rot = np.zeros((n, 3)), np.zeros((n, 4))
    for i in range(n):
        t, q = pose[i, :3], pose[i, 3:7]
        if parents[i] < 0:
            pos[i], rot[i] = t, q
        else:
            p = parents[i]
            pos[i] = pos[p] + qrot(rot[p], t)
            rot[i] = qmul(rot[p], q)
    return names, parents, pos, rot


if __name__ == '__main__':
    names, parents, pos, rot = world(sys.argv[1])
    for i, nm in enumerate(names):
        print(f'{i:3d} {nm:24s} parent {parents[i]:3d}  {pos[i][0]:8.3f} {pos[i][1]:8.3f} {pos[i][2]:8.3f}')
    if '--json' in sys.argv:
        json.dump({'names': names, 'parents': parents, 'pos': pos.tolist(), 'rot': rot.tolist()},
                  open(sys.argv[sys.argv.index('--json') + 1], 'w'))
