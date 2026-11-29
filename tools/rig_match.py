"""Find which skeleton bone each skinning palette entry of an .rbm stands for, using geometry.

For each referenced bone, compute the weighted centroid of its vertices, then find the skeleton bone whose
segment (joint -> children) is closest.
usage: python rig_match.py model.rbm skeleton.skeleton [--verify]
--verify: compare the result with the original palette (to validate the method on a working model).
"""
import math, re, struct, sys, collections


def parse_skeleton(path):
    txt = open(path, encoding='latin-1').read()
    objs = {m.group(1): m.group(2) for m in re.finditer(r'<hkobject name="(#\d+)" class="hkaBone"[^>]*>(.*?)</hkobject>', txt, re.S)}
    m = re.search(r'<hkparam name="bones" numelements="\d+">(.*?)</hkparam>', txt, re.S)
    ids = re.findall(r'#\d+', m.group(1))
    names = [re.search(r'<hkparam name="name">([^<]*)<', objs[i]).group(1) for i in ids]
    parents = [int(x) for x in re.search(r'<hkparam name="parentIndices" numelements="\d+">([^<]*)<', txt).group(1).split()]
    pose_txt = re.search(r'<hkparam name="referencePose" numelements="\d+">([^<]*)<', txt).group(1)
    groups = re.findall(r'\(([^)]*)\)', pose_txt)
    vals = [[float(v) for v in g.split()] for g in groups]
    local = [(vals[3 * i], vals[3 * i + 1], vals[3 * i + 2]) for i in range(len(names))]
    return names, parents, local


def qrot(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    # v' = q v q*
    tx = 2 * (y * vz - z * vy); ty = 2 * (z * vx - x * vz); tz = 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def world_positions(parents, local):
    pos, rot = [None] * len(local), [None] * len(local)
    for i, (t, q, s) in enumerate(local):
        p = parents[i]
        if p < 0:
            pos[i], rot[i] = t, q
        else:
            r = qrot(rot[p], t)
            pos[i] = (pos[p][0] + r[0], pos[p][1] + r[1], pos[p][2] + r[2])
            rot[i] = qmul(rot[p], q)
    return pos


def read_rbm(path):
    d = open(path, 'rb').read()
    p = 4 + 5 + 12 + 24
    nb = struct.unpack_from('<I', d, p)[0]; p += 4
    blocks = []
    for _ in range(nb):
        p += 4 + 29
        for _ in range(8):
            ln = struct.unpack_from('<I', d, p)[0]; p += 4 + ln
        p += 4
        nv = struct.unpack_from('<I', d, p)[0]; p += 4
        verts = []
        for i in range(nv):
            o = p + i * 20
            verts.append((struct.unpack_from('<3f', d, o), d[o + 12:o + 16], d[o + 16:o + 20]))
        p += nv * 20
        n2 = struct.unpack_from('<I', d, p)[0]; p += 4 + n2 * 20
        nbt = struct.unpack_from('<I', d, p)[0]; p += 4
        pals = []
        for _ in range(nbt):
            size, off, nbones = struct.unpack_from('<3I', d, p)
            pals.append((p + 12, list(struct.unpack_from(f'<{nbones}h', d, p + 12)))); p += 12 + 2 * nbones
        nf = struct.unpack_from('<I', d, p)[0]; p += 4 + nf * 2
        if struct.unpack_from('<I', d, p)[0] == 0x89ABCDEF:
            p += 4
        blocks.append((verts, pals))
    return blocks


def seg_dist(c, a, b):
    ab = [b[k] - a[k] for k in range(3)]; ac = [c[k] - a[k] for k in range(3)]
    L = sum(x * x for x in ab)
    t = 0 if L == 0 else max(0, min(1, sum(ab[k] * ac[k] for k in range(3)) / L))
    q = [a[k] + t * ab[k] for k in range(3)]
    return math.dist(c, q)


def match(model, skeleton):
    names, parents, local = parse_skeleton(skeleton)
    pos = world_positions(parents, local)
    children = collections.defaultdict(list)
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for verts, pals in read_rbm(model):
        pal = pals[0][1]
        for (x, y, z), w, idx in verts:
            for k in range(4):
                if w[k] and idx[k] < len(pal) and pal[idx[k]] >= 0:
                    a = acc[pal[idx[k]]]
                    a[0] += x * w[k]; a[1] += y * w[k]; a[2] += z * w[k]; a[3] += w[k]
    result = {}
    costs = []
    for g, (sx, sy, sz, sw) in acc.items():
        c = (sx / sw, sy / sw, sz / sw)
        best = []
        for b in range(len(names)):
            segs = [seg_dist(c, pos[b], pos[ch]) for ch in children[b]] or [math.dist(c, pos[b])]
            best.append((min(segs), b))
            costs.append((min(segs), g, b))
        best.sort()
        result[g] = [c, best[:3], None]
    # one-to-one assignment: each palette entry -> a distinct bone, by increasing cost
    costs.sort()
    used_g, used_b = set(), set()
    for dist, g, b in costs:
        if g in used_g or b in used_b:
            continue
        result[g][2] = b
        used_g.add(g); used_b.add(b)
    return names, pos, result


if __name__ == '__main__':
    names, pos, result = match(sys.argv[1], sys.argv[2])
    verify = '--verify' in sys.argv
    good = good_u = top3 = 0
    for g in sorted(result):
        c, best, uniq = result[g]
        guess = best[0][1]
        if verify:
            good += guess == g
            good_u += uniq == g
            top3 += g in [b for _, b in best]
        label = names[g] if verify and g < len(names) else f'#{g}'
        print(f'{label:>20} -> closest {names[guess]:<18} | one-to-one {names[uniq]:<18} (dist {best[0][0]:.3f})')
    if verify:
        print(f'\nclosest exact: {good}/{len(result)} | one-to-one exact: {good_u}/{len(result)} | top 3: {top3}/{len(result)}')
    xs = [p[0] for p in pos]; ys = [p[1] for p in pos]; zs = [p[2] for p in pos]
    print('skeleton: x', round(min(xs), 2), round(max(xs), 2), 'y', round(min(ys), 2), round(max(ys), 2), 'z', round(min(zs), 2), round(max(zs), 2))
