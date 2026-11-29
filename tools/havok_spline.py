"""Read and write Havok 5.5 spline-compressed skeletal animations (.ban binary packfiles, hkaSplineSkeletalAnimation).

decode(path)            -> Anim with .frames[f][track] = (translation xyz, rotation xyzw, scale xyz), .fps
encode_into(path, poses, out)
                        -> writes a copy of the .ban (same file size) whose animation holds len(poses) frames
                           (each pose = list per track of (t, q, s)), 1 frame per 1/30 s
Block data layout (per block): a 4-byte mask per transform track (quantization byte, position/rotation/scale
flag bytes: static bits 0-3, spline bits 4-7), aligned to 4, then per track position, rotation, scale:
spline = u16 numItems, u8 degree, u8 knots[numItems+degree+2], then min/max floats per spline component (or
the float of a static one) and (numItems+1) quantized control points; static rotation = one quantized quaternion.
usage: python havok_spline.py <file.ban>   (prints a summary)
"""
import math, struct, sys

ROT_SIZE = {0: 4, 1: 5, 2: 6, 3: 3, 4: 2, 5: 16}      # POLAR32, THREECOMP40, THREECOMP48, THREECOMP24, STRAIGHT16, UNCOMPRESSED
ROT_ALIGN = {0: 4, 1: 1, 2: 2, 3: 1, 4: 2, 5: 4}


def sections(d):
    out = {}
    for i in range(struct.unpack_from('<i', d, 0x14)[0]):
        o = 0x40 + i * 0x30
        out[d[o:o + 20].split(b'\0')[0].decode()] = struct.unpack_from('<7I', d, o + 20)
    return out


class Anim:
    pass


def locate(d):
    """Animation object, its local fixups (field offset -> data offset) and field values."""
    secs = sections(d)
    cn, data = secs['__classnames__'], secs['__data__']
    ds = data[0]
    fix = {}
    p = ds + data[1]
    while p + 8 <= ds + data[2]:
        src, dst = struct.unpack_from('<II', d, p)
        p += 8
        if src != 0xFFFFFFFF:
            fix[src] = dst
    p = ds + data[3]
    obj = binding = None
    while p + 12 <= ds + data[4]:
        off, sec, co = struct.unpack_from('<3I', d, p)
        p += 12
        if off == 0xFFFFFFFF:
            break
        cname = d[cn[0] + co:].split(b'\0')[0]
        if cname == b'hkaSplineSkeletalAnimation':
            obj = off
        elif cname == b'hkaAnimationBinding':
            binding = off
    a = Anim()
    a.ds, a.obj, a.fix = ds, obj, fix
    # hkaAnimationBinding: +4 transformTrackToBoneIndices (hkArray<hkInt16>): track -> skeleton bone
    a.track_to_bone = None
    if binding is not None and binding + 4 in fix:
        n = struct.unpack_from('<i', d, ds + binding + 8)[0]
        a.track_to_bone = list(struct.unpack_from(f'<{n}h', d, ds + fix[binding + 4]))
    o = ds + obj
    a.duration = struct.unpack_from('<f', d, o + 12)[0]
    a.tracks = struct.unpack_from('<i', d, o + 16)[0]
    a.float_tracks = struct.unpack_from('<i', d, o + 20)[0]
    (a.num_frames, a.num_blocks, a.max_frames_per_block, a.mask_size) = struct.unpack_from('<4i', d, o + 36)
    a.block_duration, a.block_inv, a.frame_duration = struct.unpack_from('<3f', d, o + 52)

    def array(field):
        ptr_at = obj + field
        size = struct.unpack_from('<i', d, o + field + 4)[0]
        return (ds + fix[ptr_at]) if ptr_at in fix else None, size, field

    a.block_offsets = array(64)
    a.float_block_offsets = array(76)
    a.data = array(112)
    # annotation tracks (+28): one per transform track, {char* trackName, hkArray annotations} = 16 bytes; the
    # game binds tracks to skeleton bones by these names (the wolverine clips use another bone order than its
    # .skeleton, with an identity hkaAnimationBinding)
    # annotationTracks is an array of pointers to hkaAnnotationTrack objects (global fixups), each starting with
    # its char* trackName (local fixup) "<bone>_AnimationTrack"
    gfix = {}
    p = ds + data[2]
    while p + 12 <= ds + data[3]:
        src, sec, dst = struct.unpack_from('<3I', d, p)
        p += 12
        if src != 0xFFFFFFFF:
            gfix[src] = dst
    a.track_names = []
    if obj + 28 in fix:
        base = fix[obj + 28]
        for i in range(struct.unpack_from('<i', d, o + 32)[0]):
            track_obj = gfix.get(base + 4 * i)
            name = None
            if track_obj is not None and track_obj in fix:
                name = d[ds + fix[track_obj]:].split(b'\0')[0].decode('latin-1')
                name = name[:-len('_AnimationTrack')] if name.endswith('_AnimationTrack') else name
            a.track_names.append(name)
    return a


def read_quat(d, p, kind):
    if kind == 5:
        return list(struct.unpack_from('<4f', d, p))
    if kind == 2:                                           # THREECOMP48
        x, y, z = struct.unpack_from('<3H', d, p)
        shift = ((y >> 14) & 2) | ((x >> 15) & 1)
        neg = (z >> 15) != 0
        frac = 0.000043161
        v = [((c & 0x7FFF) - 0x3FFF) * frac for c in (x, y, z)]
        w = math.sqrt(max(0.0, 1.0 - sum(c * c for c in v)))
        if neg:
            w = -w
        q = v[:]
        q.insert(shift, w)
        return q
    if kind == 1:                                           # THREECOMP40
        b = int.from_bytes(d[p:p + 5], 'little')
        frac = 0.000345436
        vals = [((b >> (12 * i)) & 0xFFF) for i in range(3)]
        shift = (b >> 36) & 3
        neg = (b >> 38) & 1
        v = [(c - 2047) * frac for c in vals]
        w = math.sqrt(max(0.0, 1.0 - sum(c * c for c in v)))
        if neg:
            w = -w
        q = v[:]
        q.insert(shift, w)
        return q
    raise NotImplementedError(f'rotation quantization {kind}')


def bspline(knots, degree, points, u):
    """De Boor evaluation; points: list of vectors."""
    n = len(points) - 1
    span = degree
    while span < n and knots[span + 1] <= u:
        span += 1
    d = [list(points[j + span - degree]) for j in range(degree + 1)]
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            i = j + span - degree
            den = knots[i + degree + 1 - r] - knots[i]
            alpha = 0.0 if den == 0 else (u - knots[i]) / den
            d[j] = [(1 - alpha) * a + alpha * b for a, b in zip(d[j - 1], d[j])]
    return d[degree]


def align(p, base, n):
    return base + (p - base + n - 1) // n * n


def decode_block(d, start, a, local_frames):
    masks = [struct.unpack_from('<4B', d, start + 4 * t) for t in range(a.tracks)]
    p = start + a.mask_size
    p = align(p, start, 4)
    out = [[None] * a.tracks for _ in range(local_frames)]
    for t, (quant, ptype, rtype, stype) in enumerate(masks):
        pq, rq, sq = quant & 3, (quant >> 2) & 0xF, (quant >> 6) & 3
        tracks = {}
        for kind, flags, q, default in (('t', ptype, pq, 0.0), ('s', stype, sq, 1.0)):
            pass
        # position
        def vec3(p, flags, q, default):
            if flags & 0xF0:
                n, deg = struct.unpack_from('<HB', d, p)
                p += 3
                knots = list(d[p:p + n + deg + 2])
                p += n + deg + 2
                p = align(p, start, 4)
                comp = []
                for c in range(3):
                    if flags & (0x10 << c):
                        lo, hi = struct.unpack_from('<2f', d, p); p += 8
                        comp.append(('s', lo, hi))
                    elif flags & (1 << c):
                        comp.append(('c', struct.unpack_from('<f', d, p)[0])); p += 4
                    else:
                        comp.append(('c', default))
                pts = []
                size = 1 if q == 0 else 2
                for _ in range(n + 1):
                    v = []
                    for c in comp:
                        if c[0] == 's':
                            raw = d[p] if size == 1 else struct.unpack_from('<H', d, p)[0]
                            p += size
                            v.append(c[1] + (c[2] - c[1]) * raw / (255.0 if size == 1 else 65535.0))
                        else:
                            v.append(c[1])
                    pts.append(v)
                p = align(p, start, 4)
                return p, ('spline', knots, deg, pts)
            vals = []
            for c in range(3):
                if flags & (1 << c):
                    vals.append(struct.unpack_from('<f', d, p)[0]); p += 4
                else:
                    vals.append(default)
            return p, ('static', vals)

        p, pos = vec3(p, ptype, pq, 0.0)
        # rotation
        if rtype & 0xF0:
            n, deg = struct.unpack_from('<HB', d, p)
            p += 3
            knots = list(d[p:p + n + deg + 2])
            p += n + deg + 2
            p = align(p, start, ROT_ALIGN[rq])
            pts = []
            for _ in range(n + 1):
                pts.append(read_quat(d, p, rq)); p += ROT_SIZE[rq]
            rot = ('spline', knots, deg, pts)
        elif rtype & 0x0F:
            p = align(p, start, ROT_ALIGN[rq])
            rot = ('static', read_quat(d, p, rq)); p += ROT_SIZE[rq]
        else:
            rot = ('static', [0.0, 0.0, 0.0, 1.0])
        p = align(p, start, 4)
        p, scl = vec3(p, stype, sq, 1.0)
        for f in range(local_frames):
            def ev(x):
                return x[1] if x[0] == 'static' else bspline(x[1], x[2], x[3], f)
            q = ev(rot)
            ln = math.sqrt(sum(c * c for c in q)) or 1.0
            out[f][t] = (ev(pos), [c / ln for c in q], ev(scl))
    return out


def decode(path):
    d = open(path, 'rb').read()
    a = locate(d)
    a.fps = 1.0 / a.frame_duration if a.frame_duration else 30.0
    boffs = [struct.unpack_from('<I', d, a.block_offsets[0] + 4 * i)[0] for i in range(a.block_offsets[1])]
    frames = []
    for b, off in enumerate(boffs):
        first = b * (a.max_frames_per_block - 1)
        count = min(a.max_frames_per_block, a.num_frames - first)
        block = decode_block(d, a.data[0] + off, a, count)
        frames.extend(block if b == len(boffs) - 1 else block[:-1])
    a.frames = frames
    return a


def write_quat40(q):
    """THREECOMP40, the format the game's own clips use: the largest component is dropped (index in bits
    36-37, kept positive), the other three are 12-bit values (v / 0.000345436 + 2047)."""
    q = list(q)
    big = max(range(4), key=lambda i: abs(q[i]))
    if q[big] < 0:
        q = [-c for c in q]
    rest = [q[i] for i in range(4) if i != big]
    vals = [max(0, min(4095, round(c / 0.000345436) + 2047)) for c in rest]
    bits = vals[0] | (vals[1] << 12) | (vals[2] << 24) | (big << 36)
    return bits.to_bytes(5, 'little')


def encode_block(poses):
    """One block, every component a degree-1 spline through the poses (constant ones static); rotations
    THREECOMP40, positions/scales 16-bit."""
    n = len(poses)
    tracks = len(poses[0])
    knots = [0] + list(range(n)) + [n - 1]                   # degree 1: numItems+degree+2 = n+2 knots
    masks, body = bytearray(), bytearray()

    def pad(buf, k):
        while len(buf) % k:
            buf.append(0)

    for t in range(tracks):
        quant = (1) | (1 << 2) | (1 << 6)                    # pos 16-bit, rot THREECOMP40, scale 16-bit
        flags = []
        chunks = []
        for idx, default in ((0, 0.0), (2, 1.0)):
            comps = [[poses[f][t][idx][c] for f in range(n)] for c in range(3)]
            fl = 0
            for c in range(3):
                if max(comps[c]) - min(comps[c]) > 1e-6:
                    fl |= 0x10 << c
                elif abs(comps[c][0] - default) > 1e-7:
                    fl |= 1 << c
            flags.append(fl)
            chunks.append((fl, comps))
        rot_static = all(max(abs(a - b) for a, b in zip(poses[f][t][1], poses[0][t][1])) < 1e-7 for f in range(n))
        rflag = 0x0F if rot_static else 0xF0
        masks += bytes([quant, flags[0], rflag, flags[1]])
        for part in range(3):
            if part == 1:
                if rflag & 0xF0:
                    body += struct.pack('<HB', n - 1, 1) + bytes(knots)
                    for f in range(n):                          # THREECOMP40: 1-byte alignment
                        body += write_quat40(poses[f][t][1])
                else:
                    body += write_quat40(poses[0][t][1])
                pad(body, 4)
                continue
            fl, comps = chunks[0 if part == 0 else 1]
            if fl & 0xF0:
                body += struct.pack('<HB', n - 1, 1) + bytes(knots)
                pad(body, 4)
                ranges = []
                for c in range(3):
                    if fl & (0x10 << c):
                        lo, hi = min(comps[c]), max(comps[c])
                        body += struct.pack('<2f', lo, hi)
                        ranges.append((lo, hi))
                    elif fl & (1 << c):
                        body += struct.pack('<f', comps[c][0])
                        ranges.append(None)
                    else:
                        ranges.append(None)
                for f in range(n):
                    for c in range(3):
                        if ranges[c]:
                            lo, hi = ranges[c]
                            v = 0 if hi == lo else round((comps[c][f] - lo) / (hi - lo) * 65535)
                            body += struct.pack('<H', max(0, min(65535, v)))
                pad(body, 4)
            else:
                for c in range(3):
                    if fl & (1 << c):
                        body += struct.pack('<f', comps[c][0])
    pad(masks, 4)
    return bytes(masks) + bytes(body)


def encode_into(path, poses, out):
    d = bytearray(open(path, 'rb').read())
    a = locate(d)
    block = encode_block(poses)
    assert a.float_tracks == 0, 'float tracks not supported'
    capacity = a.data[1]
    assert len(block) <= capacity, f'{len(block)} bytes do not fit in {capacity}'
    n = len(poses)
    o = a.ds + a.obj
    fd = 1.0 / 30
    struct.pack_into('<f', d, o + 12, (n - 1) * fd)
    struct.pack_into('<4i', d, o + 36, n, 1, a.max_frames_per_block, a.mask_size)
    struct.pack_into('<3f', d, o + 52, (a.max_frames_per_block - 1) * fd, 1 / ((a.max_frames_per_block - 1) * fd), fd)
    struct.pack_into('<i', d, o + 68, 1)                                    # one block
    struct.pack_into('<I', d, a.block_offsets[0], 0)
    if a.float_block_offsets[0]:
        struct.pack_into('<i', d, o + 80, 1)
        struct.pack_into('<I', d, a.float_block_offsets[0], (len(block) + 15) // 16 * 16)
    start = a.data[0]
    d[start:start + capacity] = block + bytes(capacity - len(block))       # array keeps its size: padded
    open(out, 'wb').write(d)


if __name__ == '__main__':
    a = decode(sys.argv[1])
    print(f'{sys.argv[1]}: {a.tracks} tracks, {len(a.frames)} frames ({a.num_frames} declared), '
          f'{a.num_blocks} block(s), duration {a.duration:.3f} s')
    for t in range(3):
        print('  track', t, [round(x, 4) for x in a.frames[0][t][0]], [round(x, 4) for x in a.frames[0][t][1]])
