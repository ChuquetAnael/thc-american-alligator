"""Write a NEW Havok 5.5 spline-compressed animation (.ban binary packfile) with any number of transform tracks.

tools/havok_spline.encode_into() can only rewrite a copy of a clip in place (same file size, same tracks). This writer
rebuilds the packfile: the header and the __classnames__ section are copied from a template clip (any game .ban), the
__data__ section is laid out again from the template's objects:
  hkRootLevelContainer, hkaAnimationContainer, hkxScene   copied (their fixups relocated)
  hkaSplineSkeletalAnimation   new header fields + annotation track pointers, block offsets, float block offsets, data
  hkaDefaultAnimatedReferenceFrame   new duration and root motion samples (xyz = root translation, w = yaw)
  hkaAnnotationTrack x tracks   "<bone>_AnimationTrack" (the game binds clip tracks to skeleton bones by these names)
  hkaAnimationBinding   identity transformTrackToBoneIndices (0..tracks-1), blend hint kept from the template
Objects are 16-byte aligned; each one's arrays and strings follow it (as in Avalanche's files). One block only
(<= 255 frames: every game clip of the wolverine has <= 191).

python API:
    write(template_ban, track_names, poses, motion=None, fps=30, blend_hint=None) -> bytes
        poses[f][t] = (translation xyz, rotation xyzw, scale xyz), local to the parent bone
        motion[f] = (x, y, z, yaw) root motion per frame (default: none, all zero)
usage: python ban_write.py check template.ban      re-encode a game clip with this writer, decode both, compare
"""
import math, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import havok_spline as H


class Chunk:
    """One object: its bytes (object + its own arrays/strings), local fixups (src, dst) relative to the chunk start,
    global fixups (src, target chunk index), class name offset in __classnames__."""
    def __init__(self, data, local, glob, cls):
        self.data, self.local, self.glob, self.cls = bytearray(data), list(local), list(glob), cls


def _pad(buf, n, byte=0):
    while len(buf) % n:
        buf.append(byte)


def parse(d):
    secs = H.sections(d)
    ds, loc, glob, virt, exp, imp, end = secs['__data__']
    cn = secs['__classnames__'][0]
    objs = []
    p = ds + virt
    while p + 12 <= ds + exp:
        off, sec, co = struct.unpack_from('<3I', d, p)
        p += 12
        if off != 0xFFFFFFFF:
            objs.append((off, co))
    objs.sort()
    starts = [o for o, _ in objs] + [loc]
    lf, gf = [], []
    p = ds + loc
    while p + 8 <= ds + glob:
        a, b = struct.unpack_from('<II', d, p); p += 8
        if a != 0xFFFFFFFF:
            lf.append((a, b))
    p = ds + glob
    while p + 12 <= ds + virt:
        a, s, b = struct.unpack_from('<3I', d, p); p += 12
        if a != 0xFFFFFFFF:
            gf.append((a, b))

    def owner(x):
        for i in range(len(objs)):
            if starts[i] <= x < starts[i + 1]:
                return i
        raise ValueError(x)
    index = {o: i for i, (o, _) in enumerate(objs)}
    chunks = []
    for i, (o, co) in enumerate(objs):
        chunks.append(Chunk(d[ds + o: ds + starts[i + 1]],
                            [(a - o, b - o) for a, b in lf if owner(a) == i],
                            [(a - o, index[b]) for a, b in gf if owner(a) == i],
                            co))
    names = [d[cn + co:].split(b'\0')[0].decode() for _, co in objs]
    return secs, chunks, names


def serialize(template, chunks):
    secs = H.sections(template)
    ds = secs['__data__'][0]
    data = bytearray()
    at = []
    for c in chunks:
        _pad(data, 16)
        at.append(len(data))
        data += c.data
    _pad(data, 16)
    loc_off = len(data)
    for i, c in enumerate(chunks):
        for a, b in c.local:
            data += struct.pack('<II', at[i] + a, at[i] + b)
    _pad(data, 16, 0xFF)
    glob_off = len(data)
    for i, c in enumerate(chunks):
        for a, j in c.glob:
            data += struct.pack('<3I', at[i] + a, 2, at[j])
    _pad(data, 16, 0xFF)
    virt_off = len(data)
    for i, c in enumerate(chunks):
        data += struct.pack('<3I', at[i], 0, c.cls)
    _pad(data, 16, 0xFF)
    end = len(data)
    out = bytearray(template[:ds])
    for i in range(struct.unpack_from('<i', template, 0x14)[0]):
        o = 0x40 + i * 0x30
        if template[o:o + 20].split(b'\0')[0] == b'__data__':
            struct.pack_into('<7I', out, o + 20, ds, loc_off, glob_off, virt_off, end, end, end)
    return bytes(out + data)


def _quat_canonical(poses):
    """Keep each track's quaternions in one hemisphere from frame to frame (no 360-degree flips when interpolated)."""
    out = [[list(map(list, tr)) for tr in fr] for fr in poses]
    for t in range(len(out[0])):
        for f in range(1, len(out)):
            a, b = out[f - 1][t][1], out[f][t][1]
            if sum(x * y for x, y in zip(a, b)) < 0:
                out[f][t][1] = [-x for x in b]
    return out


def write(template_ban, track_names, poses, motion=None, fps=30, blend_hint=None):
    d = open(template_ban, 'rb').read()
    secs, chunks, names = parse(d)
    n, tracks = len(poses), len(track_names)
    assert 2 <= n <= 255 and all(len(p) == tracks for p in poses), (n, tracks)
    poses = _quat_canonical(poses)
    fd = 1.0 / fps
    duration = (n - 1) * fd
    k_anim = names.index('hkaSplineSkeletalAnimation')
    k_ref = names.index('hkaDefaultAnimatedReferenceFrame')
    k_bind = names.index('hkaAnimationBinding')
    k_tracks = [i for i, s in enumerate(names) if s == 'hkaAnnotationTrack']
    keep = [i for i in range(len(chunks)) if i not in (k_anim, k_ref, k_bind, *k_tracks)]

    # new chunk order: kept objects (root container, animation container, ...) in place, then the animation objects
    order = []
    for i in range(len(chunks)):
        if i in keep:
            order.append(('old', i))
        elif i == k_anim:
            order.append(('anim', None))
    order += [('ref', None)] + [('track', t) for t in range(tracks)] + [('bind', None)]
    pos = {key: j for j, key in enumerate(order)}

    def remap_old(i):
        if i == k_anim:
            return pos[('anim', None)]
        if i == k_ref:
            return pos[('ref', None)]
        if i == k_bind:
            return pos[('bind', None)]
        return pos[('old', i)]

    new = []
    block = H.encode_block(poses)
    mask_size = 4 * tracks
    for kind, i in order:
        if kind == 'old':
            c = chunks[i]
            new.append(Chunk(c.data, c.local, [(a, remap_old(j)) for a, j in c.glob], c.cls))
        elif kind == 'anim':
            c = chunks[k_anim]
            head = bytearray(c.data[:128])
            struct.pack_into('<f', head, 12, duration)
            struct.pack_into('<2i', head, 16, tracks, 0)
            struct.pack_into('<i', head, 32, tracks)
            struct.pack_into('<4i', head, 36, n, 1, 256, mask_size)
            struct.pack_into('<3f', head, 52, 255 * fd, 1 / (255 * fd), fd)
            body = bytearray(head)
            local, glob = [], [(24, pos[('ref', None)])]
            local.append((28, len(body)))
            for t in range(tracks):
                glob.append((len(body), pos[('track', t)]))
                body += bytes(4)
            _pad(body, 16)
            local.append((64, len(body)))
            struct.pack_into('<iI', body, 68, 1, 0xC0000001)
            body += struct.pack('<I', 0)
            _pad(body, 16)
            local.append((76, len(body)))
            struct.pack_into('<iI', body, 80, 1, 0xC0000001)
            body += struct.pack('<I', (len(block) + 15) // 16 * 16)
            _pad(body, 16)
            struct.pack_into('<iI', body, 92, 0, 0xC0000000)          # transformOffsets: empty
            struct.pack_into('<iI', body, 104, 0, 0xC0000000)         # floatOffsets: empty
            local.append((112, len(body)))
            data_len = (len(block) + 15) // 16 * 16
            struct.pack_into('<iI', body, 116, data_len, 0xC0000000 | data_len)
            body += block + bytes(data_len - len(block))
            new.append(Chunk(body, local, glob, c.cls))
        elif kind == 'ref':
            c = chunks[k_ref]
            head = bytearray(c.data[:64])
            struct.pack_into('<f', head, 48, duration)
            mot = motion if motion is not None else [(0.0, 0.0, 0.0, 0.0)] * n
            assert len(mot) == n
            struct.pack_into('<iI', head, 56, n, 0)                   # simple array: pointer + count
            body = head + b''.join(struct.pack('<4f', *m) for m in mot)
            new.append(Chunk(body, [(52, 64)], [], c.cls))
        elif kind == 'track':
            c = chunks[k_tracks[0]]
            body = bytearray(c.data[:16])
            body += (track_names[i] + '_AnimationTrack').encode('latin-1') + b'\0'
            _pad(body, 16)
            new.append(Chunk(body, [(0, 16)], [], c.cls))
        elif kind == 'bind':
            c = chunks[k_bind]
            head = bytearray(c.data[:32])
            if blend_hint is not None:
                head[20] = blend_hint
            struct.pack_into('<i', head, 8, tracks)
            body = head + struct.pack(f'<{tracks}h', *range(tracks))
            _pad(body, 16)
            new.append(Chunk(body, [(4, 32)], [(0, pos[('anim', None)])], c.cls))
    return serialize(d, new)


def _check(template):
    a = H.decode(template)
    names = [nm or f'track{t}' for t, nm in enumerate(a.track_names)]
    mot = None
    d = open(template, 'rb').read()
    secs, chunks, cnames = parse(d)
    ref = chunks[cnames.index('hkaDefaultAnimatedReferenceFrame')]
    cnt = struct.unpack_from('<i', ref.data, 56)[0]
    mot = [struct.unpack_from('<4f', ref.data, 64 + 16 * i) for i in range(cnt)]
    if len(mot) != len(a.frames):
        mot = None
    out = write(template, names, a.frames, mot)
    tmp = template + '.ban_write_check.tmp'
    open(tmp, 'wb').write(out)
    try:
        b = H.decode(tmp)
    finally:
        os.remove(tmp)
    worst_t = worst_r = 0.0
    for fa, fb in zip(a.frames, b.frames):
        for (ta, qa, _), (tb, qb, _) in zip(fa, fb):
            worst_t = max(worst_t, max(abs(x - y) for x, y in zip(ta, tb)))
            dot = min(1.0, abs(sum(x * y for x, y in zip(qa, qb))))
            worst_r = max(worst_r, math.degrees(2 * math.acos(dot)))
    print(f'{template}: {len(d):,} -> {len(out):,} bytes, {b.tracks} tracks, {len(b.frames)} frames, '
          f'names equal {b.track_names == a.track_names}, worst translation {worst_t * 1000:.2f} mm, rotation {worst_r:.2f} deg')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        for f in sys.argv[2:]:
            _check(f)
