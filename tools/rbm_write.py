"""Write a NEW skinned .rbm model from scratch: positions, UVs, triangles, bone weights, one or several blocks.

The header, the block header and the vertex/stream layouts are those of a template model (any skinned game model;
the mandarin duck female is used: its first block gives the byte layout and the order of the normal/tangent/binormal
slots). Each block has one skinning batch with a palette of up to 42 skeleton bone indices (-1 = unused), vertices with
4 weights (u8, sum 255) and 4 local palette indices, and at most 65535 vertices (u16 triangle indices). A model can have
many blocks: the game's cats have 6-7, cut only to stay under 42 bones per block.

python API:
    build(template_rbm, textures, xyz, uv, faces, weights, local, palette) -> bytes   (one block)
        textures: up to 8 file names (diffuse, normal, material...), xyz (n,3), uv (n,2), faces (m,3),
        weights (n,4) floats (normalised here), local (n,4) palette indices, palette list of skeleton bone ids
    split(xyz, uv, faces, weights, bones) -> list of blocks
        whole mesh with SKELETON bone ids bones (n,4): cut into blocks of <= 42 bones / 65535 vertices
    build_blocks(template_rbm, blocks) -> bytes
        blocks = dicts (split's output + 'textures', optional 'header' = 29-byte block header)
usage: python rbm_write.py check model.rbm     re-read every block with the layout of this writer and print a summary
"""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import rbm_obj

MARKER = 0x89ABCDEF


def blocks(d):
    """(offset of the block type, vstart, nv, sstart, batches start, faces start, nf, end) of every block."""
    p = 4 + 5 + 12 + 24
    nb = struct.unpack_from('<I', d, p)[0]; p += 4
    out = []
    for _ in range(nb):
        b0 = p
        p += 4 + 29
        for _ in range(8):
            p += 4 + struct.unpack_from('<I', d, p)[0]
        p += 4
        nv = struct.unpack_from('<I', d, p)[0]; p += 4
        vstart = p; p += nv * 20
        n2 = struct.unpack_from('<I', d, p)[0]; p += 4
        sstart = p; p += n2 * 20
        bstart = p
        nbt = struct.unpack_from('<I', d, p)[0]; p += 4
        for _ in range(nbt):
            p += 12 + 2 * struct.unpack_from('<I', d, p + 8)[0]
        nf = struct.unpack_from('<I', d, p)[0]; p += 4
        fstart = p; p += nf * 2
        assert struct.unpack_from('<I', d, p)[0] == MARKER, 'end marker not found'
        p += 4
        out.append((b0, vstart, nv, sstart, bstart, fstart, nf, p))
    return out


def frame_order_of_block0(d):
    b0, vstart, nv, sstart, bstart, fstart, nf, end = blocks(d)[0]
    xyz = np.array([struct.unpack_from('<3f', d, vstart + i * 20) for i in range(nv)])
    uv = np.array([struct.unpack_from('<2f', d, sstart + i * 20 + 12) for i in range(nv)])
    faces = np.array(struct.unpack_from(f'<{nf}H', d, fstart)).reshape(-1, 3)
    fr = np.array([[list(d[sstart + i * 20 + 4 * j: sstart + i * 20 + 4 * j + 3]) for j in range(3)] for i in range(nv)],
                  float) / 127.5 - 1
    N, T, B = rbm_obj.compute_frames(xyz, uv, faces)
    order, score = [], []
    for j in range(3):
        best = max((abs(np.mean(np.sum(fr[:, j] * v, axis=1))), name, np.sign(np.mean(np.sum(fr[:, j] * v, axis=1))))
                   for name, v in (('N', N), ('T', T), ('B', B)))
        order.append(best[1] if best[2] > 0 else '-' + best[1])
        score.append(round(float(best[0]), 3))
    return order, score


MAX_BONES = 42          # palette size of every skinning batch in the game's models (the skinned shader's bone array)
MAX_VERTS = 65535       # triangle indices are u16, per block


def _block_bytes(t, b0, header, textures, xyz, uv, faces, w8, local, palette, frames, order):
    out = bytearray(t[b0:b0 + 4])                                         # block type (SkinnedGeneral)
    out += header if header is not None else t[b0 + 4:b0 + 33]           # 29-byte block header (flags...)
    texs = list(textures) + [''] * (8 - len(textures))
    for s in texs:
        out += struct.pack('<I', len(s)) + s.encode('latin-1')
    out += struct.pack('<I', 3)                                           # the template's "unknown" value
    n = len(xyz)
    out += struct.pack('<I', n)
    for i in range(n):
        out += struct.pack('<3f', *xyz[i]) + bytes(int(x) for x in w8[i]) + bytes(int(x) for x in local[i])
    out += struct.pack('<I', n)
    for i in range(n):
        for name in order:
            vec = -frames[name[1:]][i] if name.startswith('-') else frames[name][i]
            out += bytes(np.clip(np.round((vec + 1) * 127.5), 0, 255).astype(int).tolist()) + bytes(1)
        out += struct.pack('<2f', *uv[i])
    pal = list(palette) + [-1] * (MAX_BONES - len(palette))
    out += struct.pack('<I', 1) + struct.pack('<3I', faces.size, 0, MAX_BONES) + struct.pack(f'<{MAX_BONES}h', *pal)
    out += struct.pack('<I', faces.size) + faces.astype('<u2').tobytes()
    out += struct.pack('<I', MARKER)
    return out


def _weights_u8(weights):
    w = np.asarray(weights, float)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    w8 = np.round(w * 255).astype(int)
    for i in range(len(w8)):                                              # make each row sum to exactly 255
        k = int(np.argmax(w8[i]))
        w8[i, k] += 255 - int(w8[i].sum())
    return w8


def build_blocks(template_rbm, blocks_in):
    """Several blocks in one model. blocks_in: dicts with keys textures, xyz, uv, faces, weights, local, palette and
    optionally frames ({'N', 'T', 'B'} per-vertex arrays; split() passes the whole mesh's, so the seams between blocks
    get the same normals) and header (29 bytes; default = the template's first block = opaque body)."""
    t = open(template_rbm, 'rb').read()
    order, score = frame_order_of_block0(t)
    assert sorted(o.lstrip('-') for o in order) == ['B', 'N', 'T'] and min(score) > 0.6, (order, score)
    b0 = blocks(t)[0][0]
    allxyz = np.concatenate([np.asarray(b['xyz'], float) for b in blocks_in])
    head = bytearray(t[:4 + 5 + 12 + 24])
    struct.pack_into('<6f', head, 21, *allxyz.min(0), *allxyz.max(0))   # bounding box of the whole model
    out = bytearray(head) + struct.pack('<I', len(blocks_in))
    for b in blocks_in:
        xyz, uv = np.asarray(b['xyz'], float), np.asarray(b['uv'], float)
        faces = np.asarray(b['faces'], int)
        n = len(xyz)
        assert n <= MAX_VERTS and len(b['palette']) <= MAX_BONES and faces.max() < n, (n, len(b['palette']))
        frames = b.get('frames')
        if frames is None:
            N, T, B = rbm_obj.compute_frames(xyz, uv, faces)
            frames = {'N': N, 'T': T, 'B': B}
        out += _block_bytes(t, b0, b.get('header'), b['textures'], xyz, uv, faces, _weights_u8(b['weights']),
                            b['local'], b['palette'], frames, order)
    return bytes(out)


def build(template_rbm, textures, xyz, uv, faces, weights, local, palette):
    """One block (the original API)."""
    return build_blocks(template_rbm, [dict(textures=textures, xyz=xyz, uv=uv, faces=faces, weights=weights,
                                            local=local, palette=palette)])


def split(xyz, uv, faces, weights, bones, max_bones=MAX_BONES, max_verts=MAX_VERTS):
    """Cut a whole skinned mesh into blocks the game accepts (<= max_bones bones and <= max_verts vertices each).
    bones (n,4) = SKELETON bone ids, weights (n,4). Triangles are sorted by their main bone (a body part stays
    together), then each one goes to the first block that can take it. Vertices on a seam are duplicated; their
    normal/tangent frames are computed on the WHOLE mesh first, so no shading seam shows.
    Returns dicts for build_blocks (add 'textures', optionally 'header')."""
    xyz, uv = np.asarray(xyz, float), np.asarray(uv, float)
    faces, weights, bones = np.asarray(faces, int), np.asarray(weights, float), np.asarray(bones, int)
    N, T, B = rbm_obj.compute_frames(xyz, uv, faces)
    used, main = [], []
    for f in faces:
        acc = {}
        for v in f:
            for k in range(4):
                if weights[v, k] > 0:
                    acc[int(bones[v, k])] = acc.get(int(bones[v, k]), 0.0) + weights[v, k]
        used.append(frozenset(acc))
        main.append(max(acc, key=acc.get) if acc else 0)
    groups = []                                                           # [bone set, triangle list, vertex set]
    for fi in sorted(range(len(faces)), key=lambda i: main[i]):
        u, fv = used[fi], set(faces[fi].tolist())
        if len(u) > max_bones:
            raise ValueError(f'triangle {fi} uses {len(u)} bones')
        for g in groups:
            if len(g[0] | u) <= max_bones and len(g[2] | fv) <= max_verts:
                break
        else:
            g = [frozenset(), [], set()]
            groups.append(g)
        g[0] = g[0] | u
        g[1].append(fi)
        g[2] |= fv
    out = []
    for bone_set, tris, vset in groups:
        palette = sorted(bone_set)
        verts = sorted(vset)
        remap = {v: i for i, v in enumerate(verts)}
        local = np.zeros((len(verts), 4), int)
        w = np.zeros((len(verts), 4))
        for i, v in enumerate(verts):
            for k in range(4):
                if weights[v, k] > 0:
                    local[i, k] = palette.index(int(bones[v, k]))
                    w[i, k] = weights[v, k]
        out.append(dict(xyz=xyz[verts], uv=uv[verts], faces=np.array([[remap[v] for v in faces[fi]] for fi in tris]),
                        weights=w, local=local, palette=palette,
                        frames={'N': N[verts], 'T': T[verts], 'B': B[verts]}))
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        d = open(sys.argv[2], 'rb').read()
        for k, (b0, vs, nv, ss, bs, fs, nf, end) in enumerate(blocks(d)):
            print(f'block {k}: {nv} vertices, {nf // 3} triangles, ends at {end} of {len(d)}')
