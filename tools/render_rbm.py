"""Render a skinned .rbm model (bind pose) to a PNG with its diffuse texture, for web pages and menus.

Reads every block (vertices xyz, UVs from the second stream at bytes 12-19, u16 triangle list) and rasterises
it with a z-buffer, per-pixel texture lookup and smooth Lambert lighting (numpy).
usage: python render_rbm.py model.rbm texture.(dds|png) out.png [options]
  --size N          output size in pixels (square, default 256)
  --yaw DEG         turn around the vertical axis (default -35)
  --pitch DEG       tilt (default 12)
  --mirror          flip left/right
  --crop x0 y0 x1 y1  keep a part of the frame, as fractions of the full-body render (0..1)
  --background RRGGBB  opaque background colour (default transparent)
  --pose SKELETON BAN FRAME  skin the model with a frame of a Havok animation (tools/havok_spline.py)
  --normal NRM      per-pixel lighting with a tangent-space normal map (R = +u tangent, G = +v, B = normal;
                    --normal-flip-green for the other green convention)
  --block-textures DIR  give each block the diffuse texture it names, read from DIR (the given texture is the
                        fallback); e.g. a duck's body block and its feather block
"""
import math, struct, sys
import numpy as np
from PIL import Image


GENERAL_BLOCK = 0xA7583B2B     # RenderBlockGeneral (static models such as decoys); the others are skinned blocks


def read_blocks(path):
    d = open(path, 'rb').read()
    p = 4 + 5 + 12 + 24
    nb = struct.unpack_from('<I', d, p)[0]; p += 4
    blocks = []
    for _ in range(nb):
        general = struct.unpack_from('<I', d, p)[0] == GENERAL_BLOCK
        p += 4 + (45 if general else 29)
        tex = []
        for _ in range(8):
            ln = struct.unpack_from('<I', d, p)[0]; tex.append(d[p + 4:p + 4 + ln].decode('latin-1')); p += 4 + ln
        p += 4
        nv = struct.unpack_from('<I', d, p)[0]; p += 4
        if general:   # static model (decoys): one 40-byte stream, xyz then uv; no bones
            xyz = np.array([struct.unpack_from('<3f', d, p + i * 40) for i in range(nv)])
            uv = np.array([struct.unpack_from('<2f', d, p + i * 40 + 12) for i in range(nv)])
            p += nv * 40
            nf = struct.unpack_from('<I', d, p)[0]; p += 4
            faces = np.array(struct.unpack_from(f'<{nf}H', d, p)).reshape(-1, 3); p += 2 * nf
            if struct.unpack_from('<I', d, p)[0] == 0x89ABCDEF:
                p += 4
            blocks.append((tex, xyz, uv, faces, None, None, []))
            continue
        xyz = np.array([struct.unpack_from('<3f', d, p + i * 20) for i in range(nv)])
        weights = np.array([list(d[p + i * 20 + 12:p + i * 20 + 16]) for i in range(nv)], dtype=np.float64) / 255.0
        local = np.array([list(d[p + i * 20 + 16:p + i * 20 + 20]) for i in range(nv)], dtype=np.int64)
        p += nv * 20
        n2 = struct.unpack_from('<I', d, p)[0]; p += 4
        uv = np.array([struct.unpack_from('<2f', d, p + i * 20 + 12) for i in range(n2)])
        p += n2 * 20
        nbt = struct.unpack_from('<I', d, p)[0]; p += 4
        palette = []
        for _ in range(nbt):
            nbones = struct.unpack_from('<I', d, p + 8)[0]
            palette = list(struct.unpack_from(f'<{nbones}h', d, p + 12)); p += 12 + 2 * nbones
        nf = struct.unpack_from('<I', d, p)[0]; p += 4
        faces = np.array(struct.unpack_from(f'<{nf}H', d, p)).reshape(-1, 3); p += 2 * nf
        if struct.unpack_from('<I', d, p)[0] == 0x89ABCDEF:
            p += 4
        blocks.append((tex, xyz, uv, faces, weights, local, palette))
    return blocks


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_matrices(parents, local):
    """local: per bone (t, q, s) -> 4x4 world matrices."""
    out = []
    for i, (t, q, s) in enumerate(local):
        m = np.eye(4)
        m[:3, :3] = quat_matrix(q) * np.array(s)
        m[:3, 3] = t
        out.append(m if parents[i] < 0 else out[parents[i]] @ m)
    return out


def pose_blocks(blocks, skeleton, ban, frame):
    """Skin the blocks with frame `frame` of animation `ban` (tracks = skeleton bones)."""
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from rig_match import parse_skeleton
    import havok_spline
    names, parents, ref = parse_skeleton(skeleton)
    bind = world_matrices(parents, [(t, q, s) for t, q, s in ref])
    anim = havok_spline.decode(ban)
    f = anim.frames[min(frame, len(anim.frames) - 1)]
    by_bone = list(ref)
    for track, values in enumerate(f):
        name = anim.track_names[track] if track < len(anim.track_names) else None
        bone = names.index(name) if name in names else (anim.track_to_bone[track] if anim.track_to_bone else track)
        by_bone[bone] = values
    posed = world_matrices(parents, by_bone)
    skin = [p @ np.linalg.inv(b) for p, b in zip(posed, bind)]
    out = []
    for tex, xyz, uv, faces, weights, local, palette in blocks:
        hom = np.c_[xyz, np.ones(len(xyz))]
        res = np.zeros_like(xyz)
        total = np.zeros(len(xyz))
        for k in range(4):
            bones = np.array([palette[i] if i < len(palette) and palette[i] >= 0 else 0 for i in local[:, k]])
            mats = np.stack([skin[b] for b in bones])
            res += weights[:, k:k + 1] * np.einsum('nij,nj->ni', mats, hom)[:, :3]
            total += weights[:, k]
        res[total == 0] = xyz[total == 0]
        res[total > 0] /= total[total > 0, None]
        out.append((tex, res, uv, faces, weights, local, palette))
    return out


def opt(name, n=1, default=None, cast=float):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    vals = [cast(v) for v in sys.argv[i + 1:i + 1 + n]]
    return vals if n > 1 else vals[0]


def main():
    model, texture, out = sys.argv[1:4]
    size = opt('--size', default=256, cast=int)
    yaw, pitch = math.radians(opt('--yaw', default=-35)), math.radians(opt('--pitch', default=12))
    crop = opt('--crop', 4, [0, 0, 1, 1])
    bg = opt('--background', cast=str)
    tex = np.asarray(Image.open(texture).convert('RGB'), dtype=np.float32)
    th, tw = tex.shape[:2]
    rot_y = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
    rot_x = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    R = rot_x @ rot_y
    raw_blocks = read_blocks(model)
    if '--pose' in sys.argv:
        i = sys.argv.index('--pose')
        raw_blocks = pose_blocks(raw_blocks, sys.argv[i + 1], sys.argv[i + 2], int(sys.argv[i + 3]))
    blocks = [(b[0], b[1] @ R.T, b[2], b[3]) for b in raw_blocks]
    allp = np.concatenate([b[1] for b in blocks])
    lo, hi = allp.min(0), allp.max(0)
    # full-body frame, then the crop window inside it, rendered at 3x for anti-aliasing
    span = max(hi[0] - lo[0], hi[1] - lo[1]) / 0.9
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    fx0, fy0 = cx - span / 2 + crop[0] * span, cy + span / 2 - crop[1] * span
    cw, ch = (crop[2] - crop[0]) * span, (crop[3] - crop[1]) * span
    W = size * 3
    H = int(round(W * ch / cw))
    sc = W / cw
    zbuf = np.full((H, W), np.inf)
    rgb = np.zeros((H, W, 3), np.float32)
    light = np.array([0.45, 0.75, -0.5]); light /= np.linalg.norm(light)
    tex_dir = opt('--block-textures', cast=str)
    nmap = None
    if opt('--normal', cast=str):
        nmap = np.asarray(Image.open(opt('--normal', cast=str)).convert('RGB'), dtype=np.float32) / 127.5 - 1
        if '--normal-flip-green' in sys.argv:
            nmap[..., 1] *= -1
        nh, nw = nmap.shape[:2]
    cache = {}
    for names, P, uv, faces in blocks:
        if tex_dir:   # each block with the diffuse texture it names (first texture slot), else the given one
            import os
            path = os.path.join(tex_dir, names[0]) if names else ''
            if path not in cache:
                cache[path] = (np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
                               if os.path.exists(path) else np.asarray(Image.open(texture).convert('RGB'), dtype=np.float32))
            tex = cache[path]
            th, tw = tex.shape[:2]
        # smooth vertex normals
        n = np.zeros_like(P)
        fn = np.cross(P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]])
        for k in range(3):
            np.add.at(n, faces[:, k], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        shade = 0.35 + 0.75 * np.abs(n @ light)
        if nmap is not None:
            sys.path.insert(0, __import__('os').path.dirname(__file__))
            import rbm_obj
            FN, FT, FB = rbm_obj.compute_frames(P, uv, faces)
        X = (P[:, 0] - fx0) * sc
        Y = (fy0 - P[:, 1]) * sc
        Z = P[:, 2]
        for a, b, c in faces:
            xs, ys = X[[a, b, c]], Y[[a, b, c]]
            x0, x1 = max(int(xs.min()), 0), min(int(xs.max()) + 1, W)
            y0, y1 = max(int(ys.min()), 0), min(int(ys.max()) + 1, H)
            if x0 >= x1 or y0 >= y1:
                continue
            det = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(det) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / det
            l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / det
            l2 = 1 - l0 - l1
            inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            if not inside.any():
                continue
            z = l0 * Z[a] + l1 * Z[b] + l2 * Z[c]
            sub = zbuf[y0:y1, x0:x1]
            win = inside & (z < sub)
            if not win.any():
                continue
            u = (l0 * uv[a, 0] + l1 * uv[b, 0] + l2 * uv[c, 0]) % 1
            v = (l0 * uv[a, 1] + l1 * uv[b, 1] + l2 * uv[c, 1]) % 1
            col = tex[(v * (th - 1)).astype(int), (u * (tw - 1)).astype(int)]
            s = l0 * shade[a] + l1 * shade[b] + l2 * shade[c]
            if nmap is not None:
                L = (l0[..., None], l1[..., None], l2[..., None])
                nn = sum(w * FN[i] for w, i in zip(L, (a, b, c)))
                tt = sum(w * FT[i] for w, i in zip(L, (a, b, c)))
                bb = sum(w * FB[i] for w, i in zip(L, (a, b, c)))
                tn = nmap[(v * (nh - 1)).astype(int), (u * (nw - 1)).astype(int)]
                pn = tt * tn[..., 0:1] + bb * tn[..., 1:2] + nn * tn[..., 2:3]
                pn /= np.linalg.norm(pn, axis=-1, keepdims=True) + 1e-9
                s = 0.30 + 0.80 * np.abs(pn @ light)
            sub[win] = z[win]
            rgb[y0:y1, x0:x1][win] = np.clip(col[win] * s[win, None], 0, 255)
    alpha = np.isfinite(zbuf).astype(np.float32) * 255
    img = Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), 'RGBA')
    if '--mirror' in sys.argv:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.resize((size, int(round(size * ch / cw))), Image.LANCZOS)
    if bg:
        base = Image.new('RGBA', img.size, tuple(int(bg[i:i + 2], 16) for i in (0, 2, 4)) + (255,))
        img = Image.alpha_composite(base, img)
    img.save(out)
    print(f'{out}: {img.size[0]}x{img.size[1]}, {sum(len(b[3]) for b in blocks)} triangles')


if __name__ == '__main__':
    main()
