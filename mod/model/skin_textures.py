"""Skin textures of the final alligator model (build_model.py UV layout): a height field of the scales painted in
real-world units, turned into a tangent-space normal map, a diffuse per coat and a material map.

Regions (u = along the body, v = around it; see build_model.py):
- back of the neck/trunk: rectangular plates (osteoderms) in transverse rows, on the same rows and periods as the
  geometry's scutes (build_model.SCUTE_ROWS / back_relief), keeled, separated by grooves;
- flanks, neck sides, legs: small domed round scales (jittered-grid Voronoi);
- belly and under the jaw: rectangular scales in staggered transverse rows;
- tail: rings of rectangular scales all around, the crest plates on top;
- skull: rugged (small lumps and pits), the snout with sensory pits.
Distances are in metres of the model (the "metric" coordinates X = along the body, Y = arc length around it), so the
scales keep their size whatever the UV stretch.
Normal map: R = +u tangent, G = +v (build_model frames: T = dP/du, B = dP/dv), B = normal; --flip-green for the other
convention. Written as PNG previews + DXT1 .dds (2048 x 2048, like the game's animal maps).

usage: python skin_textures.py [out_dir] [--size N] [--flip-green]
"""
import math, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, HERE)
import dds_dxt5
import build_model as BMD

rng = np.random.default_rng(56)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def ellipse_perimeter(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def voronoi(X, Y, cell, jitter=0.8):
    """Distance to the nearest and second nearest jittered grid point (cell size `cell`), and the cell id."""
    x0, x1, y0, y1 = X.min() - cell, X.max() + cell, Y.min() - cell, Y.max() + cell
    gx, gy = np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell))
    pts = np.column_stack([gx.ravel(), gy.ravel()]) + (rng.random((gx.size, 2)) - 0.5) * cell * jitter
    tree = cKDTree(pts)
    d, idx = tree.query(np.column_stack([X.ravel(), Y.ravel()]), k=2)
    return d[:, 0].reshape(X.shape), d[:, 1].reshape(X.shape), idx[:, 0].reshape(X.shape)


def domed_scales(X, Y, cell, groove=0.18):
    d1, d2, idx = voronoi(X, Y, cell)
    edge = d2 - d1                                     # 0 on the border between two scales
    h = smoothstep(0, groove * cell, edge) * (1 - 0.5 * (d1 / cell) ** 2)
    tone = rng.random(idx.max() + 1)[idx]
    return h, tone


def rect_scales(X, Y, px, py, stagger=0.5, groove=0.12):
    """Rectangles px (along X) by py (along Y), every other row shifted by stagger * py."""
    row = np.floor(X / px)
    fy = (Y / py + stagger * (row % 2)) % 1.0
    fx = (X / px) % 1.0
    ex = np.minimum(fx, 1 - fx) * px
    ey = np.minimum(fy, 1 - fy) * py
    e = np.minimum(ex, ey)
    h = smoothstep(0, groove * min(px, py), e) * (0.85 + 0.15 * np.sin(math.pi * fx))
    col = np.floor(Y / py + stagger * (row % 2))
    tone = (np.sin(row * 12.9898 + col * 78.233) * 43758.5453) % 1.0
    return h, tone


def bake(mesh, parts, S):
    """Rasterise the faces of the named parts in UV space: per pixel 3D position (rest pose) and part index."""
    V, UV, F = np.array(mesh.v), np.array(mesh.uv), np.array(mesh.f)
    pos = np.zeros((S, S, 3), np.float32)
    part = np.full((S, S), -1, np.int8)
    for name, f0, f1 in mesh.ranges:
        if name not in parts:
            continue
        pid = parts.index(name)
        for a, b, c in F[f0:f1]:
            (u0, v0), (u1, v1), (u2, v2) = UV[a] * (S - 1), UV[b] * (S - 1), UV[c] * (S - 1)
            x0, x1 = int(max(min(u0, u1, u2), 0)), int(min(max(u0, u1, u2), S - 1)) + 1
            y0, y1 = int(max(min(v0, v1, v2), 0)), int(min(max(v0, v1, v2), S - 1)) + 1
            det = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
            if x0 >= x1 or y0 >= y1 or abs(det) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            l0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) / det
            l1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) / det
            l2 = 1 - l0 - l1
            inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not inside.any():
                continue
            P = l0[..., None] * V[a] + l1[..., None] * V[b] + l2[..., None] * V[c]
            pos[y0:y1, x0:x1][inside] = P[inside]
            part[y0:y1, x0:x1][inside] = pid
    return pos, part


def points3d(lo, hi, spacing, jitter=0.9):
    g = [np.arange(lo[k] - spacing, hi[k] + spacing, spacing) for k in range(3)]
    gx, gy, gz = np.meshgrid(*g, indexing='ij')
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    return pts + (rng.random(pts.shape) - 0.5) * spacing * jitter


def head_details(S):
    """Head skin baked from the 3D surface: tubercles, sensory pits (ISOs), lip scales, throat scales, nostrils,
    wrinkles around the eyes. Returns height, colour classes and the mask of the head pixels."""
    mesh = BMD.build(BMD.SKELETON)
    names = ['skull', 'jaw', 'lid']
    pos, part = bake(mesh, names, S)
    mask = part >= 0
    P = pos[mask]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    ym = np.interp(z, [r[0] for r in BMD.HEAD], [r[4] for r in BMD.HEAD])
    D = np.interp(z, [r[0] for r in BMD.HEAD], [r[3] for r in BMD.HEAD])
    W = np.interp(z, [r[0] for r in BMD.HEAD], [r[1] for r in BMD.HEAD])
    dy = y - ym
    lo, hi = P.min(0), P.max(0)
    h = np.zeros(len(P), np.float32)
    cls = np.zeros(len(P), np.int8)              # 0 skin, 1 lip, 2 throat, 3 pit, 4 nostril
    # tubercles everywhere (bigger on the skull table and the neck side of the head)
    tree = cKDTree(points3d(lo, hi, 0.0042))
    d, _ = tree.query(P, k=2)
    edge = d[:, 1] - d[:, 0]
    h += 0.55 * smoothstep(0.0, 0.0011, edge) * (1 - (d[:, 0] / 0.0042) ** 2).clip(0, 1)
    # sensory pits (ISOs): dense dark dots on the jaws' sides and the snout
    tree = cKDTree(points3d(lo, hi, 0.0050))
    d, _ = tree.query(P, k=1)
    iso_zone = (z < -0.40) & (np.abs(dy) < 0.030)
    pit = iso_zone & (d < 0.0008)
    h[pit] -= 0.7
    cls[pit] = 3
    # lip scales: a band of small squares along both jaw edges
    lip = np.abs(dy) < 0.0055
    fz = (z / 0.0055) % 1.0
    fy = (np.abs(dy) / 0.0055) % 1.0
    sq = smoothstep(0.0, 0.18, np.minimum(fz, 1 - fz)) * smoothstep(0.0, 0.18, np.minimum(fy, 1 - fy))
    h[lip] = 0.35 + 0.45 * sq[lip]
    cls[lip & (cls != 3)] = 1
    # throat (under the jaw): rows of rectangular scales
    throat = (part[mask] == 1) & (dy < -0.55 * D)
    fz = (z / 0.0065) % 1.0
    fx = (x / 0.0072 + 0.5 * (np.floor(z / 0.0065) % 2)) % 1.0
    rs = smoothstep(0.0, 0.12, np.minimum(fz, 1 - fz)) * smoothstep(0.0, 0.12, np.minimum(fx, 1 - fx))
    h[throat] = 0.25 + 0.5 * rs[throat]
    cls[throat] = 2
    # nostrils: two slits on the mound
    for side in (-1, 1):
        q = ((x - side * 0.0085) / 0.0024) ** 2 + ((z + 0.5745) / 0.0052) ** 2
        nost = (q < 1) & (dy > 0)
        h[nost] -= 1.2 * (1 - q[nost])
        cls[nost] = 4
    # wrinkles around the eyes and on the lids
    for e in ('LeftEye', 'RightEye'):
        names_, parents_, wpos, _ = BMD.skeleton_world.world(BMD.SKELETON)
        c = wpos[names_.index(e)]
        dd = np.linalg.norm(P - c, axis=1)
        ring = (dd > 0.0085) & (dd < 0.022)
        h[ring] += 0.22 * np.sin(2 * math.pi * dd[ring] / 0.0026) * (1 - (dd[ring] - 0.0085) / 0.0135)
    H = np.zeros((S, S), np.float32)
    C = np.zeros((S, S), np.int8)
    H[mask] = h
    C[mask] = cls
    return H, C, mask


def build(S=2048, flip_green=False):
    v_img, u_img = np.mgrid[0:S, 0:S].astype(np.float32) / (S - 1)
    Z = BMD.U0 + u_img * (BMD.U1 - BMD.U0)                       # metres along the body
    zcol = Z[0]
    # per column: half width / height of the body or the head, to get the arc length around
    w = np.array([BMD.interp(BMD.BODY, z, 1) if z > BMD.HEAD_BACK else BMD.interp(BMD.HEAD, z, 1) for z in zcol])
    h = np.array([BMD.interp(BMD.BODY, z, 2) if z > BMD.HEAD_BACK else
                  (BMD.interp(BMD.HEAD, z, 2) + BMD.interp(BMD.HEAD, z, 3)) / 2 for z in zcol])
    perim = np.array([ellipse_perimeter(a, b) for a, b in zip(w, h)])
    A = v_img * 2 * math.pi / 0.7                                # ring angle (v < 0.7)
    Ymetric = v_img / 0.7 * perim[None, :]                       # arc length around the body
    Ytop = (v_img - 0.175) / 0.7 * perim[None, :]                # arc length from the back's midline
    Ybelly = (v_img - 0.525) / 0.7 * perim[None, :]              # arc length from the belly's midline
    Xm = Z

    H = np.zeros((S, S), np.float32)
    tone = np.zeros((S, S), np.float32)
    region = np.zeros((S, S), np.int8)                           # 0 flank, 1 back plates, 2 belly, 3 tail, 4 head, 5 legs
    body = v_img < 0.7
    s_ang = np.sin(A)
    c_ang = np.cos(A)

    # flanks everywhere first (domed round scales, ~9 mm)
    fh, ft = domed_scales(Xm, Ymetric, 0.009)
    H[:] = fh * 0.6
    tone[:] = ft

    # belly: rectangular scales (angles 200-340 degrees)
    belly = body & (s_ang < -0.34)
    bh, bt = rect_scales(Xm, Ybelly + 0.007, 0.010, 0.014, stagger=0.0, groove=0.15)
    blend = smoothstep(-0.34, -0.55, s_ang) * body
    H = H * (1 - blend) + bh * 0.45 * blend
    tone = tone * (1 - blend) + bt * blend
    region[belly] = 2

    # back plates on the neck/trunk, on the geometry's rows
    trunk = (Z >= -0.335) & (Z < BMD.TAIL_START) & body & (s_ang > 0.25)
    p_top = 2.7
    xn = np.sign(c_ang) * np.abs(c_ang) ** (2 / p_top)
    nuchal = Z < -0.28
    period = np.where(nuchal, 0.030, 0.034)
    jit = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 6)
    jit = (jit - jit.mean()) / (jit.std() + 1e-6)
    t = ((Z + 0.335) / period + 0.06 * jit) % 1.0
    rows = np.array(BMD.SCUTE_ROWS)
    bounds = np.concatenate([[-1.0], (rows[1:] + rows[:-1]) / 2, [1.0]])
    xj = xn + 0.012 * jit
    k = np.clip(np.searchsorted(bounds, xj) - 1, 0, len(rows) - 1)
    lo, hi = bounds[k], bounds[k + 1]
    fx = np.minimum(xj - lo, hi - xj) / np.maximum(hi - lo, 1e-6)            # 0 at the border, 0.5 in the middle
    ez = np.minimum(t, 1 - t)
    plate = smoothstep(0.02, 0.10, ez) * smoothstep(0.02, 0.12, fx)
    keel = np.clip(1 - np.abs(xn - rows[k]) / 0.025, 0, 1) * smoothstep(0.05, 0.25, ez)
    inside = smoothstep(0.74, 0.62, np.abs(xn))                                # outer edge of the shield
    pb = (0.65 * plate * (0.85 + 0.15 * jit) + 0.55 * keel) * inside
    H = np.where(trunk, H * (1 - inside) + pb, H)
    tone = np.where(trunk, (np.sin(k * 7.1 + np.floor((Z + 0.335) / period) * 3.3) * 43758.5) % 1.0, tone)
    region[trunk & (np.abs(xn) < 0.68)] = 1

    # tail: rings of rectangular scales all around (band length shrinking toward the tip)
    tail = (Z >= BMD.TAIL_START) & body
    uu = np.clip((Z - BMD.TAIL_START) / (BMD.TIP - BMD.TAIL_START), 0, 1)
    band = 0.030 - 0.016 * uu
    # band index from the integral of 1 / band along z (bands get shorter smoothly)
    dz = (BMD.U1 - BMD.U0) / (S - 1)
    inv = np.where(zcol >= BMD.TAIL_START, 1.0 / (0.030 - 0.016 * np.clip((zcol - BMD.TAIL_START) / (BMD.TIP - BMD.TAIL_START), 0, 1)), 0)
    bandpos = np.cumsum(inv) * dz
    TX = np.broadcast_to(bandpos[None, :], (S, S))
    fxb = TX % 1.0
    ty_cell = 0.018
    fyb = (Ytop / ty_cell + 0.5 * (np.floor(TX) % 2)) % 1.0
    eb = np.minimum(np.minimum(fxb, 1 - fxb) * band, np.minimum(fyb, 1 - fyb) * ty_cell)
    th = smoothstep(0.0, 0.0022, eb)
    crest_zone = smoothstep(0.80, 0.95, s_ang)
    tail_h = th * (0.7 + 0.3 * crest_zone)
    tailblend = smoothstep(BMD.TAIL_START - 0.02, BMD.TAIL_START + 0.02, Z) * body
    H = H * (1 - tailblend) + tail_h * tailblend
    tone = np.where(tail, (np.sin(np.floor(TX) * 9.7 + np.floor(Ytop / ty_cell) * 4.1) * 43758.5) % 1.0, tone)
    region[tail] = 3

    # head: rugged skull, small scales under the jaw, sensory pits on the snout
    head = (Z < BMD.HEAD_BACK + 0.01) & body
    lumps = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 3.0)
    lumps = (lumps - lumps.mean()) / (lumps.std() + 1e-6)
    pits = (rng.random((S, S)) > 0.9975).astype(np.float32)
    pits = ndimage.gaussian_filter(pits, 1.2) * 40
    rh, _ = domed_scales(Xm, Ymetric, 0.006)
    skull_h = 0.5 + 0.18 * lumps - 0.6 * pits * (Z < -0.47) + 0.15 * rh
    jaw_h = rh * 0.5
    hb = smoothstep(BMD.HEAD_BACK + 0.01, BMD.HEAD_BACK - 0.01, Z) * body
    head_surface = np.where(v_img < 0.35, skull_h, jaw_h)
    H = H * (1 - hb) + head_surface * hb
    region[head] = 4
    hH, hC, hmask = head_details(S)
    H = np.where(hmask, hH, H)
    region[hmask] = 4

    # legs, palms and digits (v >= 0.75): domed scales, bigger on the outside
    legs = v_img >= 0.75
    lh, lt = domed_scales(u_img * 0.75, v_img * 1.0, 0.0065)
    H = np.where(legs, lh * 0.6, H)
    tone = np.where(legs, lt, tone)
    region[legs] = 5

    # flat patches (eye, mouth, teeth/claws) and the strip v 0.70-0.75
    strip = (v_img >= 0.70) & (v_img < 0.75)
    H = np.where(strip, 0.3, H)

    # ------------------------------------------------------------------- normal map (metres -> slope)
    Hm = H * 0.0022                                              # height in metres (scale relief ~2 mm)
    dX = np.gradient(Hm, axis=1) / ((BMD.U1 - BMD.U0) / (S - 1))
    dYdv = perim[None, :] / 0.7 / (S - 1)
    dY = np.gradient(Hm, axis=0) / np.maximum(dYdv, 1e-6)
    dY = np.where(legs, np.gradient(Hm, axis=0) / (1.0 / (S - 1)), dY)
    dX = np.where(legs, np.gradient(Hm, axis=1) / (0.75 / (S - 1)), dX)
    nx, ny, nz = -dX, -dY, np.ones_like(dX)
    if flip_green:
        ny = -ny
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.dstack([nx / ln, ny / ln, nz / ln])
    nrm_img = np.clip((nrm + 1) * 127.5, 0, 255).astype(np.uint8)

    # cavity (grooves darker), used by the diffuse
    cavity = np.clip(H - ndimage.gaussian_filter(H, 3), -0.5, 0.5)
    return dict(H=H, tone=tone, region=region, cavity=cavity, nrm=nrm_img, v=v_img, u=u_img, s=s_ang, Z=Z, body=body,
                head_class=hC, head_mask=hmask)


COATS = {   # back, flank, belly, groove, tone variation
    'common': dict(back=(44, 47, 40), flank=(52, 55, 46), belly=(196, 188, 150), groove=(14, 15, 13), var=0.18,
                   eye=(190, 150, 50), lip=(120, 110, 78)),
    'piebald': dict(back=(44, 47, 40), flank=(52, 55, 46), belly=(196, 188, 150), groove=(14, 15, 13), var=0.18,
                    eye=(190, 150, 50), lip=(150, 130, 80), patches=(214, 206, 176)),
    'melanistic': dict(back=(20, 20, 20), flank=(24, 24, 23), belly=(46, 45, 42), groove=(5, 5, 5), var=0.10,
                       eye=(150, 110, 30), lip=(40, 38, 34)),
    'leucistic': dict(back=(222, 224, 218), flank=(228, 229, 224), belly=(238, 236, 228), groove=(160, 164, 162),
                      var=0.06, eye=(70, 110, 190), lip=(230, 220, 214)),
    'albino': dict(back=(232, 218, 180), flank=(236, 224, 192), belly=(244, 234, 212), groove=(190, 158, 128),
                   var=0.06, eye=(222, 70, 90), lip=(236, 200, 190)),
}


def diffuse(f, back, flank, belly, groove, var, eye, lip, patches=None):
    S = f['H'].shape[0]
    s, v, u, region = f['s'], f['v'], f['u'], f['region']
    back, flank, belly, groove = (np.array(c, np.float32) for c in (back, flank, belly, groove))
    belly_w = (smoothstep(-0.82, -0.97, s) * f['body'])[..., None]
    low_flank = (smoothstep(-0.1, -0.6, s) * f['body'])[..., None] * 0.35
    top_w = smoothstep(0.2, 0.7, s)[..., None]
    base = flank[None, None] * (1 - top_w) + back[None, None] * top_w
    base = base * (1 - low_flank) + (base * 0.6 + belly[None, None] * 0.4) * low_flank
    base = base * (1 - belly_w) + belly[None, None] * belly_w
    # tail: dark cross bands (adults keep faint ones)
    tail = (region == 3)[..., None]
    bands = (np.sin(f['Z'] * 2 * math.pi / 0.075) > 0.55)[..., None] & (belly_w < 0.5)
    base = np.where(tail & bands, base * 0.75, base)
    big = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 40)
    big = (big - big.mean()) / (big.std() + 1e-6)
    img = base * (1 + var * (f['tone'][..., None] - 0.5) * 2 * 0.5 + 0.06 * big[..., None])
    cav = f['cavity'][..., None]
    img = img + (groove[None, None] - img) * np.clip(-cav * 2.2, 0, 1)          # grooves
    img = img * (1 + np.clip(cav, 0, 1) * 0.35)                                  # plate tops catch light
    # head: lips lighter, throat cream, sensory pits and nostrils dark
    hc = f['head_class']
    hm = f['head_mask']
    lipc = np.array(lip, np.float32)
    img = np.where((hm & (hc == 1))[..., None], img * 0.6 + lipc[None, None] * 0.4, img)
    img = np.where((hm & (hc == 2))[..., None], img * 0.3 + belly[None, None] * 0.7, img)
    img = np.where((hm & (hc == 3))[..., None], img * 0.45, img)
    img = np.where((hm & (hc == 4))[..., None], img * 0.15, img)
    if patches is not None:
        nz = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 45)
        m = ndimage.gaussian_filter((nz > np.quantile(nz, 0.70)).astype(np.float32), 3)[..., None] * (1 - belly_w)
        img = img * (1 - m) + np.array(patches, np.float32)[None, None] * (0.85 + 0.3 * f['tone'][..., None] * 0.5) * m
    # patches of the UV strip: eye, mouth, teeth/claws
    for (pu, pv), col, r in ((BMD.UV_EYE, eye, 14), (BMD.UV_MOUTH, (112, 78, 72), 14), (BMD.UV_IVORY, (226, 216, 186), 14)):
        cx, cy = int(pu * (S - 1)), int(pv * (S - 1))
        img[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r] = np.array(col, np.float32)
    ex, ey = int(BMD.UV_EYE[0] * (S - 1)), int(BMD.UV_EYE[1] * (S - 1))
    img[ey - r:ey + r, max(ex - 2, 0):ex + 2] = 10                                # slit pupil
    # iris disc (eyeball UV patch): radial streaks, darker rim, vertical slit pupil
    cx, cy = BMD.UV_IRIS[0] * (S - 1), BMD.UV_IRIS[1] * (S - 1)
    R = BMD.IRIS_R * (S - 1)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy) / R
    ang = np.arctan2(dy, dx)
    disc = rr <= 1.08
    iris = np.array(eye, np.float32)[None] * (0.75 + 0.25 * np.sin(ang * 23)[..., None] * 0.5 + 0.25 * (1 - rr)[..., None])
    iris = np.where((rr > 0.82)[..., None], iris * 0.45, iris)
    pupil = (np.abs(dx) < R * (0.10 + 0.06 * (1 - np.abs(dy) / R))) & (np.abs(dy) < R * 0.78)
    iris = np.where(pupil[..., None], np.full_like(iris, 6), iris)
    img = np.where(disc[..., None], iris, img)
    # claws: dark horn, lighter at the tip
    cxc, cyc = int(BMD.UV_CLAW[0] * (S - 1)), int(BMD.UV_CLAW[1] * (S - 1))
    img[max(cyc - 14, 0):cyc + 14, cxc - 14:cxc + 14] = np.array((58, 52, 44), np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def dds_rgb(img):
    return dds_dxt5.encode_dxt1(Image.fromarray(img).convert('RGB'))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    out = args[0] if args else os.path.join(HERE, 'build', 'textures')
    S = int(sys.argv[sys.argv.index('--size') + 1]) if '--size' in sys.argv else 2048
    os.makedirs(out, exist_ok=True)
    f = build(S, flip_green='--flip-green' in sys.argv)
    Image.fromarray(f['nrm']).save(os.path.join(out, 'alligator_nrm.png'))
    for name, kw in COATS.items():
        img = diffuse(f, **kw)
        Image.fromarray(img).save(os.path.join(out, f'alligator_{name}.png'))
    mpm = np.zeros((S, S, 3), np.uint8)
    mpm[..., 1] = 2
    mpm[..., 2] = np.where(f['region'] == 2, 25, 45).astype(np.uint8)      # slightly glossier back than belly
    Image.fromarray(mpm).save(os.path.join(out, 'alligator_mpm.png'))
    print('wrote PNG previews to', out, '(dds: written by the installer)')
