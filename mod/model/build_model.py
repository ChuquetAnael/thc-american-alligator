"""Final alligator model, built by script and skinned to the alligator skeleton (../skeleton/alligator_reference.skeleton).

Owner's choices (2026-11-25, MODEL_PLAN.md): belly-low silhouette, ~20k triangles, 6 rows of raised dorsal scutes
(osteoderms) + the double crest on the tail, upper teeth visible with the mouth closed, medium build.

Parts (each one a closed or capped shell; parts overlap instead of being welded, as game models do):
- body: neck -> trunk -> tail tip, rings with more points on the back (the scutes need them); the tail is taller than
  wide; scutes = displacement of the back (6 keeled rows on the neck/trunk, then two serrated crests on the tail that
  merge into one); flat belly;
- skull and lower jaw as two shells meeting at the mouth line (each closed by a flat pink palate / tongue strip, so
  the jaw can open); broad U-shaped snout, raised eye bulges and nostrils; the lower jaw is narrower, so the upper
  teeth (cones along the skull's edge) stay visible outside it;
- eyes: small spheres in the bulges;
- legs: tubes from inside the body through the skeleton's joints (upper arm/thigh sideways, forearm/shin down),
  5 front fingers and 4 webbed hind toes with claws.
Skinning: body by "tent" weights along the spine/tail chain, skull = Head, jaw = Jaw, legs along their chain, digits
to the finger/toe bones. UV layout of ../make_textures.py: u = along the body (snout 0 -> tail tip 1), v 0-0.35 back,
0.35-0.7 belly, legs v 0.75-1 (a quarter of u each), eye (0.02, 0.725); new: mouth (0.20, 0.725), teeth and
claws (0.38, 0.725).

usage: python build_model.py [skeleton] [out.rbm] [out.obj]    python API: build(skeleton) -> Mesh
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..'))
import skeleton_world, rbm_write

SKELETON = os.path.join(HERE, '..', 'skeleton', 'alligator_reference.skeleton')
TEMPLATE = os.path.join(HERE, '..', '..', 'mandarin_model', 'mandarin_duck_female_lod1-a.rbm')
U0, U1 = -0.590, 0.975                  # z range mapped to u 0..1
UV_EYE, UV_MOUTH, UV_IVORY = (0.02, 0.725), (0.20, 0.725), (0.38, 0.725)
UV_IRIS, IRIS_R = (0.07, 0.725), 0.020            # eyeball patch: iris disc with the slit pupil
UV_CLAW = (0.45, 0.725)                            # darker horn for the claws


def u_of(z):
    return (z - U0) / (U1 - U0)


def interp(table, z, k):
    return float(np.interp(z, [r[0] for r in table], [r[k] for r in table]))


class Mesh:
    def __init__(self):
        self.v, self.uv, self.f, self.skin, self.parts = [], [], [], [], []
        self.ranges = []                                 # (part name, first face, end face)

    def add(self, verts, faces, uvs, skin, name):
        base = len(self.v)
        self.ranges.append((name, len(self.f), len(self.f) + len(faces)))
        self.v += [tuple(map(float, p)) for p in verts]
        self.uv += [tuple(map(float, t)) for t in uvs]
        self.f += [(a + base, b + base, c + base) for a, b, c in faces]
        self.skin += list(skin)
        self.parts.append((name, len(faces)))


def grid_faces(rows, cols, closed=True):
    """Quads between consecutive rings of `cols` points (ring i = indices i*cols ... i*cols+cols-1)."""
    f = []
    for i in range(rows - 1):
        for j in range(cols if closed else cols - 1):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            c, d = (i + 1) * cols + j, (i + 1) * cols + (j + 1) % cols
            f += [(a, c, b), (b, c, d)]
    return f


def fan(center_index, ring_indices, flip=False):
    f = []
    n = len(ring_indices)
    for j in range(n):
        a, b = ring_indices[j], ring_indices[(j + 1) % n]
        f.append((center_index, b, a) if not flip else (center_index, a, b))
    return f


def tent(z, knots):
    if z <= knots[0]:
        return {0: 1.0}
    if z >= knots[-1]:
        return {len(knots) - 1: 1.0}
    i = int(np.searchsorted(knots, z) - 1)
    t = (z - knots[i]) / (knots[i + 1] - knots[i])
    return {i: 1 - t, i + 1: t}


# ------------------------------------------------------------------------------------------------ body
# z, half width, half height, centre height, belly flatness exponent
BODY = [   # v3 (the owner's side views): trunk ~0.20 deep (belly 0.068), tall tail (laterally compressed), deep neck
    (-0.372, 0.070, 0.055, 0.180, 2.6), (-0.345, 0.082, 0.062, 0.181, 2.6), (-0.310, 0.090, 0.068, 0.180, 2.6),
    (-0.270, 0.098, 0.077, 0.176, 2.7), (-0.230, 0.108, 0.084, 0.172, 2.8), (-0.170, 0.126, 0.094, 0.170, 3.0),
    (-0.090, 0.140, 0.100, 0.169, 3.2), (-0.010, 0.146, 0.101, 0.169, 3.2), (0.070, 0.142, 0.099, 0.169, 3.1),
    (0.150, 0.124, 0.094, 0.168, 2.8), (0.220, 0.100, 0.088, 0.165, 2.5), (0.300, 0.080, 0.082, 0.158, 2.3),
    (0.400, 0.060, 0.074, 0.148, 2.1), (0.500, 0.046, 0.066, 0.136, 2.0), (0.600, 0.034, 0.057, 0.123, 2.0),
    (0.700, 0.025, 0.046, 0.110, 2.0), (0.800, 0.017, 0.034, 0.096, 2.0), (0.900, 0.010, 0.020, 0.082, 2.0),
    (0.960, 0.004, 0.008, 0.074, 2.0),
]
TAIL_START, CREST_MERGE, TIP = 0.215, 0.600, 0.968
SCUTE_ROWS = (-0.58, -0.40, -0.23, -0.08, 0.08, 0.23, 0.40, 0.58)   # across the back, fraction of the half width


def body_angles(n_top=24, n_rest=24):
    """Ring angles (0 = the animal's right side, pi/2 = top): 5-degree steps over the back, 10 elsewhere."""
    top = np.linspace(math.radians(30), math.radians(150), n_top, endpoint=False)
    rest_a = np.linspace(math.radians(150), math.radians(390), n_rest, endpoint=False) % (2 * math.pi)
    return np.sort(np.concatenate([top, rest_a]))


def smooth_pulse(t, edge=0.22):
    """1 in the middle of a plate, 0 at its ends (t in [0, 1))."""
    if t < edge:
        return math.sin(math.pi / 2 * t / edge) ** 2
    if t > 1 - edge:
        return math.sin(math.pi / 2 * (1 - t) / edge) ** 2
    return 1.0


def back_relief(z, xn, s):
    """Height (m) added to the back at z, xn = x / half width (-1..1), s = sin(angle) (> 0 on the back)."""
    if s < 0.2:
        return 0.0
    fade = min(1.0, (s - 0.2) / 0.25)
    h = 0.0
    if -0.335 <= z < TAIL_START:                                       # neck + trunk: 6 rows of keeled plates
        nuchal = z < -0.28
        period = 0.030 if nuchal else 0.034
        t = ((z + 0.335) / period) % 1.0
        pz = smooth_pulse(t)
        rows = (-0.30, 0.30) if nuchal else SCUTE_ROWS
        for c in rows:
            dx = abs(xn - c) / (0.15 if nuchal else 0.075)
            if dx < 1:
                plate = (1 - dx) ** 0.8
                keel = max(0.0, 1 - dx * 2.6)
                height = 0.0085 if abs(c) < 0.3 else (0.0070 if abs(c) < 0.5 else 0.0050)
                if nuchal:
                    height = 0.0110
                h = max(h, height * pz * (0.55 * plate + 0.45 * keel))
    elif z >= TAIL_START:                                              # tail: serrated crest(s)
        u = (z - TAIL_START) / (TIP - TAIL_START)
        period = 0.030 - 0.012 * u
        k = (z - TAIL_START) / period
        t = k % 1.0
        saw = (t / 0.7) if t < 0.7 else (1 - (t - 0.7) / 0.3)          # teeth leaning back
        merge = min(1.0, (z - TAIL_START) / (CREST_MERGE - TAIL_START))
        centres = (0.0,) if z >= CREST_MERGE else (-0.36 * (1 - merge) - 0.0, 0.36 * (1 - merge))
        height = 0.018 * (1 - 0.55 * u)
        for c in centres:
            dx = abs(xn - c) / 0.16
            if dx < 1:
                h = max(h, height * (0.35 + 0.65 * saw) * (1 - dx) ** 1.3)
    return h * fade


def build_body(m, chain_names, chain_z):
    angles = np.append(body_angles(), 2 * math.pi)                    # last column = first, v 0.7 (UV seam)
    n = len(angles)
    zs, z = [], BODY[0][0]
    while z < TIP:
        zs.append(z)
        z += 0.0068 if z < 0.62 else 0.0090
    zs.append(TIP)
    verts, uvs, skin = [], [], []
    for z in zs:
        w, h, cy, pb = (interp(BODY, z, k) for k in (1, 2, 3, 4))
        for a in angles:
            c, s = math.cos(a), math.sin(a)
            p = (2.4 if z < TAIL_START else 2.0) if s > 0 else pb
            x = w * math.copysign(abs(c) ** (2 / p), c)
            y = h * math.copysign(abs(s) ** (2 / p), s)
            r = back_relief(z, x / w if w > 1e-6 else 0.0, s)
            if r:
                nx, ny = x / (w * w), y / (h * h)
                ln = math.hypot(nx, ny)
                x += r * nx / ln * 0.35
                y += r * (0.65 + 0.35 * ny / ln)
            verts.append((x, cy + y, z))
            uvs.append((u_of(z), 0.7 * a / (2 * math.pi)))
            wts = {}
            for k, wk in tent(z, chain_z).items():
                wts[chain_names[k]] = wts.get(chain_names[k], 0) + wk
            skin.append(wts)
    faces = grid_faces(len(zs), n, closed=False)
    # caps: front (inside the head) and tail tip
    for zi, flip in ((0, True), (len(zs) - 1, False)):
        z = zs[zi]
        verts.append((0.0, interp(BODY, z, 3), z))
        uvs.append((u_of(z), 0.175))
        skin.append(skin[zi * n])
        faces += fan(len(verts) - 1, [zi * n + j for j in range(n)], flip=not flip)
    m.add(verts, faces, uvs, skin, 'body')


# ------------------------------------------------------------------------------------------------ head
# z, half width W, skull height above the mouth line H, jaw depth below it D, mouth line height
HEAD = [   # v3: deep wedge (side views): snout tip ~0.036 deep, skull ~0.125 deep at the back, top level with the neck
    (-0.5920, 0.028, 0.020, 0.016, 0.1520), (-0.5870, 0.040, 0.024, 0.018, 0.1530), (-0.5780, 0.049, 0.026, 0.020, 0.1540),
    (-0.5650, 0.055, 0.028, 0.021, 0.1550), (-0.5450, 0.058, 0.029, 0.022, 0.1560), (-0.5200, 0.060, 0.031, 0.023, 0.1570),
    (-0.4900, 0.063, 0.034, 0.025, 0.1580), (-0.4600, 0.067, 0.039, 0.028, 0.1580), (-0.4400, 0.071, 0.045, 0.031, 0.1580),
    (-0.4200, 0.076, 0.053, 0.035, 0.1580), (-0.4000, 0.081, 0.063, 0.040, 0.1570), (-0.3800, 0.085, 0.072, 0.046, 0.1560),
    (-0.3600, 0.086, 0.078, 0.050, 0.1550), (-0.3450, 0.080, 0.075, 0.047, 0.1550),
]
HEAD_BACK = -0.345


def head_rows():
    zs = list(np.arange(HEAD[0][0], HEAD_BACK, 0.0065)) + [HEAD_BACK]
    return [z for z in zs if z > HEAD[0][0] + 1e-4]


def bump(p, centre, radius, height):
    d = np.linalg.norm(np.asarray(p[:3]) - np.asarray(centre)) / radius
    return height * (1 - d * d) ** 2 if d < 1 else 0.0


def bump_xz(x, z, cx, cz, rx, rz, height):
    """Elliptic bump in the horizontal plane."""
    d = ((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2
    return height * (1 - d) ** 2 if d < 1 else 0.0


BIG_TEETH_Z = (-0.5438, -0.4814)                       # the 4th and 10th upper teeth: the jaw bulges there


def jaw_width_scale(z):
    return 1.0 + sum(0.045 * math.exp(-((z - zt) / 0.011) ** 2) for zt in BIG_TEETH_Z) \
        - 0.02 * math.exp(-((z + 0.512) / 0.012) ** 2)


def head_lift(x, z, ym, H, W, eyes):
    lift = sum(bump((x, ym + H, z), (e[0], ym + H, e[2]), 0.024, 0.020) for e in eyes)              # orbits
    lift += bump_xz(x, z, 0.0, -0.574, 0.016, 0.013, 0.008)                                           # nostril mound
    for side in (-1, 1):
        lift += bump_xz(x, z, side * 0.047, -0.391, 0.008, 0.016, 0.006)                              # ear flaps
        lift += bump_xz(x, z, side * 0.032, -0.448, 0.007, 0.030, 0.0035)                             # preorbital ridges
        lift += bump_xz(x, z, side * 0.052, -0.356, 0.010, 0.010, 0.006)                              # skull-table corners
    lift += 0.0018 * max(0.0, 1 - abs(abs(x) - 0.75 * W) / (0.12 * W + 1e-6)) * (z > -0.53)          # snout ridges
    return lift


def build_head(m, P):
    eyes = [P['LeftEye'], P['RightEye']]
    noses = [P['LeftNose'], P['RightNose']]
    zs = head_rows()
    na = 28
    # skull: upper arc from the right side (a = 0) over the top to the left (a = pi)
    verts, uvs = [], []
    for z in zs:
        W, H, D, ym = (interp(HEAD, z, k) for k in (1, 2, 3, 4))
        W *= jaw_width_scale(z)
        for j in range(na + 1):
            a = math.pi * j / na
            c, s = math.cos(a), math.sin(a)
            ys = abs(s) ** (2 / 3.2)                    # trapezoid: narrower toward the top
            x = W * math.copysign(abs(c) ** (2 / 3.2), c) * (1 - 0.32 * ys)
            y = ym + H * ys
            p = (x, y, z)
            y += head_lift(x, z, ym, H, W, eyes) * min(1.0, max(0.0, (s - 0.25) / 0.35))
            verts.append((x, y, z))
            uvs.append((u_of(z), 0.35 * j / na))
    cols = na + 1
    faces = grid_faces(len(zs), cols, closed=False)
    tip = len(verts)
    verts.append((0.0, interp(HEAD, HEAD[0][0], 4) + 0.003, HEAD[0][0] - 0.001))
    uvs.append((0.0, 0.175))
    faces += [(tip, j + 1, j) for j in range(cols - 1)]
    back = len(verts)
    zb = zs[-1]
    verts.append((0.0, interp(HEAD, zb, 4) + 0.01, zb))
    uvs.append((u_of(zb), 0.175))
    last = (len(zs) - 1) * cols
    faces += [(back, last + j, last + j + 1) for j in range(cols - 1)]
    m.add(verts, faces, uvs, [{'Head': 1.0}] * len(verts), 'skull')
    # palate: flat strip closing the skull at the mouth line (pink)
    pv, pf, pu = [], [], []
    k = 6
    for z in zs:
        W, ym = interp(HEAD, z, 1) * jaw_width_scale(z), interp(HEAD, z, 4)
        for j in range(k + 1):
            pv.append((W - 2 * W * j / k, ym + 0.0004, z))
            pu.append(UV_MOUTH)
    for i in range(len(zs) - 1):
        for j in range(k):
            a, b, c, d = i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j, (i + 1) * (k + 1) + j + 1
            pf += [(a, b, c), (b, d, c)]                   # facing down, into the mouth
    m.add(pv, pf, pu, [{'Head': 1.0}] * len(pv), 'palate')
    # lower jaw: arc under the mouth line from the left (a = pi) to the right (a = 2 pi), narrower than the skull
    jz = [z for z in zs] + [-0.335]
    jv, ju, js = [], [], []
    for z in jz:
        W, H, D, ym = (interp(HEAD, min(z, HEAD_BACK), k) for k in (1, 2, 3, 4))
        W *= 0.93
        if z > HEAD_BACK:                                   # retroarticular process: a short narrow end
            W *= 0.8
            D *= 0.8
        for j in range(na + 1):
            a = math.pi + math.pi * j / na
            c, s = math.cos(a), math.sin(a)
            ys = abs(s) ** (2 / 2.6)                    # narrower toward the chin
            x = W * math.copysign(abs(c) ** (2 / 2.8), c) * (1 - 0.30 * ys)
            y = ym - 0.0006 - D * ys
            cheek = 0.006 * math.exp(-((z + 0.372) / 0.022) ** 2) * math.exp(-((ys - 0.35) / 0.3) ** 2)
            x += math.copysign(cheek, x)
            jv.append((x, y, z))
            ju.append((u_of(z), 0.35 + 0.35 * j / na))
        js += [{'Jaw': 1.0}] * (na + 1)
    jf = grid_faces(len(jz), cols, closed=False)
    tip = len(jv)
    jv.append((0.0, interp(HEAD, HEAD[0][0], 4) - 0.003, HEAD[0][0] - 0.001))
    ju.append((0.0, 0.525))
    js.append({'Jaw': 1.0})
    jf += [(tip, j + 1, j) for j in range(cols - 1)]
    back = len(jv)
    jv.append((0.0, interp(HEAD, HEAD_BACK, 4) - 0.01, jz[-1]))
    ju.append((u_of(jz[-1]), 0.525))
    js.append({'Jaw': 1.0})
    last = (len(jz) - 1) * cols
    jf += [(back, last + j, last + j + 1) for j in range(cols - 1)]
    m.add(jv, jf, ju, js, 'jaw')
    # tongue / floor of the mouth (pink, facing up)
    tv, tf, tu = [], [], []
    for z in jz:
        W, ym = interp(HEAD, min(z, HEAD_BACK), 1) * 0.93, interp(HEAD, min(z, HEAD_BACK), 4)
        for j in range(k + 1):
            tv.append((W - 2 * W * j / k, ym - 0.0010, z))
            tu.append(UV_MOUTH)
    for i in range(len(jz) - 1):
        for j in range(k):
            a, b, c, d = i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j, (i + 1) * (k + 1) + j + 1
            tf += [(a, c, b), (b, c, d)]
    m.add(tv, tf, tu, [{'Jaw': 1.0}] * len(tv), 'tongue')
    # upper teeth: cones along the skull's edge, outside the narrower jaw
    teeth_v, teeth_f = [], []
    z = -0.575
    i = 0
    while z < -0.402:
        W, ym = interp(HEAD, z, 1) * jaw_width_scale(z), interp(HEAD, z, 4)
        long_tooth = i in (3, 9)                        # 4th and 10th: the big ones
        length = (0.0088 if long_tooth else 0.0052) * (0.85 + 0.3 * ((i * 0.618) % 1.0))
        r = 0.0023 if long_tooth else 0.0016
        for side in (-1, 1):
            base = np.array([side * (W - 0.0018), ym + 0.0012, z])
            tipp = base + np.array([side * 0.0006, -length, 0.0012])
            b0 = len(teeth_v)
            for q in range(5):
                ang = 2 * math.pi * q / 5
                teeth_v.append(tuple(base + np.array([r * math.cos(ang), 0.0, r * math.sin(ang)])))
            teeth_v.append(tuple(tipp))
            for q in range(5):                          # both windings: visible from every side
                teeth_f.append((b0 + q, b0 + (q + 1) % 5, b0 + 5))
                teeth_f.append((b0 + q, b0 + 5, b0 + (q + 1) % 5))
        z += 0.0104
        i += 1
    m.add(teeth_v, teeth_f, [UV_IVORY] * len(teeth_v), [{'Head': 1.0}] * len(teeth_v), 'teeth')
    # eyes: eyeball (iris + vertical slit pupil mapped by a projection along the gaze), upper and lower lids leaving
    # an almond opening; lids take the skin UV of the nearest skull vertex
    skull_pts = np.array(verts)
    skull_uv = np.array(uvs)
    for e in eyes:
        side = 1.0 if e[0] > 0 else -1.0
        top = max((v for v in verts if abs(v[0] - e[0]) < 0.004 and abs(v[2] - e[2]) < 0.004), key=lambda v: v[1])
        r = 0.0072
        c = np.array([e[0] + side * 0.0012, top[1] - 0.0035, e[2]])
        g = np.array([side * 0.70, 0.62, -0.36])
        g /= np.linalg.norm(g)
        e2 = np.array([0.0, 1.0, 0.0]) - g * g[1]
        e2 /= np.linalg.norm(e2)                                     # "up" across the eye: the pupil slit
        e1 = np.cross(e2, g)
        ev, ef, euv = [], [], []
        nphi, nth = 7, 14
        ev.append(tuple(c + g * r))
        euv.append(UV_IRIS)
        for i in range(1, nphi + 1):
            phi = math.pi * 0.95 * i / nphi
            for j in range(nth):
                th = 2 * math.pi * j / nth
                d = math.cos(phi) * g + math.sin(phi) * (math.cos(th) * e1 + math.sin(th) * e2)
                ev.append(tuple(c + d * r))
                k = min(1.0, math.sin(phi)) if phi < math.pi / 2 else 1.0
                euv.append((UV_IRIS[0] + IRIS_R * k * math.cos(th), UV_IRIS[1] + IRIS_R * k * math.sin(th)))
        ef += [(0, 1 + (j + 1) % nth, 1 + j) for j in range(nth)]          # same winding as the body (front = game's)
        for i in range(nphi - 1):
            for j in range(nth):
                a_, b_ = 1 + i * nth + j, 1 + i * nth + (j + 1) % nth
                c_, d_ = 1 + (i + 1) * nth + j, 1 + (i + 1) * nth + (j + 1) % nth
                ef += [(a_, b_, c_), (b_, d_, c_)]
        m.add(ev, ef, euv, [{'Head': 1.0}] * len(ev), 'eye')
        # lids: caps around +e2 (upper) and -e2 (lower) on a slightly bigger sphere, tilted toward the gaze
        for sign, opening in ((1.0, 60.0), (-1.0, 57.0)):
            axis = sign * e2 * 0.9 + g * 0.25
            axis /= np.linalg.norm(axis)
            b1 = np.cross(axis, g if abs(np.dot(axis, g)) < 0.9 else e1)
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(axis, b1)
            lv, lf = [tuple(c + axis * r * 1.22)], []
            rings = 5
            for i in range(1, rings + 1):
                phi = math.radians(opening) * i / rings
                rr = r * (1.22 + 0.10 * (i == rings))                 # a thicker rim
                for j in range(nth):
                    th = 2 * math.pi * j / nth
                    d = math.cos(phi) * axis + math.sin(phi) * (math.cos(th) * b1 + math.sin(th) * b2)
                    lv.append(tuple(c + d * rr))
            lf += [(0, 1 + (j + 1) % nth, 1 + j) for j in range(nth)]
            for i in range(rings - 1):
                for j in range(nth):
                    a_, b_ = 1 + i * nth + j, 1 + i * nth + (j + 1) % nth
                    c_, d_ = 1 + (i + 1) * nth + j, 1 + (i + 1) * nth + (j + 1) % nth
                    lf += [(a_, b_, c_), (b_, d_, c_)]
            near = [int(np.argmin(np.sum((skull_pts - np.array(v)) ** 2, axis=1))) for v in lv]
            m.add(lv, lf, [tuple(skull_uv[k]) for k in near], [{'Head': 1.0}] * len(lv), 'lid')


def sphere(c, r, nlon, nlat, scale=(1, 1, 1)):
    v = [tuple(c + np.array([0, r * scale[1], 0]))]
    for i in range(1, nlat):
        phi = math.pi * i / nlat
        for j in range(nlon):
            th = 2 * math.pi * j / nlon
            v.append(tuple(c + np.array([r * scale[0] * math.sin(phi) * math.cos(th), r * scale[1] * math.cos(phi),
                                         r * scale[2] * math.sin(phi) * math.sin(th)])))
    v.append(tuple(c - np.array([0, r * scale[1], 0])))
    f = [(0, 1 + (j + 1) % nlon, 1 + j) for j in range(nlon)]
    for i in range(nlat - 2):
        for j in range(nlon):
            a, b = 1 + i * nlon + j, 1 + i * nlon + (j + 1) % nlon
            c_, d = 1 + (i + 1) * nlon + j, 1 + (i + 1) * nlon + (j + 1) % nlon
            f += [(a, b, c_), (b, d, c_)]
    last = len(v) - 1
    f += [(last, 1 + (nlat - 2) * nlon + j, 1 + (nlat - 2) * nlon + (j + 1) % nlon) for j in range(nlon)]
    return v, f


# ------------------------------------------------------------------------------------------------ legs
LEGS = {   # body bone, joints (upper, lower, wrist/ankle), digit bones, radii along the leg
    'FL': ('Spine3', ('LeftArm', 'LeftForeArm', 'LeftHand'),
           ('LeftHandIndex1', 'LeftHandIndex2', 'LeftHandMiddle1', 'LeftHandRing1', 'LeftHandPinky1'), 0),
    'FR': ('Spine3', ('RightArm', 'RightForeArm', 'RightHand'),
           ('RightHandIndex1', 'RightHandIndex2', 'RightHandMiddle1', 'RightHandRing1', 'RightHandPinky1'), 1),
    'BL': ('Hips', ('LeftUpLeg', 'LeftLeg', 'LeftFoot'),
           ('LeftFootIndex1', 'LeftFootMiddle1', 'LeftFootRing1', 'LeftFootPinky1'), 2),
    'BR': ('Hips', ('RightUpLeg', 'RightLeg', 'RightFoot'),
           ('RightFootIndex1', 'RightFootMiddle1', 'RightFootRing1', 'RightFootPinky1'), 3),
}


def tube(points, radii, m=12):
    """Rings of m + 1 points (the last one repeats the first, for the UV seam)."""
    pts = np.array(points, float)
    rings = []
    prev_a = None
    for i, p in enumerate(pts):
        tg = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        tg /= np.linalg.norm(tg)
        ref = np.array([0.0, 1.0, 0.0]) if abs(tg[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
        a = np.cross(tg, ref)
        a /= np.linalg.norm(a)
        if prev_a is not None and np.dot(a, prev_a) < 0:
            a = -a
        prev_a = a
        b = np.cross(tg, a)
        rw, rh = radii[i]
        rings.append([p + rw * math.cos(2 * math.pi * j / m) * a + rh * math.sin(2 * math.pi * j / m) * b
                      for j in range(m + 1)])
    return [v for r in rings for v in r], grid_faces(len(pts), m + 1, closed=False)


def digit(base, direction, length, radius, claw=0.0, uv_u0=0.0, uv_w=0.04):
    """A finger/toe: 8-sided rings through an arched path with knuckle swellings; a curved claw if claw > 0.
    Returns verts, faces, uvs (claw vertices on the claw patch)."""
    d = np.asarray(direction, float)
    d[1] = 0.0
    d /= np.linalg.norm(d)
    up = np.array([0.0, 1.0, 0.0])
    ts = (0.0, 0.18, 0.33, 0.5, 0.66, 0.82, 1.0)
    prof = (1.30, 1.10, 1.16, 0.98, 1.04, 0.86, 0.62)                     # knuckles at 0.33 and 0.66
    arch = (0.002, 0.0045, 0.0055, 0.005, 0.0038, 0.0024, 0.0016)          # digits arch off the ground
    pts = [np.asarray(base) + d * length * t + up * (a - 0.002) for t, a in zip(ts, arch)]
    rad = [(radius * k * 1.05, radius * k * 0.72) for k in prof]
    nr = 8
    v, f = tube(pts, rad, nr)
    uv = [(uv_u0 + uv_w * j / nr, 0.955 + 0.04 * i / (len(pts) - 1)) for i in range(len(pts)) for j in range(nr + 1)]
    last = (len(pts) - 1) * (nr + 1)
    if claw > 0:                                                          # curved claw: 3 rings + tip, bending down
        cpts = [pts[-1] + d * claw * t + up * (-0.6 * claw * t * t) for t in (0.25, 0.55, 0.8)]
        crad = [(radius * 0.55, radius * 0.42), (radius * 0.38, radius * 0.30), (radius * 0.20, radius * 0.16)]
        cv, cf = tube([pts[-1]] + cpts, [rad[-1]] + crad, nr)
        cv = cv[nr + 1:]                                                  # the first ring is the digit's last one
        base_i = len(v)
        v += cv
        for i in range(3):
            for j in range(nr):
                a_ = (last + j) if i == 0 else base_i + (i - 1) * (nr + 1) + j
                b_ = (last + j + 1) if i == 0 else base_i + (i - 1) * (nr + 1) + j + 1
                c_, d_ = base_i + i * (nr + 1) + j, base_i + i * (nr + 1) + j + 1
                f += [(a_, c_, b_), (b_, c_, d_)]
        uv += [UV_CLAW] * len(cv)
        tip = len(v)
        v.append(tuple(pts[-1] + d * claw * 1.05 + up * (-0.62 * claw)))
        uv.append(UV_CLAW)
        lr = base_i + 2 * (nr + 1)
        f += [(tip, lr + (j + 1), lr + j) for j in range(nr)]
    else:                                                                 # blunt tip
        tip = len(v)
        v.append(tuple(pts[-1] + d * radius * 0.5))
        uv.append((uv_u0 + uv_w / 2, 0.995))
        f += [(tip, last + j + 1, last + j) for j in range(nr)]
    cap = len(v)
    v.append(tuple(pts[0] - d * 0.002))
    uv.append((uv_u0 + uv_w / 2, 0.955))
    f += [(cap, j, j + 1) for j in range(nr)]
    return v, f, uv


def build_legs(m, P):
    for tag, (body_bone, joints, digits, quarter) in LEGS.items():
        front = tag[0] == 'F'
        b1, b2, b3 = joints
        side = np.sign(P[b1][0])
        root = np.array(P[b1]) - np.array([0.045 * side, -0.004, 0.0])
        j1, j2, j3 = (np.array(P[n]) for n in joints)
        pts, rad, bones = [], [], []

        def seg(a, b, ra, rb, wa, wb, n):
            for i in range(n):
                t = i / n
                pts.append(a + (b - a) * t)
                rad.append(tuple(np.array(ra) + (np.array(rb) - np.array(ra)) * t))
                bones.append({k: v * (1 - t) for k, v in wa.items()} | {k: bones_w(wb, k, t, wa) for k in wb})
        r_upper = (0.062, 0.050) if not front else (0.046, 0.040)
        r_knee = (0.042, 0.038) if not front else (0.036, 0.034)
        r_ankle = (0.030, 0.026) if not front else (0.026, 0.022)

        def bones_w(wb, k, t, wa):
            return wb[k] * t + (wa.get(k, 0) * (1 - t))
        mid_up = tuple(np.array(r_upper) * 1.18)                     # biceps / thigh muscle
        seg(root, j1, (0.072, 0.058) if not front else (0.056, 0.046), r_upper, {body_bone: 1.0},
            {body_bone: 0.35, b1: 0.65}, 2)
        jm = (j1 + j2) / 2
        seg(j1, jm, r_upper, mid_up, {body_bone: 0.35, b1: 0.65}, {b1: 0.85, b2: 0.15}, 2)
        seg(jm, j2, mid_up, r_knee, {b1: 0.85, b2: 0.15}, {b1: 0.5, b2: 0.5}, 2)
        jl = j2 + (j3 - j2) * 0.35
        seg(j2, jl, r_knee, tuple(np.array(r_knee) * 1.06), {b1: 0.5, b2: 0.5}, {b2: 0.9, b3: 0.1}, 2)  # forearm/calf muscle
        seg(jl, j3, tuple(np.array(r_knee) * 1.06), r_ankle, {b2: 0.9, b3: 0.1}, {b2: 0.35, b3: 0.65}, 3)
        pts.append(j3 + np.array([0.0, -0.006, 0.0]))
        rad.append(r_ankle)
        bones.append({b3: 1.0})
        v, f = tube(pts, rad, 12)
        mm = 12
        skin = [w for w in bones for _ in range(mm + 1)]
        u0 = 0.25 * quarter
        uv = [(u0 + 0.25 * j / mm, 0.75 + 0.20 * i / (len(pts) - 1)) for i in range(len(pts)) for j in range(mm + 1)]
        cap = len(v)
        v.append(tuple(root - np.array([0.01 * side, 0, 0])))
        uv.append((u0 + 0.12, 0.75))
        skin.append({body_bone: 1.0})
        f += [(cap, (j + 1) % mm, j) for j in range(mm)]
        m.add(v, f, uv, skin, 'leg')
        # foot / hand: a sole lofted from the wrist to the line of the digit bases, then the digits
        dbones = [np.array(P[n]) for n in digits]
        fwd = np.mean(dbones, axis=0) - j3
        fwd[1] = 0
        fwd /= np.linalg.norm(fwd)
        lateral = np.cross([0, 1, 0], fwd)
        lateral *= np.sign(np.dot(lateral, [side, 0, 0])) or 1.0     # towards the outside of the animal
        if front:                                       # 5 fingers fanning from the inner to the outer side
            spread = [-0.62, -0.30, 0.02, 0.34, 0.66]
            lengths = [0.032, 0.046, 0.052, 0.045, 0.034]
            claws = [0.011, 0.012, 0.011, 0.0, 0.0]     # claws on the 3 inner fingers only
            radius, sole_len, sole_w = 0.0068, 0.040, 0.030
        else:                                           # 4 long toes, webbed
            spread = [-0.42, -0.12, 0.18, 0.48]
            lengths = [0.054, 0.068, 0.072, 0.058]
            claws = [0.012, 0.013, 0.012, 0.0]
            radius, sole_len, sole_w = 0.0078, 0.056, 0.036
        ankle = j3 + np.array([0.0, -0.010, 0.0])
        sole_pts, sole_rad = [], []
        for i, t in enumerate((0.0, 0.3, 0.6, 0.85, 1.0)):
            pnt = ankle + fwd * sole_len * t
            pnt[1] = 0.010 + (ankle[1] - 0.010) * (1 - t) ** 2 + 0.004 * t
            sole_pts.append(pnt)
            wid = (0.62 + 0.38 * math.sin(math.pi / 2 * t)) * sole_w * (1.0 if t < 1 else 0.85)
            sole_rad.append((wid, 0.011 * (1 - 0.35 * t)))
        sv, sf = tube(sole_pts, sole_rad, 12)
        suv = [(u0 + 0.25 * j / 12, 0.93 + 0.022 * i / 4) for i in range(5) for j in range(13)]
        cap = len(sv)
        sv.append(tuple(sole_pts[-1] + fwd * 0.004))
        suv.append((u0 + 0.12, 0.952))
        sf += [(cap, 4 * 13 + j + 1, 4 * 13 + j) for j in range(12)]
        m.add(sv, sf, suv, [{b3: 1.0}] * len(sv), 'palm')
        palm_front = sole_pts[-2]
        owners = list(digits)
        tips = []
        for k, (sp, ln, own, cl) in enumerate(zip(spread, lengths, owners, claws)):
            dirn = fwd * math.cos(sp) + lateral * math.sin(sp)
            base = palm_front + lateral * sp * sole_w * 0.95 + fwd * 0.004
            dv, df, duv = digit(base, dirn, ln, radius, claw=cl, uv_u0=u0 + 0.01 + 0.045 * k, uv_w=0.04)
            m.add(dv, df, duv, [{own: 1.0}] * len(dv), 'digit')
            tips.append((base, base + dirn * ln * 0.55))
        if not front:                                   # webbing between the toes (double sided)
            wv, wf, ws = [], [], []
            for k in range(len(tips) - 1):
                (a0, a1), (b0, b1) = tips[k], tips[k + 1]
                q = len(wv)
                for t in (0.0, 0.5, 1.0):
                    wv += [tuple(a0 + (a1 - a0) * t), tuple(b0 + (b1 - b0) * t)]
                for i in range(2):
                    a_, b_, c_, d_ = q + 2 * i, q + 2 * i + 1, q + 2 * i + 2, q + 2 * i + 3
                    wf += [(a_, c_, b_), (b_, c_, d_), (a_, b_, c_), (b_, d_, c_)]
                ws += [{owners[k]: 1.0}, {owners[k + 1]: 1.0}] * 3
            m.add(wv, wf, [(u0 + 0.12, 0.945)] * len(wv), ws, 'web')


# ------------------------------------------------------------------------------------------------ all
CHAIN = ['Head', 'Neck03', 'Neck02', 'Neck01', 'Neck', 'Spine3', 'Spine2', 'Spine1', 'Spine', 'Hips', 'Tail',
         'Tail01', 'Tail02', 'Tail03', 'Tail04', 'Tail05', 'Tail06'] + [f'Tail{i:02d}' for i in range(7, 15)]


def build(skeleton=SKELETON):
    names, parents, pos, _ = skeleton_world.world(skeleton)
    P = {n: pos[i] for i, n in enumerate(names)}
    m = Mesh()
    build_body(m, CHAIN, [P[n][2] for n in CHAIN])
    build_head(m, P)
    build_legs(m, P)
    m.names = names
    return m


def arrays(m):
    bone = {n: i for i, n in enumerate(m.names)}
    xyz, uv, faces = np.array(m.v), np.array(m.uv), np.array(m.f)
    weights, bones = np.zeros((len(xyz), 4)), np.zeros((len(xyz), 4), int)
    for i, w in enumerate(m.skin):
        top = sorted(((k, v) for k, v in w.items() if v > 1e-4), key=lambda kv: -kv[1])[:4]
        for k, (nm, wk) in enumerate(top):
            weights[i, k], bones[i, k] = wk, bone[nm]
    return xyz, uv, faces, weights, bones


def write(skeleton, textures):
    m = build(skeleton)
    xyz, uv, faces, weights, bones = arrays(m)
    blocks = rbm_write.split(xyz, uv, faces, weights, bones)
    for b in blocks:
        b['textures'] = textures
    return rbm_write.build_blocks(TEMPLATE, blocks), m, blocks


if __name__ == '__main__':
    skel = sys.argv[1] if len(sys.argv) > 1 else SKELETON
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'build', 'alligator_lod1.rbm')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    data, m, blocks = write(skel, ['wolverine_tset0_dif.dds', 'wolverine_nrm.dds', 'wolverine_mpm.dds'])
    open(out, 'wb').write(data)
    per = {}
    for name, nf in m.parts:
        per[name] = per.get(name, 0) + nf
    print(f'{len(m.v)} vertices, {len(m.f)} triangles {per}, {len(blocks)} block(s) '
          f'{[len(b["palette"]) for b in blocks]} bones, {len(data):,} bytes -> {out}')
    if len(sys.argv) > 3:
        with open(sys.argv[3], 'w') as fo:
            fo.write('o alligator\n')
            fo.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in m.v)
            fo.writelines(f'vt {u:.5f} {1 - v:.5f}\n' for u, v in m.uv)
            fo.writelines(f'f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n' for a, b, c in m.f)
