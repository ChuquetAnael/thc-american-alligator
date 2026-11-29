"""Textures of the WildMesh alligator for the game (source: CC BY-NC 4.0, credit in from_wildmesh.py).

- body diffuse per coat from the source's 2048 diffuse (teeth and mouth keep their colours): common = as is; piebald = cream patches off the belly; melanistic =
  darker and desaturated; leucistic = white with the scale detail kept from the luminance; albino = cream-yellow;
- body normal map: the source has none: height = high-passed luminance (dark grooves between scales = low), tangent
  space with R = +u, G = +v (same convention as skin_textures.py);
- eye diffuse per coat (the eye blocks use the container's spare "fur" texture slots, which the cdoll swaps per coat
  like the body's: common/piebald/melanistic keep the source's eye, leucistic blue, albino pink).

python API: body_coats(path) -> {coat: PIL image}, body_normal(path) -> PIL image, eye_coats(path) -> {coat: PIL image}
usage: python -I wm_textures.py <body diffuse png> <eye diffuse png> <out dir>     (PNG previews)
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

rng = np.random.default_rng(56)


def _lum(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def position_map(xyz, uv, tri, S):
    """Rasterise the mesh in UV space: per pixel 3D position (texels outside every triangle get the nearest one)."""
    pos = np.zeros((S, S, 3), np.float32)
    hit = np.zeros((S, S), bool)
    U = uv * (S - 1)
    for a, b, c in tri:
        (u0, v0), (u1, v1), (u2, v2) = U[a], U[b], U[c]
        x0, x1 = int(max(min(u0, u1, u2), 0)), int(min(max(u0, u1, u2), S - 1)) + 1
        y0, y1 = int(max(min(v0, v1, v2), 0)), int(min(max(v0, v1, v2), S - 1)) + 1
        det = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if x0 >= x1 or y0 >= y1 or abs(det) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        l0 = ((v1 - v2) * (gx - u2) + (u2 - u1) * (gy - v2)) / det
        l1 = ((v2 - v0) * (gx - u2) + (u0 - u2) * (gy - v2)) / det
        l2 = 1 - l0 - l1
        ins = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
        if ins.any():
            P = l0[..., None] * xyz[a] + l1[..., None] * xyz[b] + l2[..., None] * xyz[c]
            pos[y0:y1, x0:x1][ins] = P[ins]
            hit[y0:y1, x0:x1] |= ins
    idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    return pos[idx[0], idx[1]]


def noise3d(P, cell, seed):
    """Smooth value noise at 3D points P (n,3), feature size ~cell (model units), roughly zero-mean unit-variance."""
    r = np.random.default_rng(seed)
    lo = P.min(0) - 3 * cell
    shape = tuple(int(np.ceil(s)) + 7 for s in (P.max(0) - lo) / cell)
    grid = ndimage.gaussian_filter(r.standard_normal(shape).astype(np.float32), 1.2)
    grid = (grid - grid.mean()) / (grid.std() + 1e-9)
    coords = ((P - lo) / cell).T
    return ndimage.map_coordinates(grid, coords, order=1, mode='nearest')


def piebald_mask(pos, pale=0.55):
    """Piebald patches drawn on the 3D body (continuous across UV seams): large irregular dark patches on a pale animal,
    sharp-edged like the real coat (owner's COTW references 2026-11-25)."""
    P = pos.reshape(-1, 3)
    n = noise3d(P, 0.050, 1) + 0.50 * noise3d(P, 0.022, 2) + 0.18 * noise3d(P, 0.009, 3)
    n = n.reshape(pos.shape[:2])
    t = np.quantile(n, 1 - pale)
    return np.clip((n - t) / 0.08 + 0.5, 0, 1)                      # 1 = pale, crisp edge


def body_coats(path, pos=None):
    """pos: position map of the body in UV space (position_map); needed for the piebald coat."""
    a = np.asarray(Image.open(path).convert('RGB'), np.float32)
    L = _lum(a)
    detail = L / max(L.mean(), 1.0)                                  # relative brightness: keeps the scales
    out = {'common': a}
    if pos is not None:
        m = piebald_mask(pos)[..., None]
    else:                                                            # fallback: patches in UV space
        nz = ndimage.gaussian_filter(rng.random(L.shape).astype(np.float32), 60)
        m = ndimage.gaussian_filter((nz > np.quantile(nz, 0.45)).astype(np.float32), 4)[..., None]
    pale = np.array((204, 186, 158), np.float32)[None, None] * np.clip(0.62 + 0.42 * detail, 0.45, 1.2)[..., None]
    out['piebald'] = a * 0.85 * (1 - m) + pale * m
    grey = L[..., None].repeat(3, axis=2)
    out['melanistic'] = (a * 0.25 + grey * 0.75) * 0.45
    out['leucistic'] = np.array((236, 236, 230), np.float32)[None, None] * np.clip(0.80 + 0.20 * detail, 0.55, 1.08)[..., None]
    out['albino'] = np.array((240, 222, 182), np.float32)[None, None] * np.clip(0.78 + 0.22 * detail, 0.55, 1.08)[..., None]
    # teeth (bright ivory) and the inside of the mouth (red) keep their colours in every coat
    keep = ((a[..., 0] > 1.15 * a[..., 1]) & (a[..., 0] > 90)) | (L > 165)
    keep = ndimage.gaussian_filter(keep.astype(np.float32), 1.5)[..., None]
    out = {k: v * (1 - keep) + a * keep for k, v in out.items()}
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in out.items()}


def body_normal(path, strength=5.0):
    a = np.asarray(Image.open(path).convert('RGB'), np.float32)
    L = _lum(a) / 255.0
    h = L - ndimage.gaussian_filter(L, 12)                          # high-pass: scales up, grooves down
    h = ndimage.gaussian_filter(h, 0.8)
    gx = np.gradient(h, axis=1) * strength * L.shape[1] / 256
    gy = np.gradient(h, axis=0) * strength * L.shape[0] / 256
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return Image.fromarray(np.clip((n + 1) * 127.5, 0, 255).astype(np.uint8))


def eye_coats(path):
    a = np.asarray(Image.open(path).convert('RGB'), np.float32)
    L = _lum(a)[..., None] / 255.0
    sat = (a.max(2) - a.min(2))[..., None] / 255.0                  # the coloured iris, not the dark pupil/white
    blue = np.array((90, 140, 210), np.float32)[None, None] * np.clip(L * 1.6, 0, 1.2)
    pink = np.array((225, 80, 100), np.float32)[None, None] * np.clip(L * 1.6, 0, 1.2)
    w = np.clip(sat * 3, 0, 1)
    out = {'common': a, 'piebald': a, 'melanistic': a,
           'leucistic': a * (1 - w) + blue * w, 'albino': a * (1 - w) + pink * w}
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in out.items()}


if __name__ == '__main__':
    body, eye, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    for k, im in body_coats(body).items():
        im.save(os.path.join(out, f'wm_body_{k}.png'))
    body_normal(body).save(os.path.join(out, 'wm_body_nrm.png'))
    for k, im in eye_coats(eye).items():
        im.save(os.path.join(out, f'wm_eye_{k}.png'))
    print('wrote', out)
