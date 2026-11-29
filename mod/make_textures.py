"""Placeholder skins of the 5 alligator coats, painted by script on the UV layout of build_mesh.py, written as PNG
(preview) and DXT1 .dds (tools/dds_dxt5.py), plus a flat normal map and a matt material map.
UV layout: u = along the body (snout 0 -> tail tip 1), v 0-0.35 back, 0.35-0.7 belly, v 0.75-1 the four legs
(u quarters), (0.02, 0.725) = the eyes, (0.20, 0.725) mouth, (0.38, 0.725) teeth and claws.
usage: python make_textures.py [out_dir]    -> alligator_<coat>.png/.dds, alligator_nrm.dds, alligator_mpm.dds
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
import dds_dxt5

S = 1024
rng = np.random.default_rng(56)
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S


def scales():
    """Scale cells: (cell id image, edge darkness 0..1, per-cell tone)."""
    n = 5200
    pts = np.column_stack([rng.random(n), rng.random(n) * 1.0])
    # stretch cells along u (belly scales are rows, back scales are squarish)
    tree = cKDTree(np.vstack([pts + [dx, dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)]))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    d, idx = tree.query(grid, k=2)
    cell = (idx[:, 0] % n).reshape(S, S)
    edge = np.clip(1 - (d[:, 1] - d[:, 0]).reshape(S, S) * 190, 0, 1)
    tone = rng.random(n)[cell]
    return cell, edge, tone


CELL, EDGE, TONE = scales()
SMOOTH = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 22)
SMOOTH = (SMOOTH - SMOOTH.min()) / (SMOOTH.max() - SMOOTH.min())


def paint(base, belly, edge_col, eye, blotch=None, contrast=1.0):
    base, belly, edge_col = (np.array(c, np.float32) for c in (base, belly, edge_col))
    img = base[None, None, :] * (0.86 + 0.28 * TONE[..., None] * contrast)
    img = img * (1 - 0.30 * SMOOTH[..., None] * contrast)
    img = img * (1 - EDGE[..., None]) + edge_col[None, None, :] * EDGE[..., None]
    belly_mask = ndimage.gaussian_filter(((yy > 0.44) & (yy < 0.61)).astype(np.float32), 6)[..., None]
    img = img * (1 - belly_mask) + (belly[None, None, :] * (0.9 + 0.2 * TONE[..., None]) * (1 - 0.5 * EDGE[..., None])) * belly_mask
    if blotch is not None:
        nz = ndimage.gaussian_filter(rng.random((S, S)).astype(np.float32), 30)
        m = (nz > np.quantile(nz, blotch))
        m = ndimage.gaussian_filter(m.astype(np.float32), 2.5)[..., None] * (1 - belly_mask)
        img = img * (1 - m) + np.array([214, 208, 180], np.float32)[None, None, :] * (0.85 + 0.15 * TONE[..., None]) * m
    ex, ey = int(0.02 * S), int(0.725 * S)                      # the eye patch
    img[ey - 10:ey + 10, max(ex - 10, 0):ex + 10] = np.array(eye, np.float32)
    img[ey - 3:ey + 3, max(ex - 3, 0):ex + 3] = 8
    for (u, v), col in (((0.20, 0.725), (196, 120, 110)), ((0.38, 0.725), (232, 224, 196))):   # mouth, teeth/claws
        cx, cy = int(u * S), int(v * S)
        img[cy - 12:cy + 12, cx - 12:cx + 12] = np.array(col, np.float32)
    # the leg band gets the same pattern (cells are shared); darken the lower legs a little for variety
    return np.clip(img, 0, 255).astype(np.uint8)


COATS = {
    'common': dict(base=(66, 78, 50), belly=(176, 170, 128), edge_col=(24, 30, 20), eye=(196, 160, 44)),
    'piebald': dict(base=(66, 78, 50), belly=(176, 170, 128), edge_col=(24, 30, 20), eye=(196, 160, 44), blotch=0.72),
    'melanistic': dict(base=(26, 28, 26), belly=(58, 58, 52), edge_col=(8, 8, 8), eye=(150, 110, 30), contrast=0.5),
    'leucistic': dict(base=(226, 230, 226), belly=(240, 240, 232), edge_col=(150, 158, 156), eye=(70, 110, 190), contrast=0.4),
    'albino': dict(base=(238, 226, 190), belly=(246, 236, 214), edge_col=(190, 160, 130), eye=(222, 70, 90), contrast=0.4),
}

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'build', 'textures')
    os.makedirs(out, exist_ok=True)
    for name, kw in COATS.items():
        a = paint(**kw)
        png = os.path.join(out, f'alligator_{name}.png')
        Image.fromarray(a).save(png)
        open(os.path.join(out, f'alligator_{name}.dds'), 'wb').write(dds_dxt5.encode_dxt1(Image.fromarray(a).convert('RGB')))
        print('wrote', png)
    flat = np.zeros((S, S, 4), np.uint8); flat[..., 0] = 128; flat[..., 1] = 128; flat[..., 2] = 255; flat[..., 3] = 255
    open(os.path.join(out, 'alligator_nrm.dds'), 'wb').write(dds_dxt5.encode(Image.fromarray(flat)))
    mpm = np.zeros((S, S, 4), np.uint8); mpm[..., 0] = 0; mpm[..., 1] = 2; mpm[..., 2] = 33; mpm[..., 3] = 255
    open(os.path.join(out, 'alligator_mpm.dds'), 'wb').write(dds_dxt5.encode(Image.fromarray(mpm)))
