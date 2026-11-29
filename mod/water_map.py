"""Rougarou Bayou water from the owner's in-game map screenshots (2026-11-25), on the game's 32 m grid.

usage: python water_map.py [--preview]     writes rougarou_water.png (1024 x 1024, one pixel = one 32 m cell:
                                           255 channel/pond, 128 sea, 64 unknown, 0 land) and rougarou_water_preview.png
How: the map icons keep their pixel size at every zoom, so their centres are landmarks of known world position
(server/served/launch_map_locations.json, reserve 7: 2 lodges, 4 points of interest). A least-squares fit per
screenshot (world = pixel x s + offset, north up, z grows downward) places it on the world grid. Pixels are classified by
colour: sea / ponds (blue: B - R >= 25), channels (grey-green: G >= R - 3 and G >= B, -22 <= B - R < 25), land (the
rest: olive, ochre); icons, legend box and the dark border are unknown. Each 32 m cell takes its class from the most
detailed screenshot that covers it. Ponds = blue areas that are not part of the sea (the blue area touching the border).
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(HERE, 'map_screenshots')
SERVED = r'C:\Program Files (x86)\Steam\steamapps\common\theHunter\server\served'
GRID = 1024
CELL = 32
OUT = os.path.join(HERE, 'rougarou_water.png')

locs = {e['id']: (e['pos']['x'], e['pos']['z']) for e in json.load(open(os.path.join(SERVED, 'launch_map_locations.json'), encoding='utf-8'))
        if e.get('reserve') == 7}
WORLD = {'A': locs[600], 'B': locs[601], 'laurent': locs[602], 'fort': locs[603], 'thaddeus': locs[604], 'riverhead': locs[605]}
# pixel centres of the icons (dark blobs) measured on each screenshot
SHOT_PTS = {
    'rougarou_whole.webp': {'A': (291, 149), 'B': (681, 428), 'riverhead': (455, 187), 'thaddeus': (462, 458),
                            'fort': (313, 472), 'laurent': (553, 659)},
    'rougarou_northwest.webp': {'A': (378, 187), 'B': (871, 552), 'riverhead': (584, 236), 'thaddeus': (592, 590),
                                'fort': (404, 605)},
    'rougarou_east.webp': {'B': (368, 541), 'riverhead': (82, 225), 'thaddeus': (91, 579)},
    'rougarou_south.webp': {'B': (716, 141), 'thaddeus': (437, 179), 'fort': (249, 194), 'laurent': (552, 443)},
}
ORDER = ['rougarou_northwest.webp', 'rougarou_east.webp', 'rougarou_south.webp', 'rougarou_whole.webp']   # detail first
UNKNOWN_BOX = {'rougarou_whole.webp': (425, 865, 725, 945)}      # the "You / Cursor / Distance" legend


def fit(names):
    src = np.array([SHOT_PTS[k][n] if False else n for n in []])
    return None


def fit_shot(name):
    pts = SHOT_PTS[name]
    px = np.array([pts[k] for k in pts], float)
    wd = np.array([WORLD[k] for k in pts], float)
    n = len(px)
    A = np.c_[np.r_[px[:, 0], px[:, 1]], np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)]]
    s, tx, tz = np.linalg.lstsq(A, np.r_[wd[:, 0], wd[:, 1]], rcond=None)[0]
    res = np.hypot(px[:, 0] * s + tx - wd[:, 0], px[:, 1] * s + tz - wd[:, 1])
    return s, tx, tz, res


def classify(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    br = b - r
    blue = br >= 25
    channel = (br >= -22) & (br < 25) & (g >= r - 3) & (g >= b)
    cls = np.zeros(a.shape[:2], np.uint8)          # 0 land, 1 blue, 2 channel, 3 unknown
    cls[blue] = 1
    cls[channel] = 2
    dark = a.max(2) < 70
    cls[ndimage.binary_dilation(dark, iterations=2)] = 3
    return cls


def main():
    counts = np.zeros((4, GRID, GRID), np.int32)         # land, blue, channel, unknown per cell (best shot only)
    owner = np.full((GRID, GRID), -1, np.int8)
    for si, name in enumerate(ORDER):
        s, tx, tz, res = fit_shot(name)
        print(f'{name}: {s:.3f} m/px, landmark residuals {np.round(res).astype(int).tolist()} m')
        im = np.asarray(Image.open(os.path.join(SHOTS, name)).convert('RGB')).astype(int)
        cls = classify(im)
        h, w = cls.shape
        cls[:12, :] = 3
        cls[:, :12] = 3
        if name in UNKNOWN_BOX:
            x0, y0, x1, y1 = UNKNOWN_BOX[name]
            cls[y0:y1, x0:x1] = 3
        ys, xs = np.mgrid[0:h, 0:w]
        wx, wz = xs * s + tx, ys * s + tz
        cx = np.floor((wx + 16384) / CELL).astype(int)
        cy = np.floor((wz + 16384) / CELL).astype(int)
        ok = (cx >= 0) & (cx < GRID) & (cy >= 0) & (cy < GRID)
        tmp = np.zeros((4, GRID, GRID), np.int32)
        for k in range(4):
            np.add.at(tmp[k], (cy[ok & (cls == k)], cx[ok & (cls == k)]), 1)
        covered = tmp.sum(0) > 0
        new = covered & (owner < 0)
        owner[new] = si
        for k in range(4):
            counts[k][new] = tmp[k][new]
    tot = counts.sum(0)
    known = tot - counts[3]
    water = np.zeros((GRID, GRID), np.uint8)
    frac = lambda k: np.where(known > 0, counts[k] / np.maximum(known, 1), 0)
    blue_cell = (frac(1) >= 0.5) & (known >= 4)
    chan_cell = (frac(2) >= 0.25) & (known >= 4) & ~blue_cell
    # sea = blue area connected to the screenshots' outer edge (blue components of 250 cells or more); the smaller blue areas are ponds
    lab, n = ndimage.label(blue_cell)
    sizes = ndimage.sum(blue_cell, lab, range(1, n + 1))
    sea = np.isin(lab, 1 + np.where(sizes >= 250)[0])          # the sea is cut in pieces by the screenshots' edges
    pond = blue_cell & ~sea
    water[sea] = 128
    water[pond | chan_cell] = 255
    water[(tot > 0) & (known < 4)] = 64
    Image.fromarray(water).save(OUT)
    print('cells: channel', int(chan_cell.sum()), 'pond', int(pond.sum()), 'sea', int(sea.sum()), 'unknown', int(((tot > 0) & (known < 4)).sum()))
    if '--preview' in sys.argv:
        ys, xs = np.where(tot > 0)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pal = {0: (150, 120, 60), 64: (40, 40, 40), 128: (60, 110, 170), 255: (0, 255, 120)}
        img = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        for v, c in pal.items():
            img[water[y0:y1, x0:x1] == v] = c
        Image.fromarray(img).resize(((x1 - x0) * 4, (y1 - y0) * 4), Image.NEAREST).save(os.path.join(HERE, 'rougarou_water_preview.png'))
        print('cells x', x0, x1, 'y', y0, y1)


if __name__ == '__main__':
    main()
