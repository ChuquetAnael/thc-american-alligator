"""Density map and forbidden map of the alligator at Rougarou, from rougarou_water.png (water_map.py).

Formats (see mods/mandarin_game_files/apply.py section 3): density = 8-bit BMP 1024 x 1024 (1078-byte header, rows
bottom-up, one pixel per 32 m cell); forbidden map = u32 width, height, bits per layer, layers (4), then 4 layers of
1024 x 1024 bits, bit (row * w + x) LSB first, 1 = forbidden, rows flipped vs the picture. Row y of rougarou_water.png =
row y of the picture = (z + 16384) / 32 (checked against the hog's density map).

Habitat: channels and ponds (water), the land within SPAWN_BANK cells of them (spawn, 255) and within ROAM_BANK cells
(allowed to walk); the sea, and everything farther, forbidden. Spawns only on land and on water within SPAWN_OFFSHORE
cells of it: an alligator spawned far out in deep water never moved (owner's tests 2026-11-27; they may swim there). Inside the roaming area the hog's own forbidden map is kept
(no steep cliffs, houses...) except over the water itself, which is opened in every layer.
"""
import os, struct
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SPAWN_BANK, ROAM_BANK = 2, 5          # cells of 32 m: 64 m and 160 m from the water
SPAWN_OFFSHORE = 1                    # cells: water this close to land may spawn


PLAYABLE_GROW = 4                     # cells: the hog's allowed area grown over the channels it cannot enter


def playable(apm_template):
    """Cells inside the reserve: the hog's forbidden map allows them in at least one layer, grown a little (the
    screenshots also show channels and sea beyond the reserve's border, where animals must never spawn)."""
    w, h, bits, nl = struct.unpack_from('<IIII', apm_template)
    ok = np.zeros((1024, 1024), bool)
    for L in range(nl):
        base = 16 + L * bits // 8
        layer = np.unpackbits(np.frombuffer(bytes(apm_template[base:base + bits // 8]), np.uint8), bitorder='little').reshape(1024, 1024)
        ok |= layer[::-1] == 0
    return ndimage.binary_dilation(ndimage.binary_closing(ok, iterations=3), iterations=PLAYABLE_GROW)


def masks(apm_template):
    w = np.asarray(Image.open(os.path.join(HERE, 'rougarou_water.png')))
    known = w != 64
    # unknown cells (the dark seams between screenshots): take the nearest known cell
    idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    covered = ndimage.binary_dilation(w != 0, iterations=1) | known
    w = w[tuple(idx)]
    water = w == 255
    sea = w == 128
    near = lambda n: ndimage.binary_dilation(water, iterations=n) & ~sea
    inside = playable(apm_template)
    water &= inside
    shore = ndimage.binary_dilation(w == 0, iterations=SPAWN_OFFSHORE)
    return water, (near(SPAWN_BANK) | water) & shore & inside, (near(ROAM_BANK) | water) & inside


def build(density_template, apm_template):
    water, spawn, roam = masks(apm_template)
    rows = [bytes(255 if spawn[y, x] else 0 for x in range(1024)) for y in range(1024)]
    assert len(density_template) == 1078 + 1024 * 1024
    bmp = density_template[:1078] + b''.join(reversed(rows))
    apm = bytearray(apm_template)
    w, h, bits, nl = struct.unpack_from('<IIII', apm)
    assert (w, h) == (1024, 1024) and nl == 4
    changed = 0
    for L in range(nl):
        base = 16 + L * bits // 8
        layer = np.unpackbits(np.frombuffer(bytes(apm[base:base + bits // 8]), np.uint8), bitorder='little').reshape(1024, 1024)
        layer = layer[::-1]                                      # row 0 = picture row 0
        new = layer.copy()
        new[~roam] = 1                                           # far from water: forbidden
        new[water] = 0                                           # the water itself is open
        changed += int((new != layer).sum())
        packed = np.packbits(new[::-1].reshape(-1), bitorder='little').tobytes()
        apm[base:base + bits // 8] = packed
    stats = dict(water=int(water.sum()), spawn=int(spawn.sum()), roam=int(roam.sum()), changed=changed)
    return bmp, bytes(apm), stats
