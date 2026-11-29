"""Rebuild the model and its textures, render a preview sheet (side, 3/4, head, front) with the normal map.

usage: python preview.py <tag> [--no-build]     -> previews/<tag>_{side,34,head,front,eye,foot}.png and previews/<tag>_sheet.png
"""
import os, subprocess, sys
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
RENDER = os.path.join(ROOT, 'tools', 'render_rbm.py')
SKEL = os.path.join(HERE, '..', 'skeleton', 'alligator_reference.skeleton')
MODEL = os.path.join(HERE, 'build', 'alligator_lod1.rbm')
TEX = os.path.join(HERE, 'build', 'textures')
OUT = os.path.join(HERE, 'previews')
VIEWS = [('side', -90, -3, (0, 0, 1, 1)), ('34', -30, -25, (0, 0, 1, 1)),
         ('head', -55, -15, (0, 0.2, 0.5, 0.75)), ('front', 0, -15, (0, 0, 1, 1)),
         ('eye', -70, -25, (0.0, 0.33, 0.32, 0.55)), ('foot', -100, -30, (0.15, 0.50, 0.55, 0.85))]


def run(*args):
    subprocess.run([sys.executable, *args], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    tag = sys.argv[1]
    if '--no-build' not in sys.argv:
        run(os.path.join(HERE, 'build_model.py'), SKEL, MODEL, MODEL[:-4] + '.obj')
        run(os.path.join(HERE, 'skin_textures.py'), TEX)
    os.makedirs(OUT, exist_ok=True)
    paths = []
    for name, yaw, pitch, crop in VIEWS:
        path = os.path.join(OUT, f'{tag}_{name}.png')
        run(RENDER, MODEL, os.path.join(TEX, 'alligator_common.png'), path, '--normal', os.path.join(TEX, 'alligator_nrm.png'),
            '--size', '900', '--yaw', str(yaw), '--pitch', str(pitch), '--crop', *map(str, crop), '--background', 'd8d2c0')
        paths.append(path)
    imgs = [Image.open(p).convert('RGB') for p in paths]
    for im in imgs:
        im.thumbnail((800, 800))
    rows = (len(imgs) + 1) // 2
    sheet = Image.new('RGB', (1600, 800 * rows), (216, 210, 192))
    for k, im in enumerate(imgs):
        sheet.paste(im, ((k % 2) * 800 + (800 - im.width) // 2, (k // 2) * 800 + (800 - im.height) // 2))
    sheet.save(os.path.join(OUT, f'{tag}_sheet.png'))
    print(os.path.join(OUT, f'{tag}_sheet.png'))
