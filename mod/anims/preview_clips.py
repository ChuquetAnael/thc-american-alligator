"""Contact sheet of clips: one render per clip at a time fraction, labelled, with the source textures.

usage: python preview_clips.py <preview rbm> <texture dir> <skeleton> <clip dir> <out.png> <fraction> <clip names...>
(clip names are original names; renamed ones are looked up through library.RENAMED)
"""
import os, subprocess, sys
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, HERE)
import havok_spline as H
from library import RENAMED

if __name__ == '__main__':
    rbm, tex_dir, skel, clip_dir, out, frac = sys.argv[1:7]
    names = sys.argv[7:]
    render = os.path.join(HERE, '..', '..', '..', 'tools', 'render_rbm.py')
    tiles = []
    for n in names:
        f = os.path.join(clip_dir, RENAMED.get(n, n))
        frames = len(H.decode(f).frames)
        k = min(int(float(frac) * (frames - 1)), frames - 1)
        png = out + f'.{len(tiles)}.png'
        subprocess.run([sys.executable, render, rbm, os.path.join(tex_dir, 'M_American_Alligator_diffuse.png'), png,
                        '--block-textures', tex_dir, '--size', '300', '--yaw', '-60', '--pitch', '-15',
                        '--pose', skel, f, str(k), '--background', 'd8d2c0'], check=True, stdout=subprocess.DEVNULL)
        im = Image.open(png).convert('RGB')
        ImageDraw.Draw(im).text((6, 6), n.replace('a_wolverine_', '').replace('.ban', ''), fill=(20, 20, 20))
        tiles.append(im)
        os.remove(png)
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (300 * cols, 300 * rows), (216, 210, 192))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * 300, (i // cols) * 300))
    sheet.save(out)
    print(out)
