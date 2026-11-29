"""Alligator pictures of the web pages (kill page, trophies, skills, statistics), run by lodge_server.apply.

- img/statistics/animals/american_alligator/american_alligator_<sex>_<coat>.png: profile head portraits of the 5 coats;
- img/statistics/american_alligator.png: some pages name the picture after the species define (AMERICAN_ALLIGATOR,
  lower case), others after the web script's species name: both are american_alligator since the alligator has its
  own id (in the T_REX slot days both t_rex/ and american_alligator/ were written);
- img/animal_organs/<species id>/: hit diagram projected from the game data (model outline + the organ hit shapes of
  build/Alligator_intorg_100.hkx, whose userData is the organ number);
- web scripts: the species constant HUNTER_GAME_PREY_AMERICAN_ALLIGATOR:<id> after the mandarin's and its picture
  name case (else "emptypraydata", broken pictures), the T_REX case of the old installs taken out, and a new bundle URL
  (static files are cached for a year).
Needs build/alligator.eez, build/Alligator_intorg_100.hkx and build/trophy (apply.py makes them). The first copy of each changed script is kept as
<file>.before_alligator_web.

usage: python web.py "<theHunter>"   (server and launcher closed)
"""
import os, re, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(HERE, 'ragdoll'))
import build_ragdoll, render_rbm, sarc, species_names
from cache_buster import add_param
sys.path.insert(0, HERE)
import slot

# organ number of the hit shapes -> number of the web overlay (they only differ for the rear spine)
WEB_ID = {10: 11}
VERTEBRAE = {11: 5, 22: 5, 23: 5, 25: 2, 26: 2, 27: 2}          # spine and neck shapes drawn as this many vertebrae
BONES = {24, 29, 30}                                           # shoulder blades, skull, pelvis
BONE, FLESH = (180, 172, 145), (196, 22, 22)
SS = 4                                                         # supersampling
HEAD_SHARE = 0.30                                              # share of the body length in a portrait
BRAIN, SKULL = 5, 29
NAME = slot.KEY
COATS = {'common': 0, 'piebald': 5, 'melanistic': 4, 'leucistic': 16, 'albino': 2}      # web name -> texture set
BUNDLES = ['static.thehunter.com/static/built/js/web/e476604af9863307edec578ba930e7ef_compiled_web.min.js',
           'www.thehunter.com/static/app/3.0.81/web.js', 'www.thehunterbeta.com/static/app/3.0.62/web.js',
           'www.thehunterbeta.com/static/app/3.0.62/client.js']
TAG = 'before_alligator_web'


def profile(model, skeleton, clip, texture, work, *args):
    """Head and neck seen from the side, facing right, like the other species' portraits (owner 2026-11-27): the snout
    near the right edge, the neck leaving the picture on the left. 256x256 on a transparent background."""
    full = os.path.join(work, 'profile_full.png')
    subprocess.run([sys.executable, os.path.join(TOOLS, 'render_rbm.py'), model, texture, full, '--size', '2048',
                    '--yaw', '-90', '--pitch', '3', '--pose', skeleton, clip, '0', *args], check=True, capture_output=True)
    img = Image.open(full).convert('RGBA').transpose(Image.FLIP_LEFT_RIGHT)       # rendered facing left
    x0, _, x1, _ = img.getchannel('A').point(lambda v: 255 if v > 20 else 0).getbbox()
    side = int((x1 - x0) * HEAD_SHARE)
    right = x1 + side // 40
    band = img.crop((right - side, 0, right, img.height)).getchannel('A').point(lambda v: 255 if v > 20 else 0)
    head = img.crop((right - side // 2, 0, right, img.height)).getchannel('A').point(
        lambda v: 255 if v > 20 else 0).getbbox()                    # centred on the head, not on the legs
    cy = (head[1] + head[3]) // 2
    assert band.getbbox()
    shot = img.crop((right - side, cy - side // 2, right, cy - side // 2 + side)).resize((256, 256), Image.LANCZOS)
    r, g, b, a = shot.split()
    r, g, b = (c.point(lambda v: min(255, round(255 * (v / 255) ** 0.86 * 1.04))) for c in (r, g, b))     # lit like the others
    return Image.merge('RGBA', (r, g, b, a))


def portraits(img_dir, tmp):
    trophy = os.path.join(HERE, 'build', 'trophy')
    files = dict(sarc.read(open(os.path.join(HERE, 'build', 'alligator.eez'), 'rb').read()))
    for coat, tset in COATS.items():
        tex = os.path.join(tmp, coat)
        os.makedirs(tex, exist_ok=True)
        for part in ('', 'fur_'):                 # the model names the tset0 textures: give it this coat's
            with open(os.path.join(tex, f'alligator_{part}tset0_dif.dds'), 'wb') as f:
                f.write(files[f'alligator_{part}tset{tset}_dif.dds'])
        head = profile(os.path.join(trophy, 'model.rbm'), os.path.join(trophy, 'model.skeleton'),
                       os.path.join(HERE, 'build', 'clips', 'a_wolverine_idle.ban'),
                       os.path.join(tex, 'alligator_tset0_dif.dds'), tex, '--block-textures', tex)
        targets = [os.path.join('statistics', 'animals', NAME, f'{NAME}_{sex}_{coat}.png') for sex in ('male', 'female')]
        if coat == 'common':
            targets += [os.path.join('statistics', NAME + '.png')]
        for rel in targets:
            path = os.path.join(img_dir, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            head.save(path)


def organ_shapes():
    """{web overlay id: world points of the organ's convex shape}, from the alligator's organ ragdoll (the shapes
    the game tests a bullet against; their userData is the organ number)."""
    with open(os.path.join(HERE, 'build', 'Alligator_intorg_100.hkx'), encoding='latin-1') as f:
        objects = build_ragdoll.objects(f.read())
    floats = lambda text: np.array([float(v) for v in text.split()])
    param = lambda text, name: re.search(rf'name="{name}"[^>]*>([^<]*)<', text).group(1)

    def leaves(sid):
        cls, obj = objects[sid]
        if cls == 'hkpListShape':
            return [x for child in re.findall(r'name="shape">(#\d+)<', obj) for x in leaves(child)]
        return [sid]

    out = {}
    for cls, body in objects.values():
        if cls != 'hkpRigidBody' or 'pPlane1' in body:
            continue
        cols = [floats(x) for x in re.findall(r'\(([^)]*)\)', param(body, 'transform'))]
        rot, pos = np.column_stack(cols[:3]), cols[3]
        for sid in leaves(param(body, 'shape')):
            shape = objects[sid][1]
            pts = [[x, y, z] for g in re.finditer(r'name="x">\(([^)]*)\)</hkparam>\s*<hkparam name="y">\(([^)]*)\)'
                                                  r'</hkparam>\s*<hkparam name="z">\(([^)]*)\)', shape)
                   for x, y, z in zip(*(floats(g.group(i)) for i in (1, 2, 3)))]
            organ = int(param(shape, 'userData'))
            out[WEB_ID.get(organ, organ)] = np.array(pts[:int(param(shape, 'numVertices'))]) @ rot.T + pos
    return out


def hit_diagram(img_dir, species_id):
    """350x350 side view facing right, like the other species: male/female.png = the model's outline with a faint
    ghost of every organ, <id>.png = one organ. Everything is projected from the game data (model and organ hit
    shapes in the rest pose), so an organ is drawn where a bullet finds it."""
    blocks = render_rbm.read_blocks(os.path.join(HERE, 'build', 'trophy', 'model.rbm'))
    verts = np.vstack([b[1] for b in blocks])                  # block: (textures, xyz, uv, faces, ...)
    z0, z1 = verts[:, 2].min(), verts[:, 2].max()          # the head points to -z
    big = 350 * SS
    k = 342 * SS / (z1 - z0)
    mid = (verts[:, 1].min() + verts[:, 1].max()) / 2

    def screen(points):                                    # facing right: -z -> +x
        return np.column_stack([4 * SS + (z1 - points[:, 2]) * k, 185 * SS - (points[:, 1] - mid) * k])

    body = Image.new('L', (big, big), 0)
    draw = ImageDraw.Draw(body)
    for _, points, _, faces, *_ in blocks:
        xy = screen(points)
        for tri in faces:
            draw.polygon([tuple(xy[i]) for i in tri], fill=255)
    small = lambda img: img.resize((350, 350), Image.LANCZOS)
    full = small(body).point(lambda v: 255 if v > 127 else 0)
    ring = np.asarray(full.filter(ImageFilter.MaxFilter(3)), int) - np.asarray(full.filter(ImageFilter.MinFilter(3)), int)
    alpha = np.where(ring > 0, 220, np.where(np.asarray(full) > 0, 30, 0))

    shapes = {}
    for organ, points in organ_shapes().items():
        xy = screen(points)
        mask = Image.new('L', (big, big), 0)
        ImageDraw.Draw(mask).polygon([tuple(xy[i]) for i in ConvexHull(xy).vertices], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(1.5 * SS)).point(lambda v: 255 if v > 127 else 0)
        if organ in VERTEBRAE:                             # a row of vertebrae, not one bar
            cut = ImageDraw.Draw(mask)
            lo, hi = xy[:, 0].min(), xy[:, 0].max()
            for i in range(1, VERTEBRAE[organ]):
                x = lo + (hi - lo) * i / VERTEBRAE[organ]
                cut.line([(x, 0), (x, big)], fill=0, width=int(1.2 * SS))
        shapes[organ] = np.asarray(small(mask), float) / 255

    def edge(a):                                           # soft inner rim of a shape
        inside = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3))
        return np.clip(a - np.asarray(inside, float) / 255, 0, 1)

    base = Image.merge('RGBA', [Image.new('L', (350, 350), 255)] * 3 + [Image.fromarray(alpha.astype(np.uint8))])
    for organ, a in sorted(shapes.items()):
        ghost = np.dstack([np.full((350, 350), 170.0)] * 3 + [np.clip(a * 35 + edge(a) * 110, 0, 255)])
        base.alpha_composite(Image.fromarray(ghost.astype(np.uint8), 'RGBA'))
    organs = os.path.join(img_dir, 'animal_organs', str(species_id))
    os.makedirs(organs, exist_ok=True)
    for sex in ('male', 'female'):
        base.save(os.path.join(organs, f'{sex}.png'))
    brain = Image.fromarray((shapes[BRAIN] * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    shapes[SKULL] = shapes[SKULL] * (1 - np.asarray(brain, float) / 255)    # a skull never hides the brain
    for organ, a in shapes.items():
        colour = np.array(BONE if organ in BONES else FLESH, float)
        rgb = colour[None, None, :] * (1 - 0.35 * edge(a))[..., None]
        Image.fromarray(np.dstack([rgb, a * 235]).astype(np.uint8), 'RGBA').save(os.path.join(organs, f'{organ}.png'))
    return sorted(shapes)


def scripts(webroot, species_id):
    const = f'HUNTER_GAME_PREY_{slot.DEFINE}'
    old_case = f'case n("HUNTER_GAME_PREY_{slot.OLD_DEFINE}"):return"{NAME}";'          # T_REX slot days
    pairs = [(f'{const}:{species_id},', 'HUNTER_GAME_PREY_MANDARIN_DUCK:60,',
              f'HUNTER_GAME_PREY_MANDARIN_DUCK:60,{const}:{species_id},'),
             (f'case n("{const}")', 'default:return"emptypraydata"',
              f'case n("{const}"):return"{NAME}";default:return"emptypraydata"')]
    state = []
    for rel in BUNDLES:
        path = os.path.join(webroot, *rel.split('/'))
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8', newline='') as f:
            text = f.read()
        text = text.replace(old_case, '')
        text = re.sub(re.escape(const) + r':\d+,', '', text)               # an earlier id
        done = 0
        for mark, old, new in pairs:
            if mark in text:
                done += 1
            elif text.count(old) == 1:
                text = text.replace(old, new)
                done += 1
        if not os.path.exists(f'{path}.{TAG}'):
            shutil.copy2(path, f'{path}.{TAG}')
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
        state.append((rel.split('/')[-1], done))
    page = os.path.join(webroot, 'www.thehunter.com', 'index.html')
    if not os.path.exists(f'{page}.{TAG}'):
        shutil.copy2(page, f'{page}.{TAG}')
    add_param(page, 'alligator=1')
    return state


def apply(server, species_id):
    webroot = os.path.join(server, 'webroot')
    img_dir = os.path.join(webroot, 'static.thehunter.com', 'static', 'img')
    with tempfile.TemporaryDirectory() as tmp:
        portraits(img_dir, tmp)
    organs = hit_diagram(img_dir, species_id)
    species_names.add_web_names(webroot, slot.KEY, species_names.NAMES[slot.KEY])
    species_names.remove_web_names(webroot, slot.OLD_KEY)
    print(f'  web: portraits of {len(COATS)} coats, hit diagram ({len(organs)} organs), scripts {scripts(webroot, species_id)}')


if __name__ == '__main__':
    apply(os.path.join(sys.argv[1], 'server'), slot.species_id(sys.argv[1]))
