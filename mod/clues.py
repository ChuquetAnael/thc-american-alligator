"""Alligator footprints, droppings and HunterMate pictures (called by apply.py).

The alligator's animal file is a copy of the wolverine's, so it named the wolverine's clues, icons and portrait.
- clue table (pc10 #D533E076): clue types alligator_{droppings,footsteps,trotting_footsteps,fleeing_footsteps,
  water_bubbles} and footprint decals footstep_alligator_*, copies of the wolverine's with their own pictures, one
  foot per decal, laid out as an alligator's trackway (front and hind print at each step). The track type numbers stay the wolverine's (104 droppings, 105 tracks; species share
  these numbers in the original table too), so the server needs no change;
- footprints: the webbed, clawed hind print and the front print of clue_art/ (the owner's pictures);
- droppings: alligator_droppings.eez = the wolf droppings model with whitish, chalky textures of its own names;
- HunterMate: species portrait rendered from the alligator model (build/trophy), clue silhouettes from clue_art/.
The animal file only needs same-length text changes (rename_animal).

usage (preview of the pictures into build/clues, after a build of apply.py): python clues.py "<theHunter>"
"""
import copy, io, json, os, re, struct, subprocess, sys, uuid
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
import propbin_rw as P
import sarc, dds_dxt5
from avahash import hashlittle

CLUE_TABLE = 0xD533E076
H_TYPES, H_DECALS = 0xD79F93ED, 0x7F285E64
H_TYPE_NAME, H_DECAL_NAME, H_ICON, H_ENTITY, H_PRINT_SIZE = (0xAB3F678E, 0xDD4796E4, 0xCD85F47E, 0x399ED0ED,
                                                             0xE3B6DC5D)
H_DIF, H_OUTLINE, H_NRM = 0x0338EAFB, 0x4427F6F7, 0xF0F75C7F
CLUE_NAMES = ('droppings', 'footsteps', 'trotting_footsteps', 'fleeing_footsteps', 'water_bubbles')
# Footprints (owner 2026-11-27: laid out oddly, huge for big males). The game multiplies the decal size by the animal's
# size (CClueManager::CreateDecalSet; the alligator's goes up to 2.55), not the step offsets. A decal holds ONE foot.
HIND_SIZE = 0.14               # hind print decal at size 1.0: about 36 cm at size 2.55 (wolverine 0.11)
FRONT_LEAD = 0.24              # the front print lies this far ahead of the hind print of the same side (m)
HIND_SIDE, FRONT_SIDE = 0.30, 0.22         # half track width (m): hind feet land outside the front ones
H_PRINTS, H_OFFSET = 0x80EFF256, 0x05AAA9B5
GAITS = {'footsteps': ('walking', 0.45), 'trotting_footsteps': ('trotting', 0.6),
         'fleeing_footsteps': ('running', 1.0)}        # clue type: (decal gait, distance between two steps, m)
ICON_DIR = 'Icons\\alligator\\'
SERVER_CLUES = [('alligator_droppings', 104, 1, 'droppings'), ('alligator_footsteps', 105, 2, 'tracks'),
                ('alligator_trotting_footsteps', 105, 2, 'tracks'), ('alligator_fleeing_footsteps', 105, 8, 'tracks')]
ANIMAL_STRINGS = [f'wolverine_{n}' for n in CLUE_NAMES] + [
    f'clue_id_icon_{k}_wolverine.dds' for k in ('male', 'female', 'unknown')] + ['wolverine_male_common.dds']


def rename_animal(data):
    """The animal file's clue, icon and portrait names -> the alligator's ('wolverine' and 'alligator': 9 letters)."""
    assert len(ICON_DIR) == len('Icons\\wolverine\\')
    for old in ANIMAL_STRINGS:
        assert old.encode() in data, f'animal file does not name {old}'
        data = data.replace(old.encode(), old.replace('wolverine', 'alligator').encode())
    return data.replace(b'Icons\\wolverine\\', ICON_DIR.encode())


# ------------------------------------------------------------------ footprint pictures
# clue_art/: the owner's pictures (made with Gemini, 2026-11-27): track_walking.png / track_running.png = a front and a
# hind print, black on white, toes up; silhouette.png = the animal walking, white on black, facing left.
ART = os.path.join(HERE, 'clue_art')
FOOT_AREA, WEB_AREA = 50000, 3000          # black patches of the 1024 pictures: the two feet, the webbing, else claws,


def art(running):
    """The black pixels of the walking / running picture."""
    return np.asarray(Image.open(os.path.join(ART, f"track_{'running' if running else 'walking'}.png"))
                      .convert('L')) < 128


def foot_mask(black, foot):
    """The part of the picture belonging to one foot: every black patch goes with the nearer of the two big feet
    (front = the left one, hind = the right one)."""
    labels, count = ndimage.label(black)
    areas = ndimage.sum(black, labels, range(1, count + 1))
    big = sorted((i + 1 for i, a in enumerate(areas) if a >= FOOT_AREA),
                 key=lambda i: np.nonzero(labels == i)[1].mean())
    assert len(big) == 2, f'{len(big)} feet in the picture'
    feet = np.where(labels == big[0], 1, 0) + np.where(labels == big[1], 2, 0)
    iy, ix = ndimage.distance_transform_edt(feet == 0, return_distances=False, return_indices=True)
    nearest = feet[iy, ix]
    wanted = {'front': 1, 'hind': 2}[foot]
    keep = np.zeros(count + 1, bool)
    for i in range(1, count + 1):
        keep[i] = np.bincount(nearest[labels == i], minlength=3).argmax() == wanted
    return keep[labels]


def foot_extent(running, foot):
    """Largest dimension of one foot in the picture (pixels): the decal sizes keep the picture's proportions."""
    ys, xs = np.nonzero(foot_mask(art(running), foot))
    return max(np.ptp(ys), np.ptp(xs)) + 1


def depth_map(running, foot=None):
    """0..255 depth of a print, 256x256, from the picture (foot: 'front', 'hind', or None = both, for the HunterMate
    icon): feet deep, webbing shallow, claws deepest."""
    black = art(running)
    labels, count = ndimage.label(black)
    areas = ndimage.sum(black, labels, range(1, count + 1))
    levels = np.array([0] + [215 if a >= FOOT_AREA else 120 if a >= WEB_AREA else 245 for a in areas], np.uint8)
    depth = levels[labels]
    if foot:
        depth = np.where(foot_mask(black, foot), depth, 0).astype(np.uint8)
    depth = Image.fromarray(depth)
    depth = depth.crop(depth.getbbox())
    k = 232 / max(depth.size)
    depth = depth.resize((round(depth.width * k), round(depth.height * k)), Image.LANCZOS)
    full = Image.new('L', (256, 256), 0)
    full.paste(depth, ((256 - depth.width) // 2, (256 - depth.height) // 2))
    return full.filter(ImageFilter.GaussianBlur(0.8))


def _noise(size, cell, seed):
    rng = np.random.default_rng(seed)
    small = Image.fromarray((rng.random((size // cell, size // cell)) * 255).astype(np.uint8))
    return np.asarray(small.resize((size, size), Image.BICUBIC), float) / 255 - 0.5


def footprint_textures(running, foot):
    """(diffuse RGBA, normal RGB, outline RGBA) in the style of the black bear's (dark mud, alpha around the print;
    normal map with green up; white glowing outline)."""
    depth = np.asarray(depth_map(running, foot), float) / 255
    mask = Image.fromarray(((depth > 0.16) * 255).astype(np.uint8))
    grain = _noise(256, 4, 1) * 22 + _noise(256, 2, 2) * 14 + _noise(256, 16, 3) * 18
    around = np.asarray(mask.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(4)), float) / 255
    shade = 100 - 62 * depth + grain
    rgb = np.clip(np.stack([shade * 1.07, shade, shade * 0.88], axis=2), 0, 255)
    alpha = np.clip(np.maximum(around * (150 + grain * 3), depth * 300), 0, 255)
    dif = Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), 'RGBA')

    height = -np.asarray(Image.fromarray((depth * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)),
                         float) / 255 * 9 + (_noise(256, 4, 4) * 0.7) * around
    gy, gx = np.gradient(height)
    n = np.dstack([-gx, gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    nrm = Image.fromarray(np.clip(n * 127.5 + 127.5, 0, 255).astype(np.uint8), 'RGB')

    ring = np.asarray(mask.filter(ImageFilter.MaxFilter(11)), float) - np.asarray(mask.filter(ImageFilter.MaxFilter(3)), float)
    ring = Image.fromarray(np.clip(ring, 0, 255).astype(np.uint8))
    glow = np.maximum(np.asarray(ring, float), np.asarray(ring.filter(ImageFilter.GaussianBlur(4)), float) * 1.4)
    outline = Image.new('RGBA', (256, 256), (255, 255, 255, 0))
    outline.putalpha(Image.fromarray(np.clip(glow, 0, 255).astype(np.uint8)))
    return dif, nrm, outline


def dxt5_mips(img):
    """DXT5 with a full mip chain (256x256 -> 9 levels, like the game's footprint textures)."""
    img = img.convert('RGBA')
    w, h = img.size
    levels, body = 0, bytearray()
    while True:
        buf = io.BytesIO()
        img.save(buf, 'DDS', pixel_format='DXT5')
        body += buf.getvalue()[128:]
        levels += 1
        if img.size == (1, 1):
            break
        img = img.resize((max(1, img.size[0] // 2), max(1, img.size[1] // 2)), Image.LANCZOS)
    head = bytearray(dds_dxt5.header(w, h, ((w + 3) // 4) * ((h + 3) // 4) * 16, b'DXT5'))
    struct.pack_into('<I', head, 8, 0x81007 | 0x20000)
    struct.pack_into('<I', head, 28, levels)
    struct.pack_into('<I', head, 108, 0x1000 | 0x400008)
    return bytes(head) + bytes(body)


def track_icon(running):
    mask = depth_map(running).point(lambda v: 255 if v > 60 else 0)
    return mask.resize((64, 64), Image.LANCZOS).convert('RGB')


# ------------------------------------------------------------------ HunterMate pictures
def silhouettes():
    """White side silhouettes on black (male/female one animal, unknown two), like the other species' icons."""
    side = Image.open(os.path.join(ART, 'silhouette.png')).convert('L')
    body = side.point(lambda v: 255 if v > 128 else 0)
    body = body.crop(body.getbbox())

    def draw(*layers):
        img = Image.new('L', (256, 256), 0)
        for x, y, width in layers:
            m = body.resize((width, round(body.height * width / body.width)), Image.LANCZOS)
            full = Image.new('L', (256, 256), 0)
            full.paste(m, (x, y))
            img.paste(0, (0, 0), full.filter(ImageFilter.MaxFilter(7)))
            img.paste(255, (0, 0), full)
        return img.convert('RGB')

    h = lambda w: round(body.height * w / body.width)
    one = draw((6, (256 - h(244)) // 2, 244))
    return {'male': one, 'female': one, 'unknown': draw((46, 128 - h(200) - 6, 200), (10, 134, 200))}


def portrait(build_dir, out_dir):
    """Profile of the head on a transparent background (HunterMate species picture, 256x256)."""
    import web
    trophy = os.path.join(build_dir, 'trophy')
    return web.profile(os.path.join(trophy, 'model.rbm'), os.path.join(trophy, 'model.skeleton'),
                       os.path.join(build_dir, 'clips', 'a_wolverine_idle.ban'), os.path.join(trophy, 'common.dds'), out_dir)


# ------------------------------------------------------------------ droppings
def retarget(blob, mapping):
    """Replace text inside the type-3 strings (u8 3, u16 length, text) of a property/entity file."""
    out, p, n = bytearray(), 0, 0
    for m in re.finditer(rb'(?=\x03..)', blob, re.S):
        i = m.start()
        if i < p:
            continue
        ln = struct.unpack_from('<H', blob, i + 1)[0]
        text = blob[i + 3:i + 3 + ln]
        if not ln or len(text) != ln or not all(32 <= c < 127 for c in text):
            continue
        new = text.decode('latin-1')
        for old, rep in mapping:
            new = new.replace(old, rep)
        if new == text.decode('latin-1'):
            continue
        nb = new.encode('latin-1')
        out += blob[p:i] + b'\x03' + struct.pack('<H', len(nb)) + nb
        p = i + 3 + ln
        n += 1
    out += blob[p:]
    return bytes(out), n


def droppings(entry):
    """alligator_droppings.eez: the wolf droppings with chalky textures. Every file gets a name of its own (the game
    caches resources by bare name): 'turkey' and 'coyote' -> 'gator1', same length."""
    files = sarc.read(entry('wolf_droppings.eez'))
    guid = '{' + str(uuid.uuid5(uuid.NAMESPACE_URL, 'thc-mod-alligator-droppings')).upper() + '}'
    epe, n = retarget(sarc.get(files, 'wolf_droppings.ee.epe'),
                      [('{8DBAAD9E-251E-426F-B217-7213A95086C9}', guid), ('wolf_droppings', 'alligator_droppings')])
    assert n == 5, n
    sarc.put(files, 'wolf_droppings.ee.epe', epe, 'alligator_droppings.ee.epe')

    def own(data):
        return re.sub(rb'(?i)turkey|coyote', lambda m: b'GATOR1' if m.group(0).isupper() else
                      (b'Gator1' if m.group(0)[:1].isupper() else b'gator1'), data)

    for f in files:
        f[0] = own(f[0].encode()).decode()
        if f[0].endswith('_dif.dds') and 'gator1' in f[0].lower():
            a = np.asarray(Image.open(io.BytesIO(f[1])).convert('RGB'), float)
            size = a.shape[0]
            lum = a @ np.array([0.299, 0.587, 0.114])
            lum = (lum - lum.mean()) / (lum.std() + 1e-6)
            dry = np.clip(0.68 + _noise(size, 32, 7) * 1.1 + _noise(size, 8, 8) * 0.5, 0, 1)[..., None]
            col = np.array([78, 74, 52]) * (1 - dry) + np.array([206, 201, 184]) * dry      # dark green-brown -> chalk
            col = np.clip(col + (lum * 22)[..., None], 0, 255)
            f[1] = dds_dxt5.encode_dxt1_mips(Image.fromarray(col.astype(np.uint8)))
        elif not f[0].endswith('.dds'):
            f[1] = own(f[1])
    return sarc.compress(sarc.write(files))


# ------------------------------------------------------------------ clue table
def _strings(node, fn):
    """Apply fn(key, text) -> text to every string property of a node, and of its children."""
    for kind, entries in node:
        if kind == 5:
            for i, (h, t, r) in enumerate(entries):
                if t == 3:
                    new = fn(h, r[2:].decode('latin-1'))
                    if new != r[2:].decode('latin-1'):
                        entries[i] = P.prop_str(h, new)
        elif kind == 4:
            for _, child in entries:
                _strings(child, fn)


def _vectors(node, key, fn):
    for kind, entries in node:
        if kind == 5:
            for i, (h, t, r) in enumerate(entries):
                if h == key:
                    count = len(r) // 4
                    entries[i] = (h, t, struct.pack(f'<{count}f', *fn(struct.unpack(f'<{count}f', r))))
        elif kind == 4:
            for _, child in entries:
                _vectors(child, key, fn)


def prints(gait, spacing):
    """[(decal name, along, side)] of one clue: four steps (left, right, left, right), each a hind print with the
    front print just ahead of it."""
    out = []
    for i, side in enumerate(('left', 'right', 'left', 'right')):
        sign = -1 if side == 'left' else 1
        along = (i - 1.5) * spacing - FRONT_LEAD / 2
        out.append((f'footstep_alligator_{gait}_hind_{side}', along, sign * HIND_SIDE))
        out.append((f'footstep_alligator_{gait}_front_{side}', along + FRONT_LEAD, sign * FRONT_SIDE))
    assert len(out) <= 10, 'a clue holds 10 prints at most (CClueManager::LoadDecalSet)'
    return out


def trackway(node, gait, spacing):
    """Replace the print list of a clue type (copied from the wolverine's) by the alligator's."""
    done = False
    for kind, entries in node:
        if kind != 4:
            continue
        for key, child in entries:
            if key != H_PRINTS:
                continue
            kids = next(e for k, e in child if k == 4)
            template = kids[0][1]
            new = []
            for i, (name, along, side) in enumerate(prints(gait, spacing)):
                step = copy.deepcopy(template)
                _strings(step, lambda h, s: name if h == H_DECAL_NAME else s)
                _vectors(step, H_OFFSET, lambda v: (along, side) + v[2:])
                new.append((hashlittle(f'alligator_print_{i}'.encode()), step))
            kids[:] = sorted(new, key=lambda x: x[0])
            done = True
    assert done, 'no footprint list in the clue type'


def clue_table(data):
    tree = P.read(data)
    sections = dict(P.children(tree))
    types = next(e for k, e in sections[H_TYPES] if k == 4)
    decals = next(e for k, e in sections[H_DECALS] if k == 4)
    types[:] = [(h, n) for h, n in types if not str(P.get_prop(n, H_TYPE_NAME)).startswith('alligator_')]
    decals[:] = [(h, n) for h, n in decals if not str(P.get_prop(n, H_DECAL_NAME)).startswith('footstep_alligator_')]

    def add(section, name, node):
        key = hashlittle(name.encode())
        assert key not in [h for h, _ in section], name
        section.append((key, node))
        section.sort(key=lambda x: x[0])

    wolf_decals = [n for _, n in decals if str(P.get_prop(n, H_DECAL_NAME)).startswith('footstep_wolverine_')]
    assert len(wolf_decals) == 6, len(wolf_decals)
    for source in wolf_decals:
        _, _, gait, side = P.get_prop(source, H_DECAL_NAME).split('_')
        running = gait != 'walking'
        picture = 'running' if running else 'walking'
        for foot in ('front', 'hind'):
            node = copy.deepcopy(source)
            name = f'footstep_alligator_{gait}_{foot}_{side}'
            base = f'Textures/Decals/Footstep_alligator_{picture}_{foot}'
            pictures = {H_DIF: base + '_DIF.dds', H_NRM: base + '_NRM.dds', H_OUTLINE: base + '_outline_DIF.dds'}
            _strings(node, lambda h, s: pictures.get(h, name if h == H_DECAL_NAME else s))
            size = float(HIND_SIZE * foot_extent(running, foot) / foot_extent(running, 'hind'))
            _vectors(node, H_PRINT_SIZE, lambda v: (size, size) + v[2:])
            add(decals, name, node)

    for suffix in CLUE_NAMES:
        source = next(n for _, n in types if P.get_prop(n, H_TYPE_NAME) == 'wolverine_' + suffix)
        node = copy.deepcopy(source)

        def own(h, s):
            if h == H_ICON:
                return s.replace('Icons\\wolverine\\', ICON_DIR).replace('_wolverine.dds', '_alligator.dds')
            if h in (H_TYPE_NAME, H_DECAL_NAME, H_ENTITY):
                return s.replace('wolverine', 'alligator')
            return s

        _strings(node, own)
        if suffix in GAITS:
            trackway(node, *GAITS[suffix])
        add(types, 'alligator_' + suffix, node)
    return P.write(tree)


# ------------------------------------------------------------------ all of it
def build(entry, build_dir):
    """[(archive name, file name, data)]; needs build/trophy and build/clips (apply.py makes them first)."""
    out_dir = os.path.join(build_dir, 'clues')
    os.makedirs(out_dir, exist_ok=True)
    out = []

    def add(name, data):
        out.append((name, name, data))

    add('alligator_droppings.eez', droppings(entry))
    for gait in ('walking', 'running'):
        for foot in ('front', 'hind'):
            dif, nrm, outline = footprint_textures(gait == 'running', foot)
            base = f'Footstep_alligator_{gait}_{foot}'
            dif.save(os.path.join(out_dir, base + '_DIF.png'))
            add(base + '_DIF.dds', dxt5_mips(dif))
            add(base + '_NRM.dds', dds_dxt5.encode_dxt1_mips(nrm))
            add(base + '_outline_DIF.dds', dxt5_mips(outline))
        icon = track_icon(gait == 'running')
        icon.save(os.path.join(out_dir, f'icon_track_{gait}.png'))
        add(f'clue_id_icon_track_{gait}_alligator.dds', dds_dxt5.encode_dxt1_mips(icon))
    add('clue_id_icon_droppings_alligator.dds', entry('clue_id_icon_droppings_wolverine.dds'))
    for kind, img in silhouettes().items():
        img.save(os.path.join(out_dir, f'icon_{kind}.png'))
        add(f'clue_id_icon_{kind}_alligator.dds', dds_dxt5.encode_dxt1(img))
    pic = portrait(build_dir, out_dir)
    pic.save(os.path.join(out_dir, 'portrait.png'))
    add('alligator_male_common.dds', dds_dxt5.encode(pic))
    out.append((f'#{CLUE_TABLE:08X}', 'clue_table.bin', clue_table(entry(CLUE_TABLE))))
    return out


def server(server_dir, remove=False):
    """served/clue_types.json: clue categories by name and track type (mission objectives "ID tracks/droppings")."""
    path = os.path.join(server_dir, 'served', 'clue_types.json')
    with open(path, encoding='utf-8') as f:
        clue_types = [c for c in json.load(f) if not c['name'].startswith('alligator_')]
    if not remove:
        clue_types += [{'name': n, 'track_type': t, 'category_id': ci, 'category': c} for n, t, ci, c in SERVER_CLUES]
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(clue_types, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    from avahash import name_hash
    archives = os.path.join(sys.argv[1], 'game', 'archives')
    index = {}
    for tab in sorted(os.listdir(archives)):
        if tab.endswith('.tab'):
            raw = open(os.path.join(archives, tab), 'rb').read()
            for i in range((len(raw) - 4) // 16):
                h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
                index[h] = (tab[:-4], off, size)

    def read(name):
        base, off, size = index[name if isinstance(name, int) else name_hash(name)]
        with open(os.path.join(archives, base + '.arc'), 'rb') as f:
            f.seek(off)
            return f.read(size)

    for _, file_name, data in build(read, os.path.join(HERE, 'build')):
        print(f'  {file_name} ({len(data):,} bytes)')
