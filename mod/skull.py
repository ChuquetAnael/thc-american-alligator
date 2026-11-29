"""American alligator skull trophy (2026-11-29). Run AFTER apply.py.

Model: "Gator Skull" by tigris115, retopologized from RISD Nature Lab's "Alligator Skull" (CC BY 4.0): credit both
(source/skull/license.txt). source/skull/skull_mesh.npz = the Blender file exported by source/skull/export.py.

Game side (own backup, exact undo), like the wolverine skull (wolverine_game_files step 12): the coyote's three skull
containers (plain, holed_1, holed_2) copied as skull_alligator*.eez with every name its own (the game caches by bare
name), our mesh in the coyote's model layout, our bone textures (the holed variants have the same ones: no painted
holes), and s_<species id> entries in settings\\trophy_item.bin (node trophy_skulls).
Server side: lodge skull catalogue and mounts, icon rendered from the model, HUNTER_SKULL_SPECIES in the web scripts
(the kill page offers the skull only for those species).

usage (game, launcher and server closed):
    python skull.py "<theHunter>"           install
    python skull.py "<theHunter>" --undo    take it out (undo before reinstalling any other mod)
    python skull.py "<theHunter>" --build   only build into build/skull (and the preview pictures)
"""
import copy, glob, hashlib, io, json, os, re, shutil, struct, subprocess, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import propbin_rw as P
import rbm_write, sarc, slot
from avahash import name_hash
from trophy import retarget

LENGTH = 0.38            # metres, before the lodge scales it by the animal size; 0.55 was far too big (owner, 2026-11-29)
SOURCE = os.path.join(HERE, 'source', 'skull', 'skull_mesh.npz')
BUILD = os.path.join(HERE, 'build', 'skull')
BACKUP = os.path.join(HERE, 'backup', 'skull')
ARC_BACKUP, STATE = os.path.join(BACKUP, 'arc_put'), os.path.join(BACKUP, 'installed.json')
H_TROPHY_SKULLS, H_SKULL_KEY, H_TROPHY_FILE = 0xF089B24F, 0x3B03F508, 0xF85849B4
SUFFIXES = ('', '_holed_1', '_holed_2')
ICON = 'skull_alligator.png'
COYOTE_BOUNDS_Y, COYOTE_CENTRE_Z = -0.002, 0.044         # the coyote skull's base and middle: the mounts fit it

root = sys.argv[1]
ARCHIVES = os.path.join(root, 'game', 'archives')
SERVER = os.path.join(root, 'server')


def archive_state():
    return {os.path.basename(t): [hashlib.sha1(open(t, 'rb').read()).hexdigest(), os.path.getsize(t[:-4] + '.arc')]
            for t in glob.glob(os.path.join(ARCHIVES, '*.tab'))}


def entry(name):
    for tab in glob.glob(os.path.join(ARCHIVES, '*.tab')):
        raw = open(tab, 'rb').read()
        for i in range((len(raw) - 4) // 16):
            h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
            if h == name_hash(name):
                with open(tab[:-4] + '.arc', 'rb') as f:
                    f.seek(off)
                    return f.read(size)
    sys.exit(f'{name} not found in the archives')


# ---------------------------------------------------------------- the model and its textures
def mesh():
    """The skull in game axes: muzzle towards -z, y up, LENGTH long."""
    d = np.load(SOURCE)
    b = d['xyz']                                          # Blender: muzzle towards -y, z up
    xyz = np.stack([-b[:, 0], b[:, 2], b[:, 1]], axis=1)  # a rotation: the triangles keep their winding
    xyz *= LENGTH / np.ptp(xyz[:, 2])
    xyz[:, 0] -= (xyz[:, 0].min() + xyz[:, 0].max()) / 2
    xyz[:, 1] += COYOTE_BOUNDS_Y - xyz[:, 1].min()
    xyz[:, 2] += COYOTE_CENTRE_Z - (xyz[:, 2].min() + xyz[:, 2].max()) / 2
    return xyz, d['uv'], d['faces']


def model(template_rbm, textures):
    """Our mesh in the coyote skull's model layout (block type and header, one bone: the coyote vertices')."""
    t = open(template_rbm, 'rb').read()
    _, vstart, _, _, bstart, _, _, _ = rbm_write.blocks(t)[0]
    batches, _, _, count = struct.unpack_from('<4I', t, bstart)
    palette = [x for x in struct.unpack_from(f'<{count}h', t, bstart + 16) if x >= 0]
    local0 = t[vstart + 16:vstart + 20]
    xyz, uv, faces = mesh()
    n = len(xyz)
    weights = np.zeros((n, 4))
    weights[:, 0] = 1
    local = np.zeros((n, 4), int)
    local[:] = [local0[0], 0, 0, 0]
    return rbm_write.build(template_rbm, textures, xyz, uv, faces, weights, local, palette)


def texture_names(rbm):
    """The 8 texture slots of the first block."""
    p = rbm_write.blocks(rbm)[0][0] + 4 + 29
    out = []
    for _ in range(8):
        size = struct.unpack_from('<I', rbm, p)[0]
        out.append(rbm[p + 4:p + 4 + size].decode('latin-1'))
        p += 4 + size
    return out


def noise(size, cells, rng):
    img = Image.fromarray((rng.random((cells, cells)) * 255).astype(np.uint8))
    return np.asarray(img.resize((size, size), Image.BICUBIC), float) / 255


def bone(variant, size=1024):
    """Dry bone: warm ivory with large stains and fine pores; 'old' browner, 'decorated' whiter."""
    rng = np.random.default_rng(11)
    base = {'new': (212, 200, 172), 'old': (170, 142, 100), 'decorated': (232, 228, 214)}[variant]
    stain = {'new': (150, 122, 86), 'old': (96, 70, 46), 'decorated': (188, 176, 150)}[variant]
    broad = 0.6 * noise(size, 7, rng) + 0.4 * noise(size, 23, rng)
    broad = np.clip((broad - 0.42) * 2.2, 0, 1)[..., None]
    img = np.array(base, float) * (1 - broad) + np.array(stain, float) * broad
    img *= (0.9 + 0.2 * noise(size, 128, rng))[..., None]
    pores = noise(size, 400, rng)
    img *= np.where(pores > 0.74, 0.82, 1.0)[..., None]
    # the strip u > 0.91 is the teeth's (source/skull/export.py): smoother and lighter enamel
    strip = int(size * 0.91)
    enamel = {'new': (231, 224, 201), 'old': (190, 168, 124), 'decorated': (244, 241, 230)}[variant]
    img[:, strip:] = np.array(enamel, float) * (0.9 + 0.2 * noise(size, 40, rng))[:, strip:, None]
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def dds_like(original, img):
    """`img` encoded like the original texture: same header (size, format, mip count), new pixels in every level."""
    height, width = struct.unpack_from('<II', original, 12)
    mips = max(1, struct.unpack_from('<I', original, 28)[0])
    fourcc = original[84:88].decode('ascii')
    out = bytearray(original[:128])
    for level in range(mips):
        w, h = max(1, width >> level), max(1, height >> level)
        small = img.resize((w, h), Image.LANCZOS)
        pad = Image.new(small.mode, (max(4, w), max(4, h)))
        pad.paste(small.resize(pad.size, Image.NEAREST))
        buf = io.BytesIO()
        pad.convert('RGBA' if fourcc != 'DXT1' else 'RGB').save(buf, 'DDS', pixel_format=fourcc)
        out += buf.getvalue()[128:]
    assert len(out) == len(original), (len(out), len(original), fourcc)
    return bytes(out)


def texture(name, original):
    variant = 'decorated' if 'decorated' in name else 'old' if '_old_' in name else 'new'
    if name.endswith('_dif.dds'):
        return dds_like(original, bone(variant))
    flat = Image.open(io.BytesIO(original)).convert('RGBA')                   # nrm / mpm: the coyote's mean, flat
    mean = tuple(int(v) for v in np.asarray(flat).reshape(-1, 4).mean(0))
    return dds_like(original, Image.new('RGBA', (256, 256), mean))


# ---------------------------------------------------------------- game files
def own(name):
    return name.replace('coyote_skull', 'alligator_skull').replace('skull_coyote', 'skull_alligator')


def exact_string(blob, old, new):
    o, n = old.encode(), new.encode()
    return blob.replace(b'\x03' + struct.pack('<H', len(o)) + o, b'\x03' + struct.pack('<H', len(n)) + n)


def build_game(species_id):
    os.makedirs(BUILD, exist_ok=True)
    mapping = [('Characters\\Coyote\\', 'Characters\\alligator\\'), ('characters\\coyote\\', 'characters\\alligator\\'),
               ('Characters/coyote/', 'Characters/alligator/'), ('coyote_skull', 'alligator_skull'),
               ('skull_coyote', 'skull_alligator'), ('s_4_holed', f's_{species_id}_holed')]
    outputs = []
    for suffix in SUFFIXES:
        out = []
        for name, data in sarc.read(entry(f'skull_coyote{suffix}.eez')):
            if name.endswith('.rbm'):
                template = os.path.join(BUILD, 'coyote_template.rbm')
                open(template, 'wb').write(data)
                data = model(template, [own(t) for t in texture_names(data)])
                assert b'coyote' not in data.lower()
                open(os.path.join(BUILD, own(name)), 'wb').write(data)
            elif name.endswith('.dds'):
                data = texture(name, data) if 'coyote' in name else data
            elif name.endswith('.lod'):
                for old, new in mapping:
                    data = data.replace(old.encode(), new.encode())
            elif name.endswith(('.epe', '.trophy')):
                data, _ = retarget(data, mapping)
                # event references t{<entity>({GUID})} name existing game entities: keep them
                data, _ = retarget(data, [('t{skull_alligator', 't{skull_coyote')])
                if name.endswith('.trophy'):
                    data = exact_string(exact_string(data, 'coyote', 'alligator'), 's_4', f's_{species_id}')
                assert b'coyote' not in data.lower().replace(b't{skull_coyote', b''), f'coyote left in {name}'
            out.append([own(name), data])
        # textures first: a model listed before its textures shows pink
        out.sort(key=lambda f: not f[0].endswith('.dds'))
        path = os.path.join(BUILD, f'skull_alligator{suffix}.eez')
        open(path, 'wb').write(sarc.compress(sarc.write(out)))
        outputs.append((f'skull_alligator{suffix}.eez', path))

    ti = P.read(entry('trophy_item.bin'))
    skulls = next(e for k, e in dict(next(e for k, e in ti if k == 4))[H_TROPHY_SKULLS] if k == 4)
    order = {name_hash(f'trophy_skull_{i}'): i for i in range(len(skulls) + 8)}
    kept = [n for h, n in sorted(skulls, key=lambda kv: order[kv[0]])
            if not (P.get_prop(n, H_SKULL_KEY) or '').startswith(f's_{species_id}')]
    by_key = {P.get_prop(n, H_SKULL_KEY): n for n in kept}
    for suffix in SUFFIXES:
        node = copy.deepcopy(by_key[f's_4{suffix}'])
        for kind, props in node:
            if kind == 5:
                props[:] = [P.prop_str(H_SKULL_KEY, f's_{species_id}{suffix}') if e[0] == H_SKULL_KEY else
                            P.prop_str(H_TROPHY_FILE, f'exported\\items\\skull_alligator{suffix}.ee')
                            if e[0] == H_TROPHY_FILE else e for e in props]
        kept.append(node)
    skulls[:] = sorted(((name_hash(f'trophy_skull_{i}'), n) for i, n in enumerate(kept)), key=lambda kv: kv[0])
    path = os.path.join(BUILD, 'trophy_item.bin')
    open(path, 'wb').write(P.write(ti))
    outputs.append(('trophy_item.bin', path))
    return outputs


def render(png, size, yaw, pitch):
    tex = os.path.join(BUILD, 'bone.png')
    bone('new').save(tex)
    subprocess.run([sys.executable, os.path.join(TOOLS, 'render_rbm.py'),
                    os.path.join(BUILD, 'alligator_skull_lod1-a.rbm'), tex, png, '--size', str(size), '--yaw', str(yaw),
                    '--pitch', str(pitch)], check=True, capture_output=True)


# ---------------------------------------------------------------- server and web pages
def server_side(species_id, remove):
    import web
    TAG = 'before_alligator_skull'

    def load(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    def save(path, data):
        if not os.path.exists(f'{path}.{TAG}'):
            shutil.copy2(path, f'{path}.{TAG}')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    entry_ = {'define': slot.DEFINE, 'icon_url': ICON}
    clean = lambda items: [c for c in items if c.get('define') != slot.DEFINE]
    path = os.path.join(SERVER, 'profile', 'json_lodge_catalog_skull.json')
    cat = clean(load(path))
    save(path, sorted(cat + ([] if remove else [entry_]), key=lambda c: c['define']))

    def mounts(slots, count=True):
        n = 0
        for s in slots:
            if 'skulls' not in s:
                continue
            others = [d for d in s['skulls'] if d != slot.DEFINE]
            if not remove and others:
                s['skulls'] = sorted(others + [slot.DEFINE])
                n += 1
            else:
                s['skulls'] = others
        return n

    path = os.path.join(SERVER, 'profile', 'json_lodge_slot_types.json')
    slots = load(path)
    n = mounts(slots)
    save(path, slots)
    path = os.path.join(SERVER, 'served', 'lodge_catalogue.json')
    served = load(path)
    served['skull'] = sorted(clean(served['skull']) + ([] if remove else [entry_]), key=lambda c: c['define'])
    mounts(served['slot_animal'])
    save(path, served)

    webroot = os.path.join(SERVER, 'webroot')
    changed = 0
    for rel in web.BUNDLES:
        path = os.path.join(webroot, *rel.split('/'))
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8', newline='') as f:
            text = f.read()
        found = re.search(r'HUNTER_SKULL_SPECIES:\[([0-9,]*)\]', text)
        if not found:
            continue
        ids = [int(x) for x in found.group(1).split(',') if int(x) != species_id]
        if not remove:
            ids.append(species_id)
        if not os.path.exists(f'{path}.{TAG}'):
            shutil.copy2(path, f'{path}.{TAG}')
        text = text[:found.start()] + f'HUNTER_SKULL_SPECIES:[{",".join(map(str, ids))}]' + text[found.end():]
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
        changed += 1
    web.add_param(os.path.join(webroot, 'www.thehunter.com', 'index.html'), 'gatorskull=1')

    icon = os.path.join(webroot, 'static.thehunter.com', 'static', 'img', 'lodge', 'skulls', ICON)
    if remove:
        if os.path.exists(icon):
            os.remove(icon)
    else:
        raw = os.path.join(BUILD, 'icon_raw.png')
        render(raw, 1024, -50, -30)           # negative pitch = seen from above
        img = Image.open(raw).convert('RGBA')
        img = img.crop(img.getchannel('A').point(lambda v: 255 if v > 20 else 0).getbbox())
        img.thumbnail((232, 232), Image.LANCZOS)
        out = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
        out.paste(img, ((256 - img.width) // 2, (256 - img.height) // 2))
        out.save(icon)
    print(f'  server: skull {"removed" if remove else f"on {n} mounts"}, {changed} web script(s)')


def main():
    species_id = slot.species_id(root)
    if '--undo' in sys.argv:
        if not os.path.exists(STATE):
            sys.exit('nothing to undo')
        if json.load(open(STATE)) != archive_state():
            sys.exit('the archives changed since the skull was installed (another mod?): not undoing, nothing changed')
        subprocess.run([sys.executable, os.path.join(TOOLS, 'arc_put.py'), '--undo', ARCHIVES, ARC_BACKUP], check=True)
        server_side(species_id, remove=True)
        shutil.rmtree(BACKUP)
        print('alligator skull removed')
        return
    if '--build' not in sys.argv and os.path.exists(BACKUP):
        sys.exit(f'already installed (or a half run left {BACKUP}): run --undo first')
    outputs = build_game(species_id)
    print(f'  built {len(outputs)} files for species id {species_id}')
    if '--build' in sys.argv:
        for view, yaw, pitch in (('side', -90, 0), ('quarter', -45, -30), ('top', 0, -89)):
            render(os.path.join(BUILD, f'preview_{view}.png'), 600, yaw, pitch)
        return
    os.makedirs(BACKUP)
    args = [sys.executable, os.path.join(TOOLS, 'arc_put.py'), ARCHIVES, ARC_BACKUP]
    for name, path in outputs:
        args += [name, path]
    subprocess.run(args, check=True)
    json.dump(archive_state(), open(STATE, 'w'))
    server_side(species_id, remove=False)
    print('Alligator skull trophy installed')


if __name__ == '__main__':
    main()
