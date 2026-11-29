"""Alligator trophy and pose pack, server side (called by apply.py; game side: trophy.py).

- lodge: catalogue entry AMERICAN_ALLIGATOR (slot.DEFINE) with its icons, the large platform, the full body platform and both wall plaques
  accept it;
  trophies taxidermied before get their species define; the T_REX slot's entries of the old installs are taken out;
- pose pack item 1233 (only with patch_poses.py: the exe has no pose packs above id 60) (copy of the coyote pack 1078, 150 gm$): catalogue, connect blobs, translations, shop, one in
  the inventory, shop picture;
- pictures: lodge icons rendered from the model, shop picture from the owner's screenshots; kill page, skills and
  statistics pictures: web.py.
Each changed file is saved once as <file>.before_alligator_trophy. remove() takes the entries out again (the files are
not restored whole: later changes by other mods stay).

usage: python lodge_server.py "<theHunter>" [--undo]   (apply.py runs it; server and launcher closed)
"""
import copy, glob, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import species_names
import slot

DEFINE, NAME, OLD_DEFINE = slot.DEFINE, slot.NAME_EN, slot.OLD_DEFINE
PACK, COYOTE_PACK, COYOTE_ID = 1233, 1078, 4
PACK_DEFINE, PACK_IMAGE = 'TROPHY_SHOT_POSE_AMERICAN_ALLIGATOR', 'ts_alligator_v3'   # new name per picture change
SLOT_ICONS = ('platform_large.png', 'full_body_platform.png', 'wall_plaque_large.png', 'wall_plaque_small.png')
ICONS = {0: 'american_alligator_male_common.png', 1: 'american_alligator_female_common.png'}
TAG = 'before_alligator_trophy'


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(path, data, compact=False):
    if os.path.exists(path) and not os.path.exists(f'{path}.{TAG}'):
        shutil.copy2(path, f'{path}.{TAG}')
    with open(path, 'w', encoding='utf-8') as f:
        if compact:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
        else:
            json.dump(data, f, ensure_ascii=False, indent=1)


def pictures(server):
    """Lodge icons (head and shoulders) and the shop picture (4 photos of the 4 poses), from build/trophy; shop picture: pack_picture()."""
    from PIL import Image
    work = os.path.join(HERE, 'build', 'trophy')
    rbm, skel, tex = (os.path.join(work, n) for n in ('model.rbm', 'model.skeleton', 'common.dds'))

    img = os.path.join(server, 'webroot', 'static.thehunter.com', 'static', 'img')
    import web
    icon = web.profile(rbm, skel, os.path.join(HERE, 'build', 'clips', 'a_wolverine_idle.ban'), tex, work)
    os.makedirs(os.path.join(img, 'lodge', 'animals'), exist_ok=True)
    for name in ICONS.values():
        icon.save(os.path.join(img, 'lodge', 'animals', name))
    os.makedirs(os.path.join(img, 'items', '256'), exist_ok=True)
    sheet = pack_picture()
    sheet.save(os.path.join(img, 'items', '256', PACK_IMAGE + '.png'))
    sheet.save(os.path.join(work, 'shop_picture.png'))


def pack_picture():
    """Shop / inventory picture of the pose pack: four tilted photos like the other packs, cut from the owner's in-game
    screenshots (./pose_pack_screenshots, 2026-11-27). Each: (file, centre of the animal, crop width)."""
    from PIL import Image
    shots = [('pose_mouth_open.webp', (820, 430), 1180), ('pose_walking.webp', (815, 465), 1150),
             ('pose_head_up.webp', (885, 500), 1420), ('pose_lying.webp', (955, 665), 1180)]
    icon = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    spots = [((4, 6), -7), ((130, 4), 6), ((6, 130), 5), ((128, 128), -6)]
    for (name, (cx, cy), width), ((x, y), tilt) in zip(shots, spots):
        shot = Image.open(os.path.join(HERE, 'pose_pack_screenshots', name)).convert('RGBA')
        height = round(width * 80 / 104)
        box = (cx - width // 2, cy - height // 2, cx + width // 2, cy + height // 2)
        scene = shot.crop(box).resize((104, 80), Image.LANCZOS)
        photo = Image.new('RGBA', (116, 104), (250, 250, 248, 255))          # white print border
        photo.paste(scene, (6, 6))
        photo = photo.rotate(tilt, resample=Image.BICUBIC, expand=True)
        shadow = Image.new('RGBA', photo.size, (0, 0, 0, 70))
        icon.paste(shadow, (x + 3, y + 3), photo)
        icon.alpha_composite(photo, (x, y))
    return icon


def apply(server, remove=False, species_id=None, poses=False):
    """remove: take everything out; poses: the pose pack item too (theHunter.exe patched by patch_poses.py)."""
    assert remove or species_id is not None
    served, profile = os.path.join(server, 'served'), os.path.join(server, 'profile')
    S = lambda name: os.path.join(served, name)
    Pf = lambda name: os.path.join(profile, name)

    # ---- lodge
    cat = [c for c in load(Pf('json_lodge_catalog_animal.json')) if c.get('define') not in (DEFINE, OLD_DEFINE)]
    if not remove:
        cat.append({'define': DEFINE, 'icons': [{'gender': g, 'url': u} for g, u in sorted(ICONS.items())]})
        cat.sort(key=lambda c: c['define'])
    save(Pf('json_lodge_catalog_animal.json'), cat)
    slots = load(Pf('json_lodge_slot_types.json'))
    n_slots = 0
    for slot_type in slots:
        animals = [a for a in slot_type.get('animals', []) if a not in (DEFINE, OLD_DEFINE)]
        if not remove and slot_type.get('icon_url') in SLOT_ICONS:
            animals = sorted(animals + [DEFINE])
            n_slots += 1
        if 'animals' in slot_type:
            slot_type['animals'] = animals
    save(Pf('json_lodge_slot_types.json'), slots)
    assert remove or n_slots == len(SLOT_ICONS), n_slots
    trophies = load(Pf('json_v2_trophies.json'))
    fixed = 0
    for t in trophies:
        if t.get('species') == species_id and not remove and t.get('species_define') != DEFINE:
            t['species_define'] = DEFINE
            fixed += 1
    if fixed:
        save(Pf('json_v2_trophies.json'), trophies)

    # ---- pose pack item
    remove_pack = remove or not poses
    ref = load(S('item_reference.json'))
    pack = copy.deepcopy(ref[str(COYOTE_PACK)])
    pack.update(item_id=PACK, define=PACK_DEFINE, variationName=NAME, image=PACK_IMAGE,
                description=pack['description'].replace('Coyote', NAME))
    ref.pop(str(PACK), None)
    if not remove_pack:
        ref[str(PACK)] = pack
    save(S('item_reference.json'), ref)
    for blob_name in ('connect_blob.fresh.json', 'connect_blob.loaded.json', 'connect_blob.json'):
        if not os.path.exists(S(blob_name)):
            continue
        blob = load(S(blob_name))
        items = blob.get('items_locale') or []
        src = next((i for i in items if i.get('item_id') == COYOTE_PACK), None)
        if src:
            items[:] = [i for i in items if i.get('item_id') != PACK]
            if not remove_pack:
                e = copy.deepcopy(src)
                e.update({k: v for k, v in pack.items() if k in e})
                items.append(e)
            save(S(blob_name), blob)
    names = {}
    for col, fname in species_names.WEB_FILES.items():
        m = re.match(r'offline_(.*)\.js$', fname)
        names[m.group(1) if m else 'en_US'] = species_names.NAMES[slot.KEY][species_names.LOC_COLUMNS.index(col)]
    for path in sorted(glob.glob(S(os.path.join('lang', '*_*.json')))):
        data = load(path)
        items = data['overlay']['items']
        if str(COYOTE_PACK) not in items:
            continue
        had = items.pop(str(PACK), None)
        if not remove_pack and data.get('locale') in names:
            tr = copy.deepcopy(items[str(COYOTE_PACK)])
            coyote = data['overlay']['species'].get(str(COYOTE_ID), {}).get('name')
            tr['variationname'] = names[data['locale']]
            if coyote and tr.get('description'):
                tr['description'] = tr['description'].replace(coyote, names[data['locale']])
            items[str(PACK)] = tr
        if str(PACK) in items or had is not None:
            save(path, data, compact=True)
    inv = load(Pf('json_inventory.json'))
    if remove_pack:
        inv['items'] = [it for it in inv['items'] if it['item_id'] != PACK]
    elif not any(it['item_id'] == PACK for it in inv['items']):
        guid = max(int(it['guid']) for it in inv['items']) + 1
        inv['items'].append({'guid': str(guid), 'item_id': PACK, 'metadata': {}, 'slot': 0, 'units': None})
    inv['infos'] = [i for i in inv['infos'] if i.get('item_id') != PACK]
    if not remove_pack:
        inv['infos'].append({k: pack.get(k) for k in (
            'item_id', 'name', 'variationName', 'define', 'description', 'image', 'cat', 'group', 'type',
            'client_type', 'allowedSlots', 'allowedCombinationSlots', 'capacity', 'weight', 'units', 'fitItems')})
    save(Pf('json_inventory.json'), inv)

    def shop(items):
        src = next((i for i in items if isinstance(i, dict) and i.get('id') == COYOTE_PACK and 'notbuyable' in i), None)
        if not src:
            return 0
        items[:] = [i for i in items if not (isinstance(i, dict) and i.get('id') == PACK)]
        if remove_pack:
            return 0
        e = copy.deepcopy(src)
        e.update(id=PACK, define=PACK_DEFINE, image=PACK_IMAGE, variationname=NAME,
                 description=e['description'].replace('Coyote', NAME))
        items.append(e)
        return 1

    boot = load(S('application_bootstrap.json'))
    added = shop(boot['items'])
    path = S('application_bootstrap.json')          # written like the other mods do (plain json.dump)
    if not os.path.exists(f'{path}.{TAG}'):
        shutil.copy2(path, f'{path}.{TAG}')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(boot, f)
    ls = load(S('localstorage_dump.json'))
    store = json.loads(ls['jStorage'])
    added += sum(shop(v) for v in store.values() if isinstance(v, list))
    ls['jStorage'] = json.dumps(store, separators=(',', ':'))
    save(S('localstorage_dump.json'), ls)
    if not remove:
        pictures(server)
        import web
        web.apply(server, species_id)
    print(f'  server: lodge {"entries removed" if remove else f"catalogue + {n_slots} slot types, {fixed} record(s)"}, '
          f'pose pack {PACK} ' + ('removed' if remove_pack else f'({added} shop list(s))'))


if __name__ == '__main__':
    import patch_poses
    _id = None if '--undo' in sys.argv else slot.species_id(sys.argv[1])
    apply(os.path.join(sys.argv[1], 'server'), remove='--undo' in sys.argv, species_id=_id,
          poses=_id is not None and patch_poses.patched_for(sys.argv[1]) == _id)
