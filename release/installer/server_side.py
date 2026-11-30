"""Server side of the American Alligator mod (standard library only): server data, web pages and profile entries.

Release copy of the developer scripts (mods/crocodile_test/apply.py, mods/alligator/lodge_server.py, web.py, skull.py,
clues.py, missions.py), written to work on any Reloaded install: with or without the Wolverine & Mandarin Duck mod,
at whatever species id the game gives the alligator. Pictures come ready-made in the package (web/), the score
tables baked by build_package.py (server_data.json): no picture or maths library is needed.

Every served and web file is saved once by track.Tracker (original + fingerprint): uninstall puts the originals back.
Profile files (the player's hunting data) are never restored: remove_profile() takes the mod's entries out of them.
"""
import copy, glob, json, os, re, shutil

import missions as M
import slot
import species_names
from lzstring_utf16 import compress_raw, decompress_raw

HERE = os.path.dirname(os.path.abspath(__file__))
KEY, DEFINE, NAME_EN = slot.KEY, slot.DEFINE, slot.NAME_EN
NAMES = species_names.NAMES[KEY]

SOURCE_ID, SOURCE_KEY = 5, 'feral_hog'      # herd template, senses, licence, skills
POLAR_BEAR = 30                              # its ethical ammo (big game, bows included)
COYOTE = 4                                   # score sheet layout, pose pack template
HERD_KEY, HERD_INDEX = 'mod_crocodile_test_rougarou', 609
HERD_GROUP, HERD_RANDOM = (9, 15), (3, 3)    # 24 alone + 3 pairs
PAIR = {'min_group_size': 2, 'max_group_size': 2, 'average_group_size': 2,
        'max_males_in_group': 1, 'max_females_in_group': 1}
SENSES = {'hearing_threat_incr': 80, 'smell_threat_incr': 90, 'vision_threat_incr': 80}
RANK_ID, ACH_ID = 122, 192
RANK_ICON = 'animals/american_alligator_v3.png'
PACK, COYOTE_PACK = 1233, 1078
PACK_DEFINE, PACK_IMAGE = 'TROPHY_SHOT_POSE_AMERICAN_ALLIGATOR', 'ts_alligator_v3'
LODGE_ICONS = {0: 'american_alligator_male_common.png', 1: 'american_alligator_female_common.png'}
SLOT_ICONS = ('platform_large.png', 'full_body_platform.png', 'wall_plaque_large.png', 'wall_plaque_small.png')
SKULL_ICON = 'skull_alligator.png'
BUNDLES = ['static.thehunter.com/static/built/js/web/e476604af9863307edec578ba930e7ef_compiled_web.min.js',
           'www.thehunter.com/static/app/3.0.81/web.js', 'www.thehunterbeta.com/static/app/3.0.62/web.js',
           'www.thehunterbeta.com/static/app/3.0.62/client.js']
CACHE_PARAM = 'alligator=1'
PACKAGED_ID = 61                             # the id in the shipped picture names (web/)
PROFILE_FILES = ['json_achievements.json', 'json_skills.json', 'json_skills_web.json',
                 'json_lodge_catalog_animal.json', 'json_lodge_catalog_skull.json', 'json_lodge_slot_types.json',
                 'json_inventory.json', 'json_missions.json', 'json_v2_trophies.json']


def pad(lst, index, filler):
    while len(lst) <= index:
        lst.append(copy.deepcopy(filler))


def locale_names():
    """{web locale ('en_US', 'fr_FR'...): the alligator's name}."""
    out = {}
    for col, fname in species_names.WEB_FILES.items():
        m = re.match(r'offline_(.*)\.js$', fname)
        out[m.group(1) if m else 'en_US'] = NAMES[species_names.LOC_COLUMNS.index(col)]
    return out


class Server:
    def __init__(self, root, tracker, log, species_id, poses, package):
        self.root, self.tracker, self.log = root, tracker, log
        self.sid, self.poses, self.package = species_id, poses, package
        self.server = os.path.join(root, 'server')
        self.served = os.path.join(self.server, 'served')
        self.profile = os.path.join(self.server, 'profile')
        self.webroot = os.path.join(self.server, 'webroot')
        with open(os.path.join(package, 'server_data.json'), encoding='utf-8') as f:
            self.data = json.load(f)

    # ------------------------------------------------------------------------------------------------ files
    def S(self, *parts):
        return os.path.join(self.served, *parts)

    def load(self, path):
        """Read a file the mod is about to change (the tracker first puts it back to its original)."""
        self.tracker.before_change(path)
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def save(path, data, compact=False):
        with open(path, 'w', encoding='utf-8') as f:
            if compact:
                json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
            else:
                json.dump(data, f, ensure_ascii=False, indent=1)

    def read_text(self, path):
        self.tracker.before_change(path)
        with open(path, encoding='utf-8', newline='') as f:
            return f.read()

    @staticmethod
    def write_text(path, text):
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)

    # ------------------------------------------------------------------------------------------------ install
    def install(self):
        self._ref = self.load(self.S('item_reference.json'))       # the pose pack item is built from the coyote's
        self.populations()
        self.connect_blobs()
        self.scores()
        self.names_and_lists()
        self.score_sheet()
        self.small_files()
        self.web()
        self.add_profile()

    def populations(self):
        pops = self.load(self.S('populations.json'))
        rou = pops['6']
        if rou.get('name') != 'Rougarou Bayou':
            raise SystemExit('ERROR: server\\served\\populations.json has no Rougarou Bayou at its usual place')
        hog = next(x for x in rou['populations'] if x['animal'] == SOURCE_KEY)
        herd = copy.deepcopy(hog)
        herd.update(key=HERD_KEY, index=HERD_INDEX, animal=KEY, density_map=KEY)
        g = herd['groups'][0]
        g['males'], g['females'] = HERD_GROUP
        herd['random_groups']['males'], herd['random_groups']['females'] = HERD_RANDOM
        herd['random_groups'].update(PAIR)
        rou['populations'] = [x for x in rou['populations'] if x['key'] != HERD_KEY and x['animal'] != KEY]
        if any(x['index'] == HERD_INDEX for x in rou['populations']):
            raise SystemExit(f'ERROR: population index {HERD_INDEX} is already used at Rougarou Bayou (another mod)')
        rou['populations'] = sorted(rou['populations'] + [herd], key=lambda x: x['index'])
        rou['animals'] = sorted(set(rou['animals']) | {KEY})
        self.save(self.S('populations.json'), pops)
        self.log(f'  Rougarou Bayou: {sum(HERD_GROUP) + sum(HERD_RANDOM)} alligators')

    def connect_blobs(self):
        n = 0
        for name in ('connect_blob.json', 'connect_blob.fresh.json', 'connect_blob.loaded.json'):
            path = self.S(name)
            if not os.path.exists(path):
                continue
            blob = self.load(path)
            sid = self.sid
            species = [s for s in blob['species'] if s.get('variant_id') != sid]
            src = next(s for s in species if s.get('variant_id') == SOURCE_ID)
            have = {s.get('variant_id') for s in species}
            for i in range(61, sid):         # ids from 61 below the alligator's that no mod filled: copies of the hog
                if i not in have:
                    species.append(dict(copy.deepcopy(src), variant_id=i))
            mine = dict(copy.deepcopy(src), variant_id=sid)
            mine['ai'].update(SENSES)
            species.append(mine)
            species.sort(key=lambda s: s.get('variant_id', 0))
            blob['species'] = species
            pad(blob['ethical'], sid, [])
            blob['ethical'][sid] = list(blob['ethical'][POLAR_BEAR])
            for kind in ('hearing', 'smell', 'vision'):
                pad(blob['global'][kind], sid, blob['global'][kind][SOURCE_ID])
                blob['global'][kind][sid] = copy.deepcopy(blob['global'][kind][SOURCE_ID])
            pad(blob['spawn_licenses'], sid, blob['spawn_licenses'][SOURCE_ID])
            blob['spawn_licenses'][sid] = copy.deepcopy(blob['spawn_licenses'][SOURCE_ID])
            for kind in ('spotting', 'tracking'):
                pad(blob['skills'][kind], sid, blob['skills'][kind][SOURCE_ID])
                blob['skills'][kind][sid] = copy.deepcopy(blob['skills'][kind][SOURCE_ID])
            rows = blob.get('species_ammo') or []
            src_ammo = next((r for r in rows if r['species_id'] == str(SOURCE_ID)), None)
            if src_ammo:
                rows[:] = [r for r in rows if r['species_id'] != str(sid)] + [dict(copy.deepcopy(src_ammo),
                                                                                   species_id=str(sid))]
            items = blob.get('items_locale') or []
            pack_src = next((i for i in items if i.get('item_id') == COYOTE_PACK), None)
            items[:] = [i for i in items if i.get('item_id') != PACK]
            if self.poses and pack_src:
                e = copy.deepcopy(pack_src)
                e.update({k: v for k, v in self.pack_item().items() if k in e})
                items.append(e)
            self.save(path, blob)
            n += 1
        self.log(f'  {n} connect blobs: species {self.sid} (senses, licence, ethical ammunition)')

    def scores(self):
        d, sid = self.data, self.sid
        path = self.S('species_score_ranges.json')
        ranges = [r for r in self.load(path) if r['species_id'] != sid]
        ranges.append(dict(d['score_range'], species=NAME_EN, species_id=sid))
        ranges.sort(key=lambda r: r['species_id'])
        self.save(path, ranges)
        path = self.S('species_score_quantiles.json')
        quant = self.load(path)
        quant[str(sid)] = d['score_quantiles']
        self.save(path, quant)
        path = self.S('harvest_payout_table.json')
        payout = self.load(path)
        payout[f'({sid}, None)'] = d['payout']
        self.save(path, payout)

    def pack_item(self, ref=None):
        ref = ref or self._ref
        if str(COYOTE_PACK) not in ref:
            raise SystemExit('ERROR: the server has no coyote pose pack item (served/item_reference.json)')
        pack = copy.deepcopy(ref[str(COYOTE_PACK)])
        pack.update(item_id=PACK, define=PACK_DEFINE, variationName=NAME_EN, image=PACK_IMAGE,
                    description=pack['description'].replace('Coyote', NAME_EN))
        return pack

    # rank, achievement, species entry
    def achievement(self, group):
        return {'category': 0, 'group': group, 'description': '%d American Alligator harvested in the EHR.',
                'triggers': [1, 25, 100, 250, 500, 1000], 'icon_url': f'0/{self.sid}_90_v3.png',
                'title': '%d American Alligator', 'group_title': NAME_EN, 'value': f'animal.{DEFINE}.ethical_kills',
                'steam_prefix': f'ANIMAL_{DEFINE}_', 'difficulty': None, 'titles': [], 'steam_triggers': [250],
                'type': 'incremental', 'id': ACH_ID, 'hidden': None, 'conditions': None, 'category_title': 'Animals'}

    def rank_and_achievement(self, ranks, achievements, categories):
        value = f'animal.{DEFINE}.ethical_kills'
        ranks['1']['ranks'][str(RANK_ID)] = {
            'description': '%d American Alligator rank in the EHR.', 'title': NAME_EN, 'icon_url': RANK_ICON,
            'value': value, 'type': 'incremental', 'id': RANK_ID}
        others = [a for k, a in achievements.items() if k != str(ACH_ID)]
        group = next((a['group'] for a in others if a['value'] == value), None)
        if group is None:
            group = max(a['group'] for a in others) + 1
        achievements[str(ACH_ID)] = self.achievement(group)
        if ACH_ID not in categories['0']['achievements']:
            categories['0']['achievements'].append(ACH_ID)
        self.ach_group = group

    def species_list(self, lst, ammo):
        entry = {'short': KEY, 'id': self.sid, 'name': NAME_EN, 'define': DEFINE}
        if ammo is not None:
            entry = dict(ethicalAmmo=list(ammo), **entry)
        out = [s for s in lst if s.get('id') != self.sid and s.get('short') != KEY]
        at = next((i + 1 for i, s in enumerate(out) if s.get('id') == self.sid - 1), len(out))
        out.insert(at, entry)
        return out

    def shop(self, items):
        src = next((i for i in items if isinstance(i, dict) and i.get('id') == COYOTE_PACK and 'notbuyable' in i), None)
        if not src:
            return
        items[:] = [i for i in items if not (isinstance(i, dict) and i.get('id') == PACK)]
        if self.poses:
            e = copy.deepcopy(src)
            e.update(id=PACK, define=PACK_DEFINE, image=PACK_IMAGE, variationname=NAME_EN,
                     description=e['description'].replace('Coyote', NAME_EN))
            items.append(e)

    def names_and_lists(self):
        boot_path, ls_path = self.S('application_bootstrap.json'), self.S('localstorage_dump.json')
        boot = self.load(boot_path)
        polar_ammo = next(s for s in boot['species'] if s['id'] == POLAR_BEAR)['ethicalAmmo']
        self.rank_and_achievement(boot['ranks'], boot['achievements'], boot['achievement_categories'])
        boot['species'] = self.species_list(boot['species'], polar_ammo)
        self.shop(boot['items'])
        blob = self.load(self.S('connect_blob.fresh.json'))        # already changed by connect_blobs()
        mission_list, group = M.build(boot, blob['ethical'][self.sid], self.sid)
        clash = [m['id'] for m in boot['missions'] if m['id'] in M.IDS and m.get('title') not in
                 {x[0] for x in M.MISSIONS}]
        if clash:
            raise SystemExit(f'ERROR: mission ids {clash} are already used by another mod')
        boot['missions'] = [m for m in boot['missions'] if m['id'] not in M.IDS] + mission_list
        boot['mission_groups'] = [g for g in boot['mission_groups'] if g['id'] != M.GROUP] + [group]
        self.save(boot_path, boot, compact=True)

        ls = self.load(ls_path)
        store = json.loads(ls['jStorage'])
        for skey, value in store.items():
            if isinstance(value, dict) and isinstance(value.get('species'), list) and value['species'] \
                    and isinstance(value['species'][0], dict) and 'ethicalAmmo' in value['species'][0]:
                value['species'] = self.species_list(value['species'], polar_ammo)
            elif isinstance(value, list) and value and isinstance(value[0], dict) and 'ethicalAmmo' in value[0]:
                store[skey] = self.species_list(value, polar_ammo)
            elif isinstance(value, list):
                self.shop(value)
        if all(k in store for k in ('ranks', 'achievements', 'achievementCategories')):
            self.rank_and_achievement(store['ranks'], store['achievements'], store['achievementCategories'])
        if 'missions' in store:
            cached = [m for m in json.loads(decompress_raw(store['missions'])) if m['id'] not in M.IDS] + mission_list
            store['missions'] = compress_raw(json.dumps(cached, separators=(',', ':')))
        if 'missionGroups' in store:
            store['missionGroups'] = [g for g in store['missionGroups'] if g['id'] != M.GROUP] + [group]
        ls['jStorage'] = json.dumps(store, separators=(',', ':'))
        self.save(ls_path, ls, compact=True)

        path = self.S('species_catalogue.json')
        self.save(path, self.species_list(self.load(path), None), compact=True)

        names = locale_names()
        n = 0
        for path in sorted(glob.glob(self.S('lang', '*_*.json'))):
            data = self.load(path)
            if data.get('locale') not in names:
                continue
            overlay = data.setdefault('overlay', {})
            overlay.setdefault('species', {})[str(self.sid)] = {'name': names[data['locale']]}
            items = overlay.get('items') or {}
            items.pop(str(PACK), None)
            if self.poses and str(COYOTE_PACK) in items:
                tr = copy.deepcopy(items[str(COYOTE_PACK)])
                coyote = overlay['species'].get(str(COYOTE), {}).get('name')
                tr['variationname'] = names[data['locale']]
                if coyote and tr.get('description'):
                    tr['description'] = tr['description'].replace(coyote, names[data['locale']])
                items[str(PACK)] = tr
            self.save(path, data, compact=True)
            n += 1
        self.log(f'  names in {n} languages, rank {RANK_ID}, achievement {ACH_ID}, '
                 f'{len(mission_list)} missions ("{M.TITLE}")')

    def score_sheet(self):
        sheets = self.S('scoresheets')
        page = os.path.join(sheets, f'{self.sid}.html')
        html = self.read_text(os.path.join(sheets, f'{COYOTE}.html'))
        html = html.replace('<div class="species-title">Coyote</div>', f'<div class="species-title">{NAME_EN}</div>')
        html = html.replace('img/scoring/coyote.png', 'img/scoring/alligator_v3.png')
        html = re.sub(r'(<td class="scoresheet-label" rowspan="2">\s*)Weight', lambda m: m.group(1) + 'Length (cm)',
                      html, count=1)
        if 'Length (cm)' not in html or 'alligator_v3' not in html:
            raise SystemExit('ERROR: the coyote score sheet (served\\scoresheets\\4.html) is not the expected one')
        self.tracker.before_change(page)
        self.write_text(page, html)
        path = os.path.join(sheets, '_source.json')
        source = self.load(path)
        source[str(self.sid)] = dict(copy.deepcopy(source[str(COYOTE)]), species=self.sid, variant=self.sid)
        self.save(path, source)

    def small_files(self):
        # pose pack item (only with the pose patch)
        path = self.S('item_reference.json')
        ref = self._ref
        ref.pop(str(PACK), None)
        if self.poses:
            ref[str(PACK)] = self.pack_item(ref)
        self.save(path, ref)
        # clue categories (mission objectives "ID tracks / droppings")
        path = self.S('clue_types.json')
        clues = [c for c in self.load(path) if not c['name'].startswith('alligator_')]
        clues += [{'name': n, 'track_type': t, 'category_id': ci, 'category': c}
                  for n, t, ci, c in self.data['clue_types']]
        self.save(path, clues)
        # lodge catalogue of new profiles
        path = self.S('lodge_catalogue.json')
        if os.path.exists(path):
            cat = self.load(path)
            self.lodge_lists(cat.get('animal'), cat.get('skull'), cat.get('slot_animal'), remove=False)
            self.save(path, cat)

    # ------------------------------------------------------------------------------------------------ web
    def web(self):
        img = os.path.join(self.webroot, 'static.thehunter.com', 'static', 'img')
        src_root = os.path.join(self.package, 'web')
        n = 0
        for folder, _, files in os.walk(src_root):
            for name in files:
                rel = os.path.relpath(os.path.join(folder, name), src_root)
                parts = rel.split(os.sep)
                if parts[:-1] == ['animal_organs', str(PACKAGED_ID)]:
                    parts[-2] = str(self.sid)
                if parts[:-1] == ['achievements', '0'] and parts[-1].startswith(f'{PACKAGED_ID}_'):
                    parts[-1] = f'{self.sid}_' + parts[-1][len(str(PACKAGED_ID)) + 1:]
                dst = os.path.join(img, *parts)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                self.tracker.before_change(dst)
                shutil.copyfile(os.path.join(folder, name), dst)
                n += 1
        for _, path in species_names.web_tables(self.webroot):
            if os.path.exists(path):
                self.tracker.before_change(path)
        tables = species_names.add_web_names(self.webroot, KEY, NAMES)
        const = f'HUNTER_GAME_PREY_{DEFINE}'
        scripts = 0
        for rel in BUNDLES:
            path = os.path.join(self.webroot, *rel.split('/'))
            if not os.path.exists(path):
                continue
            text = self.read_text(path)
            text = re.sub(re.escape(const) + r':\d+,', '', text)
            text = re.sub(r'case n\("' + re.escape(const) + r'"\):return"[a-z_]+";', '', text)
            prey = [(int(m.group(1)), m.group(0)) for m in re.finditer(r'HUNTER_GAME_PREY_[A-Z0-9_]+:(\d+),', text)]
            prey = [p for p in prey if p[0] < 100]
            if prey:
                last = max(prey)[1]
                if text.count(last) != 1:
                    raise SystemExit(f'ERROR: unexpected web script {rel}')
                text = text.replace(last, f'{last}{const}:{self.sid},')
            if text.count('default:return"emptypraydata"') == 1:
                text = text.replace('default:return"emptypraydata"',
                                    f'case n("{const}"):return"{KEY}";default:return"emptypraydata"')
            found = re.search(r'HUNTER_SKULL_SPECIES:\[([0-9,]*)\]', text)
            if found:
                ids = [int(x) for x in found.group(1).split(',') if x and int(x) != self.sid] + [self.sid]
                text = text[:found.start()] + f'HUNTER_SKULL_SPECIES:[{",".join(map(str, ids))}]' + text[found.end():]
            self.write_text(path, text)
            scripts += 1
        page = os.path.join(self.webroot, 'www.thehunter.com', 'index.html')
        text = self.read_text(page)
        m = re.search(r'(_compiled_web\.min\.js)(\?[^"]*)?"', text)
        if m:
            params = [p for p in (m.group(2) or '')[1:].split('&') if p and p != CACHE_PARAM] + [CACHE_PARAM]
            text = text[:m.start()] + m.group(1) + '?' + '&'.join(params) + '"' + text[m.end():]
            self.write_text(page, text)
        self.log(f'  web pages: {n} pictures, {tables} name tables, {scripts} scripts')

    # ------------------------------------------------------------------------------------------------ profile
    def lodge_lists(self, animals, skulls, slot_types, remove):
        if animals is not None:
            animals[:] = [c for c in animals if c.get('define') != DEFINE]
            if not remove:
                animals.append({'define': DEFINE, 'icons': [{'gender': g, 'url': u} for g, u in sorted(LODGE_ICONS.items())]})
                animals.sort(key=lambda c: c['define'])
        if skulls is not None:
            skulls[:] = [c for c in skulls if c.get('define') != DEFINE]
            if not remove:
                skulls.append({'define': DEFINE, 'icon_url': SKULL_ICON})
                skulls.sort(key=lambda c: c['define'])
        for s in slot_types or []:
            if 'animals' in s:
                s['animals'] = [a for a in s['animals'] if a != DEFINE]
                if not remove and s.get('icon_url') in SLOT_ICONS:
                    s['animals'] = sorted(s['animals'] + [DEFINE])
            if 'skulls' in s:
                others = [d for d in s['skulls'] if d != DEFINE]
                s['skulls'] = sorted(others + [DEFINE]) if (not remove and others) else others

    def profile_files(self):
        """{name: (path, data)} of the profile files that exist (the server makes them at its first start)."""
        out = {}
        for name in PROFILE_FILES:
            path = os.path.join(self.profile, name)
            if os.path.exists(path):
                out[name] = (path, self.load(path))
        return out

    def edit_profile(self, remove):
        files = self.profile_files()
        get = lambda name: files.get(name, (None, None))[1]
        if get('json_achievements.json') is not None:
            achs = [a for a in get('json_achievements.json') if a.get('id') != ACH_ID]
            if not remove:
                achs.append(self.achievement(self.ach_group))
            files['json_achievements.json'] = (files['json_achievements.json'][0], achs)
        if not remove:
            for name in ('json_skills.json', 'json_skills_web.json'):
                data = get(name)
                for kind in ('spotting', 'tracking'):
                    if isinstance(data, dict) and isinstance(data.get(kind), list):
                        pad(data[kind], self.sid, 0)
        self.lodge_lists(get('json_lodge_catalog_animal.json'), get('json_lodge_catalog_skull.json'),
                         get('json_lodge_slot_types.json'), remove)
        for t in get('json_v2_trophies.json') or []:
            if not remove and t.get('species') == self.sid:
                t['species_define'] = DEFINE
        inv = get('json_inventory.json')
        if inv:
            had = any(it['item_id'] == PACK for it in inv['items'])
            if remove or not self.poses:
                inv['items'] = [it for it in inv['items'] if it['item_id'] != PACK]
            elif not had:
                guid = max(int(it['guid']) for it in inv['items']) + 1
                inv['items'].append({'guid': str(guid), 'item_id': PACK, 'metadata': {}, 'slot': 0, 'units': None})
            inv['infos'] = [i for i in inv['infos'] if i.get('item_id') != PACK]
            if self.poses and not remove:
                pack = self.pack_item()
                inv['infos'].append({k: pack.get(k) for k in (
                    'item_id', 'name', 'variationName', 'define', 'description', 'image', 'cat', 'group', 'type',
                    'client_type', 'allowedSlots', 'allowedCombinationSlots', 'capacity', 'weight', 'units',
                    'fitItems')})
        prof = get('json_missions.json')
        if prof:
            if remove:
                for k in ('active', 'completed', 'available', 'favourites'):
                    if isinstance(prof.get(k), list):
                        prof[k] = [i for i in prof[k] if i not in M.IDS]
                prof['states'] = {k: v for k, v in prof['states'].items() if int(k) not in M.IDS}
            elif M.IDS[0] not in prof['completed'] and str(M.IDS[0]) not in prof['states'] \
                    and M.IDS[0] not in prof['active']:
                prof['active'].append(M.IDS[0])
                prof['states'][str(M.IDS[0])] = {'state': 2, 'objectives': []}
        for name, (path, data) in files.items():
            self.save(path, data, compact=name not in ('json_achievements.json',))
        missing = [n for n in PROFILE_FILES if n not in files]
        return missing

    def add_profile(self):
        missing = self.edit_profile(remove=False)
        if 'json_lodge_slot_types.json' in missing or 'json_missions.json' in missing:
            self.log('  profile: not created yet (start the game once, then run install.bat again for the lodge '
                     'and the missions)')
        else:
            self.log('  profile: lodge trophies and skull, achievement, first mission'
                     + (', pose pack' if self.poses else ''))

    def remove_profile(self):
        self._ref = None
        self.ach_group = None
        self.edit_profile(remove=True)
        self.log('  profile: the alligator\'s lodge, mission and achievement entries taken out (your kills stay)')
