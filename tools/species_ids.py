"""Species id finder for theHunter Classic Reloaded installs: which species ids are used, by what, and which id a
new species should get, so that several species mods can be installed together without taking the same id.

Standard library only, one file: copy it next to a mod installer and `import species_ids`.

usage:
  python species_ids.py scan  <theHunter folder> [--json]
  python species_ids.py pick  <theHunter folder> --name <short_name> [--skip-61] [--json]
  python species_ids.py claim <theHunter folder> --name <short_name> --id <id> --mod "<mod name>" [--version v]
  python species_ids.py release <theHunter folder> --name <short_name> [--json]
<theHunter folder> = the folder that holds game\\ and server\\ (Steam: steamapps\\common\\theHunter).

What is read (nothing is written, except the registry by claim/release):
- game: settings\\animal_types.bin (the game's species list: id -> animal name -> animal file), every animal file
  it names (their own species id and can_fight flag), from the dropzone first (Reloaded 1.0.2 loose files and
  archives, which win over everything else) then game\\archives\\*.tab/.arc;
- server: served\\application_bootstrap.json and species_catalogue.json species lists, connect_blob.fresh.json
  "species" variant ids;
- registry: <theHunter>\\species_registry.json, the claims written by mod installers (id -> name, mod, version).

The rules behind `pick` (analysis/species_ids.md has the evidence):
1. The game's ids must stay DENSE, 0..N-1. SAnimalType::SetupAnimalTypesList sizes its name table by the number
   of rows of animal_types.bin and writes names[id] with no bounds check, then registers the names in id order
   (runtime type = registration index - 1). A gap or an id >= row count corrupts memory or shifts every later
   species. So a new species takes id = row count, and a mod that is not the last one cannot simply remove its
   row on uninstall: it must leave a placeholder row (see release).
2. Ids >= 100 are taken by the server as "non-typical" variants of id - 100 (trophy_info, harvest_result,
   build_scoresheet_row, cr_scale, challenges): the last usable id is 99.
3. Id 61 is EAnimalType INVALID in theHunter.exe: scent dispensers and electronic callers made for species 61 are
   ignored (they test "== INVALID"), and decoys use INVALID as "any species". --skip-61 asks for 62 instead, which
   needs a placeholder row at 61 first.
4. For ids >= 61 theHunter.exe has no dog track lists and no trophy pose packs (both built from a 61-name table),
   and an animal file with can_fight = 1 makes CAnimalFightManager::AddAnimal write past its 61-entry table
   (memory corruption): set can_fight (#77CCF366) to 0 in such an animal file.
5. Every id >= 61 CRASHES the unpatched game ("Runtime Error", exit code 3) as soon as such an animal senses a
   hunter: the per-species clothing sense tables hold exactly 61 entries. theHunter.exe must be patched
   (patch_species_tables.py: 100 entries). scan reports the exe state ('exe_species_tables'); pick adds a problem
   when the id needs the patch and the exe does not have it.
"""
import glob
import json
import os
import struct
import sys

NATIVE = ('WHITETAIL_DEER MULE_DEER TURKEY ROOSEVELT_ELK COYOTE FERAL_HOG BLACKTAIL_DEER PHEASANT MOOSE BLACK_BEAR '
          'WILD_BOAR ROE_DEER RED_DEER BROWN_BEAR RED_FOX MALLARD CANADA_GOOSE RABBIT REINDEER ALPINE_IBEX '
          'EUROPEAN_RABBIT RED_KANGAROO DOG_LABRADOR_RETRIEVER ARCTIC_FOX BISON SNOWSHOE_HARE SITKA_DEER PINTAIL '
          'AMERICAN_BLACK_DUCK GADWALL POLAR_BEAR SASQUATCH DOG_BLUETICK_COONHOUND PTARMIGAN_WILLOW PTARMIGAN_ROCK '
          'PTARMIGAN_WHITE_TAILED WOLF GRIZZLY_BEAR ROCKY_MOUNTAIN_ELK BIGHORN_SHEEP FERAL_GOAT DALL_SHEEP '
          'WATER_BUFFALO BOBCAT RUSA_DEER SAMBAR_DEER BANTENG MAGPIE_GOOSE DOG_GERMAN_POINTER LYNX_EURASIAN WEREWOLF '
          'SNOW_GOOSE PUMA ROEBIT AXIS_DEER FALLOW_DEER T_REX WOOD_GROUSE WENDIGO WOLVERINE MANDARIN_DUCK').split()
# the animal names (keys) of the game's own animal_types.bin rows 0..60
NATIVE_KEYS = ('deer mule_deer turkey roosevelt_elk coyote feral_hog blacktail_deer pheasant moose black_bear wild_boar '
               'roe_deer red_deer brown_bear red_fox mallard canada_goose rabbit reindeer alpine_ibex european_rabbit '
               'red_kangaroo dog_labrador_retriever arctic_fox bison snowshoe_hare sitka_deer pintail '
               'american_black_duck gadwall polar_bear sasquatch dog_bluetick_coonhound ptarmigan_willow '
               'ptarmigan_rock ptarmigan_white_tailed wolf grizzly_bear rocky_mountain_elk bighorn_sheep feral_goat '
               'dall_sheep water_buffalo bobcat rusa_deer sambar_deer banteng magpie_goose dog_german_pointer '
               'lynx_eurasian werewolf snow_goose puma roebit axis_deer fallow_deer t_rex wood_grouse wendigo '
               'wolverine mandarin_duck').split()
EXE_SPECIES = len(NATIVE)         # 61 = NUM_ANIMAL_TYPES = INVALID in theHunter.exe
INVALID_ID = 61
SERVER_LIMIT = 100                 # ids >= 100 are non-typical variants on the server
NON_TYPICAL = {100, 101, 106}      # the game's own non-typical deer variants (server lists only)

ANIMAL_TYPES = 'settings\\animal_types.bin'
H_ID, H_FILE, H_KEY, H_CAN_FIGHT = 0x1D2EC2D0, 0x88A56FE6, 0x8C837CAD, 0x77CCF366
REGISTRY = 'species_registry.json'


# ---------------------------------------------------------------------------------------------- hashing
def hashlittle(data, initval=0):
    """Bob Jenkins lookup3 hashlittle (the archive name hash and the property name hash)."""
    M = 0xFFFFFFFF

    def rot(x, k):
        return ((x << k) | (x >> (32 - k))) & M

    length = len(data)
    a = b = c = (0xDEADBEEF + length + initval) & M
    p = 0
    while length > 12:
        a = (a + int.from_bytes(data[p:p + 4], 'little')) & M
        b = (b + int.from_bytes(data[p + 4:p + 8], 'little')) & M
        c = (c + int.from_bytes(data[p + 8:p + 12], 'little')) & M
        a = (a - c) & M; a ^= rot(c, 4); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 6); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 8); b = (b + a) & M
        a = (a - c) & M; a ^= rot(c, 16); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 19); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 4); b = (b + a) & M
        p += 12
        length -= 12
    if length == 0:
        return c
    tail = data[p:] + b'\0' * (12 - length)
    a = (a + int.from_bytes(tail[0:4], 'little')) & M
    b = (b + int.from_bytes(tail[4:8], 'little')) & M
    c = (c + int.from_bytes(tail[8:12], 'little')) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c


def name_hash(name):
    return hashlittle(name.lower().encode('latin-1'))


# ---------------------------------------------------------------------------------------------- property files
def read_props(data):
    """Binary property file -> nested dict {hash: value, ('node', hash): dict}. Only what this tool needs."""
    p = 0

    def node():
        nonlocal p
        out = {}
        nsec = data[p]; p += 1
        for _ in range(nsec):
            kind, count = struct.unpack_from('<HH', data, p); p += 4
            for _ in range(count):
                h = struct.unpack_from('<I', data, p)[0]; p += 4
                if kind == 4:
                    out[('node', h)] = node()
                    continue
                t = data[p]; p += 1
                if t == 1:
                    v = struct.unpack_from('<i', data, p)[0]; p += 4
                elif t == 2:
                    v = struct.unpack_from('<f', data, p)[0]; p += 4
                elif t == 3:
                    n = struct.unpack_from('<H', data, p)[0]
                    v = data[p + 2:p + 2 + n].decode('latin-1'); p += 2 + n
                elif t in (4, 5, 6, 7, 8):
                    n = {4: 2, 5: 3, 6: 4, 7: 9, 8: 12}[t]
                    v = struct.unpack_from(f'<{n}f', data, p); p += 4 * n
                elif t in (9, 10, 11):
                    n = struct.unpack_from('<I', data, p)[0]
                    size = n if t == 11 else 4 * n
                    v = data[p + 4:p + 4 + size]; p += 4 + size
                else:
                    raise ValueError(f'unknown property type {t} at {p}')
                out[h] = v
        return out

    return node()


def animal_props(data):
    """An animal file's own properties: they sit in the single child node of the root."""
    root = read_props(data)
    kids = [v for k, v in root.items() if isinstance(k, tuple)]
    return kids[0] if len(kids) == 1 and H_ID not in root else root


# ---------------------------------------------------------------------------------------------- game files
class GameFiles:
    """Finds a file the way the game does: dropzone first (it wins over everything), then game\\archives."""

    def __init__(self, game_dir):
        self.warnings = []
        self.loose = {}                       # hash -> path (dropzone loose files)
        self.entries = {}                     # hash -> [(arc path, offset, size)] in priority order
        drop = os.path.join(game_dir, 'dropzone')
        drop_archives = []
        if os.path.isdir(drop):
            for d, _, files in os.walk(drop):
                for f in files:
                    full = os.path.join(d, f)
                    low = f.lower()
                    if low in ('separate_files.arc', 'separate_files.tab'):
                        continue
                    if low.endswith('.tab') and os.path.exists(full[:-4] + '.arc'):
                        drop_archives.append(full)
                    elif not low.endswith(('.tab', '.arc')):
                        rel = os.path.relpath(full, drop).replace('/', '\\')
                        self.loose.setdefault(name_hash(rel), full)
                        self.loose.setdefault(name_hash(f), full)
        for t in sorted(drop_archives) + sorted(glob.glob(os.path.join(game_dir, 'archives', '*.tab'))):
            raw = open(t, 'rb').read()
            for i in range((len(raw) - 4) // 16):
                h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
                self.entries.setdefault(h, []).append((t[:-4] + '.arc', off, size))

    def read(self, name):
        """Full path first (settings\\x.bin), then the bare file name. Returns (bytes, where) or (None, None)."""
        for cand in (name, name.replace('/', '\\').split('\\')[-1]):
            h = name_hash(cand)
            if h in self.loose:
                return open(self.loose[h], 'rb').read(), f'dropzone {os.path.basename(self.loose[h])}'
            if h in self.entries:
                hits = self.entries[h]
                if len({(a, o) for a, o, _ in hits}) > 1:
                    self.warnings.append(f'{cand}: {len(hits)} archive entries, the first one is read '
                                         f'({os.path.basename(hits[0][0])})')
                arc, off, size = hits[0]
                with open(arc, 'rb') as f:
                    f.seek(off)
                    return f.read(size), f'{os.path.basename(arc)} #{h:08X}'
        return None, None


# ---------------------------------------------------------------------------------------------- exe patch
def _species_table_code(count):
    """(file offset, bytes) of the 6 instructions that size the clothing sense tables (theHunter.exe of Reloaded,
    the build theHunter_F.pdb matches; .text raw 0x400, rva 0x1000)."""
    out = []
    for cmp_va, mov_va, lea_va, modrm in ((0x541894, 0x54189F, 0x5418B3, 0x8F), (0x5A072C, 0x5A0737, 0x5A0748, 0x8B)):
        out.append((cmp_va, bytes([0x83, 0xF8, count])))
        out.append((mov_va, b'\xB9' + struct.pack('<I', count)))
        out.append((lea_va, bytes([0x8D, modrm]) + struct.pack('<I', count * 12)))
    return [(va - 0x400000 - 0x1000 + 0x400, code) for va, code in out]


def exe_species_tables(root):
    """'original' (61 species), 'patched' (100), 'unknown exe' or 'missing'."""
    exe = os.path.join(root, 'game', 'theHunter.exe')
    if not os.path.exists(exe):
        return 'missing'
    data = open(exe, 'rb').read()
    for count, name in ((61, 'original'), (100, 'patched')):
        if all(data[o:o + len(c)] == c for o, c in _species_table_code(count)):
            return name
    return 'unknown exe'


# ---------------------------------------------------------------------------------------------- scan
def _load_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_registry(root):
    reg = _load_json(os.path.join(root, REGISTRY))
    return reg if isinstance(reg, dict) and isinstance(reg.get('species'), dict) else {'species': {}}


def scan(root):
    """Everything known about species ids in the install at <root>. Returns a dict (see main for its use)."""
    game_dir, served = os.path.join(root, 'game'), os.path.join(root, 'server', 'served')
    out = {'root': root, 'game': [], 'server': {}, 'registry': load_registry(root)['species'],
           'problems': [], 'issues': [], 'warnings': []}
    files = GameFiles(game_dir)
    data, where = files.read(ANIMAL_TYPES)
    if data is None:
        out['problems'].append(f'{ANIMAL_TYPES} not found in {game_dir}')
    else:
        out['animal_types_source'] = where
        root_node = read_props(data)
        rows = next((v for k, v in root_node.items() if isinstance(k, tuple)), {})
        for k, row in rows.items():
            if not isinstance(k, tuple):
                continue
            r = {'id': row.get(H_ID), 'name': row.get(H_KEY), 'file': row.get(H_FILE)}
            adata, awhere = files.read(r['file'] or '')
            if adata is None:
                r['file_problem'] = 'animal file not found'
            else:
                try:
                    a = animal_props(adata)
                    r['file_id'], r['can_fight'] = a.get(H_ID), a.get(H_CAN_FIGHT, 0)
                    r['file_source'] = awhere
                except (ValueError, struct.error, IndexError) as e:
                    r['file_problem'] = f'unreadable animal file ({e})'
            out['game'].append(r)
        out['game'].sort(key=lambda r: (r['id'] is None, r['id']))
    out['warnings'] += files.warnings

    for label, fname, getter in (
            ('bootstrap', 'application_bootstrap.json', lambda d: d.get('species', [])),
            ('catalogue', 'species_catalogue.json', lambda d: d)):
        d = _load_json(os.path.join(served, fname))
        if d is None:
            out['warnings'].append(f'server\\served\\{fname} missing or unreadable')
            continue
        for s in getter(d) or []:
            if isinstance(s, dict) and isinstance(s.get('id'), int):
                out['server'].setdefault(s['id'], {})[label] = s.get('short') or s.get('define')
    blob = _load_json(os.path.join(served, 'connect_blob.fresh.json'))
    if blob:
        for s in blob.get('species', []):
            if isinstance(s, dict) and isinstance(s.get('variant_id'), int):
                out['server'].setdefault(s['variant_id'], {})['connect_blob'] = True
    out['exe_species_tables'] = exe_species_tables(root)
    check(out)
    ids = [r['id'] for r in out['game'] if isinstance(r['id'], int)]
    out['next_id'] = max(ids) + 1 if ids else 0
    return out


def check(s):
    # problems = the id allocation itself is broken (blocks every install); issues = one species is broken
    p, w, iss = s['problems'], s['warnings'], s['issues']
    ids = [r['id'] for r in s['game']]
    names = {}
    for r in s['game']:
        names.setdefault(r['name'], []).append(r['id'])
    for n, i in names.items():
        if len(i) > 1:
            p.append(f'game: animal name {n!r} on several ids {i}')
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        p.append(f'game: ids used twice in animal_types.bin: {dup}')
    if ids and sorted(ids) != list(range(len(ids))):
        top = max(i for i in ids if i is not None)
        missing = sorted(set(range(top + 1)) - set(ids))
        p.append(f'game: ids are not dense 0..{top} (missing {missing}): the game writes past its species table '
                 '(memory corruption) and shifts every later species')
    for r in s['game']:
        i = r['id']
        if 'file_problem' in r:
            iss.append(f'game: id {i} {r["name"]}: {r["file_problem"]} ({r["file"]})')
        elif r.get('file_id') != i:
            iss.append(f'game: id {i} {r["name"]}: its animal file says species id {r.get("file_id")}')
        if i is not None and i >= EXE_SPECIES and r.get('can_fight') == 1:
            iss.append(f'game: id {i} {r["name"]}: can_fight = 1 above id 60 overflows CAnimalFightManager')
        if i is not None and i >= EXE_SPECIES and s['exe_species_tables'] != 'patched':
            iss.append(f'game: id {i} {r["name"]}: theHunter.exe is {s["exe_species_tables"]}: the game crashes when '
                       'this animal senses a hunter (run patch_species_tables.py)')
        if i == INVALID_ID:
            w.append(f'game: id 61 {r["name"]} = INVALID in theHunter.exe: its scents and electronic callers are '
                     'ignored')
        if i is not None and i >= SERVER_LIMIT:
            iss.append(f'game: id {i} {r["name"]}: ids >= 100 are non-typical variants on the server')
        if i is not None and i < EXE_SPECIES and r['name'] != NATIVE_KEYS[i]:
            w.append(f'game: id {i} is the native {NATIVE[i]} slot, used by {r["name"]!r} here')
    game_by_id = {r['id']: r['name'] for r in s['game']}
    for i, srv in sorted(s['server'].items()):
        if i in NON_TYPICAL:
            continue
        short = srv.get('bootstrap') or srv.get('catalogue')
        if i not in game_by_id:
            iss.append(f'server: id {i} ({short or "connect blob only"}) has no row in the game\'s animal_types.bin')
    for k, c in s['registry'].items():
        i = int(k)
        if game_by_id.get(i) != c.get('name'):
            w.append(f'registry: id {i} claimed by {c.get("mod")!r} for {c.get("name")!r}, the game has '
                     f'{game_by_id.get(i)!r}')


# ---------------------------------------------------------------------------------------------- decisions
def pick(root, name, skip_61=False, state=None):
    """The id a species mod should install <name> on. Returns a dict:
    id, action ('reuse' = update in place, 'append' = new row at the end), placeholders (ids that need a
    placeholder row first), notes, problems (non-empty = do not install)."""
    s = state or scan(root)
    res = {'name': name, 'id': None, 'action': None, 'placeholders': [], 'notes': [], 'problems': list(s['problems']),
           'issues': list(s['issues'])}
    game = {r['name']: r['id'] for r in s['game']}
    if name in game:
        res.update(id=game[name], action='reuse')
        res['notes'].append(f'{name!r} is already id {game[name]} in this install: update it in place')
    else:
        nid = s['next_id']
        if skip_61 and nid == INVALID_ID:
            res['placeholders'].append(INVALID_ID)
            nid += 1
        res.update(id=nid, action='append')
        if nid >= SERVER_LIMIT:
            res['problems'].append(f'no free id: the next one would be {nid} (ids >= 100 are non-typical variants)')
        srv = s['server'].get(nid)
        if srv and srv.get('bootstrap', srv.get('catalogue')) not in (None, name):
            res['problems'].append(f'server already uses id {nid} for {srv.get("bootstrap") or srv.get("catalogue")!r}')
        claim = s['registry'].get(str(nid))
        if claim and claim.get('name') != name:
            res['problems'].append(f'id {nid} is claimed by {claim.get("mod")!r} for {claim.get("name")!r}')
    if res['id'] is not None and res['id'] >= EXE_SPECIES and s['exe_species_tables'] != 'patched':
        res['problems'].append(f'id {res["id"]} needs theHunter.exe patched (patch_species_tables.py); it is '
                               f'{s["exe_species_tables"]}: the game would crash when the animal senses a hunter')
    if res['id'] is not None and res['id'] >= EXE_SPECIES:
        res['notes'].append('above id 60: no dog tracking, no trophy pose pack, the animal file needs can_fight = 0')
    if res['id'] == INVALID_ID:
        res['notes'].append('id 61 = INVALID in theHunter.exe: scent items and electronic callers for this species '
                            'will be ignored (use --skip-61 to avoid it)')
    return res


def release(root, name, state=None):
    """What an uninstaller must do with <name>'s row: 'remove' (it is the last id) or 'placeholder' (other species
    come after it: keep the row and point it at a harmless animal, or every later species would shift)."""
    s = state or scan(root)
    game = {r['name']: r['id'] for r in s['game']}
    if name not in game:
        return {'name': name, 'action': 'none', 'id': None}
    i = game[name]
    if i < EXE_SPECIES:
        return {'name': name, 'action': 'restore', 'id': i,
                'note': 'native slot: put the original animal file back'}
    later = sorted(r['id'] for r in s['game'] if r['id'] > i)
    return {'name': name, 'id': i, 'action': 'placeholder' if later else 'remove', 'later_ids': later}


def claim(root, name, sid, mod, version=''):
    path = os.path.join(root, REGISTRY)
    reg = load_registry(root)
    old = reg['species'].get(str(sid))
    if old and old.get('name') != name:
        raise SystemExit(f'id {sid} is already claimed by {old.get("mod")!r} for {old.get("name")!r}')
    for k in [k for k, v in reg['species'].items() if v.get('name') == name and k != str(sid)]:
        del reg['species'][k]
    reg['species'][str(sid)] = {'name': name, 'mod': mod, 'version': version}
    reg['species'] = dict(sorted(reg['species'].items(), key=lambda kv: int(kv[0])))
    reg['about'] = ('Species ids taken by species mods (tools/species_ids.py). Installers: pick an id with '
                    'species_ids.pick(), claim it here, release it on uninstall.')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(reg, f, indent=1)
    return reg


def unclaim(root, name):
    path = os.path.join(root, REGISTRY)
    reg = load_registry(root)
    keys = [k for k, v in reg['species'].items() if v.get('name') == name]
    for k in keys:
        del reg['species'][k]
    if keys:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(reg, f, indent=1)
    return keys


# ---------------------------------------------------------------------------------------------- command line
def _arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def print_scan(s):
    print(f'install: {s["root"]}')
    print(f'game species list: {s.get("animal_types_source", "?")}, {len(s["game"])} rows')
    print(f'theHunter.exe species tables: {s["exe_species_tables"]}')
    print(f'{"id":>4} {"game name":24} {"server":24} {"fight":5} {"registry":28} file')
    srv_ids = set(s['server']) - NON_TYPICAL
    for i in sorted({r['id'] for r in s['game']} | srv_ids | {int(k) for k in s['registry']}):
        r = next((r for r in s['game'] if r['id'] == i), {})
        srv = s['server'].get(i, {})
        sname = srv.get('bootstrap') or srv.get('catalogue') or ('blob' if srv else '-')
        c = s['registry'].get(str(i))
        cl = f'{c["mod"]} {c.get("version", "")}'.strip() if c else ''
        native = '' if i >= EXE_SPECIES else '' if r.get('name') == NATIVE_KEYS[i] else ' (slot!)'
        print(f'{i:>4} {str(r.get("name", "-")) + native:24} {sname:24} {str(r.get("can_fight", "")):5} '
              f'{cl[:28]:28} {r.get("file_source", r.get("file_problem", ""))}')
    print(f'next free id: {s["next_id"]}')
    for w in s['warnings']:
        print('warning:', w)
    for x in s['issues']:
        print('ISSUE:', x)
    for p in s['problems']:
        print('PROBLEM:', p)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('scan', 'pick', 'claim', 'release'):
        print(__doc__)
        sys.exit(2)
    cmd, root = sys.argv[1], sys.argv[2]
    as_json = '--json' in sys.argv
    if cmd == 'scan':
        s = scan(root)
        if as_json:
            print(json.dumps(s, indent=1, default=str))
        else:
            print_scan(s)
        sys.exit(2 if s['problems'] else 1 if s['issues'] else 0)
    name = _arg('--name')
    if not name:
        sys.exit('--name <short_name> is required')
    if cmd == 'pick':
        r = pick(root, name, skip_61='--skip-61' in sys.argv)
        if as_json:
            print(json.dumps(r, indent=1))
        else:
            print(f'{name}: id {r["id"]} ({r["action"]})')
            for x in r['placeholders']:
                print(f'  needs a placeholder row at id {x} first')
            for x in r['notes']:
                print('  note:', x)
            for x in r['issues']:
                print('  issue elsewhere (not blocking):', x)
            for x in r['problems']:
                print('  PROBLEM:', x)
        sys.exit(1 if r['problems'] else 0)
    if cmd == 'claim':
        sid, mod = _arg('--id'), _arg('--mod')
        if sid is None or not mod:
            sys.exit('--id and --mod are required')
        claim(root, name, int(sid), mod, _arg('--version', ''))
        print(f'claimed id {sid} for {name} ({mod})')
    elif cmd == 'release':
        r = release(root, name)
        keys = unclaim(root, name)
        if as_json:
            print(json.dumps(dict(r, unclaimed=keys), indent=1))
        else:
            print(f'{name}: {r["action"]} (id {r["id"]}); registry claims removed: {keys or "none"}')


if __name__ == '__main__':
    main()
