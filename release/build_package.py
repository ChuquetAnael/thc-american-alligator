"""Build the release package's game data: modpret/Alligator/alligatorV<version>/.

- game_data/<HASH>.bin: every archive entry the alligator added (taken from the live install, where it was checked
  in game); entries.json says which ones hold the species id (installer/species.py rewrites them);
- game_data/pose_menu.bin: the trophy pose menu (replaces the wendigo's; only with the pose patch);
- patches.json (make_patches.py) merges the shared property files; binary.py rebuilds the translation table and the
  sound bank from the player's own files;
- scorer.json: the server's `scorer` module with the alligator's length rule (mods/crocodile_test/patch_scorer.py
  wrap()), precomputed for every scorer the installer may find (Reloaded's, and the Wolverine & Mandarin Duck mod's
  realistic-weight variants) and species ids 61-69: the player's Python cannot build Python 3.15 code.
usage: python build_package.py "<theHunter>"       (the developer's install with the alligator applied; run it with
       Python 3.15, the server's version, for scorer.json)
"""
import glob, hashlib, json, os, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..', '..'))
ALLIGATOR = os.path.join(WORK, 'mods', 'alligator')
for p in (os.path.join(HERE, 'installer'), os.path.join(WORK, 'tools'), ALLIGATOR, HERE):
    sys.path.insert(0, p)
import analyze
import slot
import species
from avahash import name_hash

VERSION = '1.0'
TOP = os.path.join(WORK, 'modpret', 'Alligator', f'alligatorV{VERSION}')
OUT = os.path.join(TOP, 'files')          # install.bat / uninstall.bat / README.txt / CREDITS.md stay at the top
POSE_MENU = 0x44897EEA
TROPHIES = ('trophy_alligator.eez', 'skull_alligator.eez', 'skull_alligator_holed_1.eez', 'skull_alligator_holed_2.eez')


PICTURES = 'static.thehunter.com/static/img'
# the alligator's web pictures (made by web.py, lodge_server.py, skull.py and web_images from the developer's install;
# shipped ready so the installer needs no picture library). 'animal_organs/61' is renamed to the player's id.
PICTURE_PATHS = ('animal_organs/61/*.png', 'achievements/0/61_90_v3.png', 'items/256/ts_alligator_v3.png',
                 'lodge/animals/american_alligator_*.png', 'lodge/skulls/skull_alligator.png',
                 'ranks/animals/american_alligator_v3.png', 'scoring/alligator_v3.png',
                 'statistics/american_alligator.png', 'statistics/animals/american_alligator/*.png')


def web_pictures(webroot):
    out = os.path.join(OUT, 'web')
    shutil.rmtree(out, ignore_errors=True)
    n = 0
    for pattern in PICTURE_PATHS:
        found = glob.glob(os.path.join(webroot, *PICTURES.split('/'), *pattern.split('/')))
        assert found, f'picture missing: {pattern}'
        for path in found:
            rel = os.path.relpath(path, os.path.join(webroot, *PICTURES.split('/')))     # web/ mirrors img/
            os.makedirs(os.path.join(out, os.path.dirname(rel)), exist_ok=True)
            shutil.copy2(path, os.path.join(out, rel))
            n += 1
    return n


def server_data(served):
    """The score tables of the developer's install (species slot.species_id there), for any id: server_data.json."""
    import clues
    load = lambda name: json.load(open(os.path.join(served, name), encoding='utf-8'))
    sid = next(s['id'] for s in load('application_bootstrap.json')['species'] if s.get('short') == slot.KEY)
    rng = next(r for r in load('species_score_ranges.json') if r['species_id'] == sid)
    data = {'score_range': {k: v for k, v in rng.items() if k not in ('species', 'species_id')},
            'score_quantiles': load('species_score_quantiles.json')[str(sid)],
            'payout': load('harvest_payout_table.json')[f'({sid}, None)'],
            'clue_types': [list(c) for c in clues.SERVER_CLUES]}
    with open(os.path.join(OUT, 'server_data.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)


RELOADED_EXE = os.path.join(WORK, 'modexterne', 'reloaded_1.0.2_extract', 'server', 'TheHunterServer.exe')
SCORER_IDS = range(61, 70)


def scorer_patches():
    """scorer.json: {sha256 of the player's scorer module marshal: {name, slot, ids: {id: base64 of the zlib blob}}}."""
    import base64, marshal, zlib
    assert sys.version_info[:2] == (3, 15), 'scorer.json needs Python 3.15 (the marshal format of the server)'
    from pyz_module import read_module, _slot
    sys.path.insert(0, os.path.join(WORK, 'mods', 'crocodile_test'))
    sys.path.insert(0, os.path.join(WORK, 'mods', 'species_release', 'installer'))
    import patch_scorer, wolverine_server as W, mandarin_server as Mn
    data = open(RELOADED_EXE, 'rb').read()
    pristine, (_, room) = read_module(data, 'scorer'), _slot(data, 'scorer')
    assert pristine.count(W.LB_RULE) == 1 and pristine.count(Mn.GRAMS_RULE) == 1
    with_59 = pristine.replace(W.LB_RULE, W.LB_RULE_59)
    variants = {'Reloaded': pristine, 'Reloaded + wolverine weights': with_59,
                'Reloaded + mandarin weights': pristine.replace(Mn.GRAMS_RULE, Mn.GRAMS_RULE_60),
                'Reloaded + wolverine and mandarin weights': with_59.replace(Mn.GRAMS_RULE, Mn.GRAMS_RULE_60)}
    out = {}
    for name, code in variants.items():
        ids = {}
        for sid in SCORER_IDS:
            blob = zlib.compress(marshal.dumps(patch_scorer.wrap(marshal.loads(code), sid)), 9)
            assert len(blob) <= room, f'{name}: {len(blob)} bytes, the slot holds {room}'
            ids[str(sid)] = base64.b64encode(blob).decode()
        out[hashlib.sha256(code).hexdigest()] = {'name': name, 'slot': room, 'ids': ids}
    with open(os.path.join(OUT, 'scorer.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f)
    return len(out)


def main():
    archives = os.path.join(sys.argv[1], 'game', 'archives')
    old, new = set(), {}
    for tab in sorted(glob.glob(os.path.join(archives, '*.tab'))):
        base = os.path.basename(tab)[:-4]
        kept = os.path.join(analyze.BACKUPS, base + '.tab')
        new.update({h: (base,) + v for h, v in analyze.tab_entries(tab).items()})
        old |= set(analyze.tab_entries(kept if os.path.exists(kept) else tab))

    def read(h):
        base, off, size = new[h]
        with open(os.path.join(archives, base + '.arc'), 'rb') as f:
            f.seek(off)
            return f.read(size)

    kinds = {name_hash(slot.ANIMAL_FILE): 'animal', **{name_hash(n): 'trophy' for n in TROPHIES}}
    added = sorted(h for h in new if h not in old)
    assert set(kinds) <= set(added), 'the alligator is not fully installed (apply.py, skull.py)'
    shutil.rmtree(TOP, ignore_errors=True)
    data_dir = os.path.join(OUT, 'game_data')
    os.makedirs(data_dir)
    entries = []
    for h in added:
        data = read(h)
        how = kinds.get(h)
        if how:                                      # check the renumbering works for the other ids
            species.retarget(data, how, 59)
        with open(os.path.join(data_dir, f'{h:08X}.bin'), 'wb') as f:
            f.write(data)
        entries.append({'hash': h, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'species': how})
    with open(os.path.join(data_dir, 'pose_menu.bin'), 'wb') as f:
        f.write(read(POSE_MENU))
    with open(os.path.join(data_dir, 'entries.json'), 'w', encoding='utf-8') as f:
        json.dump({'version': VERSION, 'pose_menu': POSE_MENU, 'entries': entries}, f, indent=1)

    for name in ('install.py', 'track.py', 'server_side.py', 'merge.py', 'binary.py', 'species.py', 'game_side.py',
                 'patches.json'):
        shutil.copy2(os.path.join(HERE, 'installer', name), os.path.join(OUT, name))
    lib = os.path.join(OUT, 'lib')
    os.makedirs(os.path.join(lib, 'sounds', 'clips'), exist_ok=True)
    for path in [os.path.join(WORK, 'tools', n + '.py') for n in
                 ('pyz_module', 'avahash', 'propbin_rw', 'sarc', 'species_ids', 'species_names', 'fsb5_extract', 'lzstring_utf16')] + \
                [os.path.join(ALLIGATOR, n + '.py') for n in
                 ('slot', 'sound', 'patch_species_tables', 'patch_estimate', 'patch_poses', 'size', 'missions')] + \
                [os.path.join(WORK, 'mods', 'mandarin_game_files', 'flying_call', 'build_call.py')]:
        assert os.path.exists(path), path
        shutil.copy2(path, lib)
    for clip in glob.glob(os.path.join(ALLIGATOR, 'sounds', 'clips', '*.mp3')):
        shutil.copy2(clip, os.path.join(lib, 'sounds', 'clips'))
    pictures = web_pictures(os.path.join(sys.argv[1], 'server', 'webroot'))
    server_data(os.path.join(sys.argv[1], 'server', 'served'))
    scorers = scorer_patches()
    for name in ('install.bat', 'uninstall.bat', 'README.txt'):
        shutil.copy2(os.path.join(HERE, name), TOP)
    shutil.copy2(os.path.join(WORK, 'github', 'thc-american-alligator', 'CREDITS.md'), TOP)
    total = sum(e['size'] for e in entries)
    print(f'{TOP}\n  {len(entries)} game entries ({total / 1e6:.1f} MB), {len(kinds)} depend on the species id, {pictures} web pictures, '
          f'{scorers} server scorers')


if __name__ == '__main__':
    main()
