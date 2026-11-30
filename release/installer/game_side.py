"""Game files of the alligator (standard library only): install into and remove from <theHunter>\\game\\archives.

The alligator's own entries are added, its elements merged into the player's shared files (whatever other mods put
in them), the sound bank rebuilt from the player's own. Like the Wolverine & Mandarin Duck mod, every new version of
an entry is APPENDED to pc11.arc and the indexes (.tab) point to it: no byte of the archives is ever overwritten.
<theHunter>\\alligator_mod_backup\\game.json records, per entry, where it was before and where the mod put it.
Uninstall points back only the entries that still point to the mod's copy (an entry another mod or Steam changed
since is left to them), and gives pc11.arc its old size when nothing was appended after the mod.
usage: python game_side.py "<theHunter>" [--undo]
"""
import hashlib, json, os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, 'lib') if os.path.isdir(os.path.join(HERE, 'lib')) else None
sys.path.insert(0, HERE)
if LIB:
    sys.path.insert(0, LIB)

import binary
import merge
import patch_poses
import patch_species_tables
import slot
import sound
import species

LOCALIZATION = 0xAD45D6C4
BACKUP_NAME = 'alligator_mod_backup'
POSES_ONLY = 'trophy_poses'                     # this patch (and the pose menu) only with the pose pack patch
TARGET = 'pc11'


def archives_of(root):
    return os.path.join(root, 'game', 'archives')


def record_path(root):
    return os.path.join(root, BACKUP_NAME, 'game.json')


class Archives:
    def __init__(self, folder):
        self.folder = folder
        self.tabs = {}
        for name in sorted(os.listdir(folder)):
            if name.endswith('.tab'):
                with open(os.path.join(folder, name), 'rb') as f:
                    raw = f.read()
                entries = [list(e) for e in struct.iter_unpack('<IIII', raw[4:])]
                self.tabs[name[:-4]] = {'align': struct.unpack_from('<I', raw, 0)[0], 'entries': entries}

    def where(self, h):
        return [(b, e) for b, t in self.tabs.items() for e in t['entries'] if e[0] == h]

    def read(self, h):
        found = self.where(h)
        if not found:
            raise SystemExit(f'ERROR: a game file is missing (#{h:08X}): verify the game files and try again')
        base, e = found[0]
        with open(os.path.join(self.folder, base + '.arc'), 'rb') as f:
            f.seek(e[1])
            return f.read(e[2])

    def save(self, bases):
        for base in bases:
            t = self.tabs[base]
            with open(os.path.join(self.folder, base + '.tab'), 'wb') as f:
                f.write(struct.pack('<I', t['align']) + b''.join(struct.pack('<IIII', *e) for e in t['entries']))


def uninstall(root):
    path = record_path(root)
    if not os.path.exists(path):
        print('  game files: not installed')
        return
    with open(path, encoding='utf-8') as f:
        rec = json.load(f)
    folder = archives_of(root)
    arcs = Archives(folder)
    touched, back, left = set(), 0, 0
    for hx, e in rec['entries'].items():
        h = int(hx, 16)
        cur = [(b, x[1], x[2]) for b, x in arcs.where(h)]
        if cur != [tuple(e['new'])]:
            left += 1                                    # changed since by another mod or by Steam: theirs now
            continue
        base = e['new'][0]
        arcs.tabs[base]['entries'] = [x for x in arcs.tabs[base]['entries'] if x[0] != h]
        touched.add(base)
        for ob, off, size in e['orig']:
            arcs.tabs[ob]['entries'].append([h, off, size, 0])
            arcs.tabs[ob]['entries'].sort(key=lambda x: x[1])
            touched.add(ob)
        back += 1
    arcs.save(touched)
    arc = os.path.join(folder, TARGET + '.arc')
    if os.path.getsize(arc) == rec['arc_size_after']:   # nothing appended after the mod: give the space back
        with open(arc, 'r+b') as f:
            f.truncate(rec['arc_size_before'])
    os.remove(path)
    print(f'  game files: {back} put back' + (f', {left} changed since by another mod or Steam (left)' if left else ''))


def plan(root, data_dir, species_id, poses):
    """{entry hash: new bytes} for this player's game."""
    arcs = Archives(archives_of(root))
    read = arcs.read
    with open(os.path.join(data_dir, 'entries.json'), encoding='utf-8') as f:
        listing = json.load(f)
    with open(os.path.join(HERE, 'patches.json'), encoding='utf-8') as f:
        patches = json.load(f)
    out = {}
    for item in listing['entries']:
        with open(os.path.join(data_dir, f"{item['hash']:08X}.bin"), 'rb') as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            raise SystemExit('ERROR: the mod package is damaged: download it again')
        out[item['hash']] = species.retarget(data, item['species'], species_id)
    for name, patch in patches.items():
        if name == POSES_ONLY and not poses:
            continue
        out[patch['entry']] = merge.apply(read(patch['entry']), patch['ops'], species_id)
    out[LOCALIZATION] = binary.localization(read(LOCALIZATION))
    out[sound.FSB_HASH], out[sound.FEV_HASH] = binary.sounds(read(sound.FSB_HASH), read(sound.FEV_HASH))
    if poses:
        with open(os.path.join(data_dir, 'pose_menu.bin'), 'rb') as f:
            out[listing['pose_menu']] = f.read()
    return out


def install(root):
    data_dir = os.path.join(HERE, 'game_data')
    if os.path.exists(record_path(root)):
        uninstall(root)
    species_id = slot.species_id(root, must_exist=False)
    if species_id > 60 and not patch_species_tables.patched(root):
        raise SystemExit(f'ERROR: the alligator gets species id {species_id}, which needs the theHunter.exe patch '
                         '(patch_species_tables.py) first')
    poses = patch_poses.patched_for(root) == species_id
    outputs = plan(root, data_dir, species_id, poses)
    folder = archives_of(root)
    arcs = Archives(folder)
    arc = os.path.join(folder, TARGET + '.arc')
    align = arcs.tabs[TARGET]['align']
    rec = {'species_id': species_id, 'poses': poses, 'arc_size_before': os.path.getsize(arc), 'entries': {}}
    touched = {TARGET}
    with open(arc, 'r+b') as f:
        for h, data in outputs.items():
            orig = []
            for base, e in arcs.where(h):
                orig.append([base, e[1], e[2]])
                arcs.tabs[base]['entries'].remove(e)
                touched.add(base)
            f.seek(0, 2)
            size = f.tell()
            dest = (size + align - 1) // align * align
            f.write(b'\0' * (dest - size) + data)
            f.write(b'\0' * ((-f.tell()) % align))
            arcs.tabs[TARGET]['entries'].append([h, dest, len(data), 0])
            arcs.tabs[TARGET]['entries'].sort(key=lambda x: x[1])
            rec['entries'][f'{h:08X}'] = {'orig': orig, 'new': [TARGET, dest, len(data)]}
        rec['arc_size_after'] = f.tell()
    os.makedirs(os.path.dirname(record_path(root)), exist_ok=True)
    with open(record_path(root), 'w', encoding='utf-8') as f:     # before the indexes: a crash can still be undone
        json.dump(rec, f)
    arcs.save(touched)
    check = Archives(folder)
    for h, data in outputs.items():
        if check.read(h) != data:
            raise SystemExit(f'ERROR: game file #{h:08X} reads back wrong')
    print(f'  game files: {len(outputs)} installed (species id {species_id}, pose pack {"on" if poses else "off"})')


if __name__ == '__main__':
    (uninstall if '--undo' in sys.argv else install)(sys.argv[1])
