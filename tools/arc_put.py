"""Put files into the .tab/.arc archives: replace an existing entry or add a new one, with a full undo.

For each (name or #HASH, file) pair:
- existing entry and the new content fits in its slot -> written in place;
- otherwise (bigger content, or new entry) -> appended, aligned, to the end of the target archive (default:
  pc11, else the smallest .arc), the entry is added to that archive's .tab and, when it lived in another archive,
  removed from the old .tab.
The game looks some files up by full path (settings\\x.bin) and others by basename (x.eez): pass the name the
game uses, or #HASH (see arc_lookup.py).

Backup: every touched .tab, the original bytes of in-place writes and the archive sizes go to <backup folder>
(created once; a second run reuses the first backup so --undo always returns to the original game).
usage: python arc_put.py <archives folder> <backup folder> [--into pcN] name1 file1 [name2 file2 ...]
undo:  python arc_put.py --undo <archives folder> <backup folder>
"""
import glob, json, os, shutil, struct, sys
sys.path.insert(0, os.path.dirname(__file__))
from avahash import name_hash


def load_tabs(folder):
    tabs = {}
    for t in glob.glob(os.path.join(folder, '*.tab')):
        base = os.path.basename(t)[:-4]
        raw = open(t, 'rb').read()
        align = struct.unpack_from('<I', raw, 0)[0]
        entries = [list(struct.unpack_from('<IIII', raw, 4 + i * 16)) for i in range((len(raw) - 4) // 16)]
        tabs[base] = {'align': align, 'entries': entries}
    return tabs


def save_tab(folder, base, tab):
    out = struct.pack('<I', tab['align']) + b''.join(struct.pack('<IIII', *e) for e in tab['entries'])
    open(os.path.join(folder, base + '.tab'), 'wb').write(out)


def undo(folder, bdir):
    meta = json.load(open(os.path.join(bdir, 'backup.json'), encoding='utf-8'))
    for w in meta['in_place']:
        with open(os.path.join(folder, w['archive'] + '.arc'), 'r+b') as f:
            f.seek(w['offset'])
            f.write(open(os.path.join(bdir, w['file']), 'rb').read())
    for base, size in meta['arc_sizes'].items():
        with open(os.path.join(folder, base + '.arc'), 'r+b') as f:
            f.truncate(size)
    for base in meta['tabs']:
        shutil.copy2(os.path.join(bdir, base + '.tab'), os.path.join(folder, base + '.tab'))
    print('Restored', len(meta['tabs']), 'tab(s),', len(meta['arc_sizes']), 'archive size(s),', len(meta['in_place']), 'in-place write(s)')


def main():
    if sys.argv[1] == '--undo':
        return undo(sys.argv[2], sys.argv[3])
    folder, bdir = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    into = None
    if args[:1] == ['--into']:
        into, args = args[1], args[2:]
    pairs = list(zip(args[0::2], args[1::2]))
    tabs = load_tabs(folder)
    if into is None:
        # pc11 is the patch archive (offsets are u32: far from the limit); a reinstall of the public package can make
        # it larger than the 1 GiB archives, which must not move the additions into one of them
        into = 'pc11' if 'pc11' in tabs else min(tabs, key=lambda b: os.path.getsize(os.path.join(folder, b + '.arc')))
    os.makedirs(bdir, exist_ok=True)
    meta_path = os.path.join(bdir, 'backup.json')
    meta = json.load(open(meta_path, encoding='utf-8')) if os.path.exists(meta_path) else {'tabs': [], 'arc_sizes': {}, 'in_place': []}

    def backup_tab(base):
        if base not in meta['tabs']:
            shutil.copy2(os.path.join(folder, base + '.tab'), os.path.join(bdir, base + '.tab'))
            meta['tabs'].append(base)

    touched = set()
    for name, path in pairs:
        h = int(name[1:], 16) if name.startswith('#') else name_hash(name)
        data = open(path, 'rb').read()
        where = next(((b, i) for b, t in tabs.items() for i, e in enumerate(t['entries']) if e[0] == h), None)
        if where:
            base, i = where
            e = tabs[base]['entries'][i]
            if len(data) <= e[2]:
                key = f'{base}_{e[1]}'
                if not any(w['archive'] == base and w['offset'] == e[1] for w in meta['in_place']):
                    with open(os.path.join(folder, base + '.arc'), 'rb') as f:
                        f.seek(e[1])
                        open(os.path.join(bdir, key + '.orig'), 'wb').write(f.read(e[2]))
                    meta['in_place'].append({'archive': base, 'offset': e[1], 'file': key + '.orig'})
                backup_tab(base)
                with open(os.path.join(folder, base + '.arc'), 'r+b') as f:
                    f.seek(e[1])
                    f.write(data)
                e[2] = len(data)
                touched.add(base)
                print(f'{name} ({h:08X}): {base}, in place, {len(data)} bytes')
                continue
            backup_tab(base)
            del tabs[base]['entries'][i]
            touched.add(base)
            moved = f' (moved from {base})'
        else:
            moved = ' (new entry)'
        arc = os.path.join(folder, into + '.arc')
        size = os.path.getsize(arc)
        meta['arc_sizes'].setdefault(into, size)
        backup_tab(into)
        align = tabs[into]['align']
        dest = (size + align - 1) // align * align
        with open(arc, 'r+b') as f:
            f.seek(size)
            f.write(b'\0' * (dest - size))
            f.write(data)
            end = f.tell()
            f.write(b'\0' * ((-end) % align))
        tabs[into]['entries'].append([h, dest, len(data), 0])
        touched.add(into)
        print(f'{name} ({h:08X}): {into} @ {dest}, {len(data)} bytes{moved}')
    for base in touched:
        save_tab(folder, base, tabs[base])
    json.dump(meta, open(meta_path, 'w', encoding='utf-8'), indent=1)
    # read back
    tabs = load_tabs(folder)
    for name, path in pairs:
        h = int(name[1:], 16) if name.startswith('#') else name_hash(name)
        hits = [(b, e) for b, t in tabs.items() for e in t['entries'] if e[0] == h]
        assert len(hits) == 1, f'{name}: {len(hits)} entries'
        b, e = hits[0]
        with open(os.path.join(folder, b + '.arc'), 'rb') as f:
            f.seek(e[1])
            assert f.read(e[2]) == open(path, 'rb').read(), f'{name}: read-back mismatch'
    print('read-back OK; backup in', bdir)


if __name__ == '__main__':
    main()
