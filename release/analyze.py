"""What the alligator changes in the files it shares with the game: before (apply.py's backup) against now.

usage: python analyze.py "<theHunter>"     read-only; prints, for each shared archive entry, its format and the
changed parts. Used to design the standalone installer's merge steps.
"""
import glob, json, os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
BACKUPS = os.path.join(HERE, '..', 'alligator', 'backup')
sys.path.insert(0, TOOLS)
import propbin_rw as P
import sarc


def tab_entries(path):
    return {h: (off, size) for h, off, size, _ in struct.iter_unpack('<IIII', open(path, 'rb').read()[4:])}


def before_and_now(archives):
    """{hash: (before bytes, now bytes)} of every entry that existed before the alligator and differs now."""
    meta = json.load(open(os.path.join(BACKUPS, 'backup.json'), encoding='utf-8'))
    saved = {(w['archive'], w['offset']): w['file'] for w in meta['in_place']}
    old, new = {}, {}
    for tab in sorted(glob.glob(os.path.join(archives, '*.tab'))):
        base = os.path.basename(tab)[:-4]
        kept = os.path.join(BACKUPS, base + '.tab')
        for h, v in tab_entries(tab).items():
            new[h] = (base,) + v
        for h, v in tab_entries(kept if os.path.exists(kept) else tab).items():
            old[h] = (base,) + v

    def read(base, off, size):
        with open(os.path.join(archives, base + '.arc'), 'rb') as f:
            f.seek(off)
            return f.read(size)

    out = {}
    for h, (base, off, size) in old.items():
        if h not in new:
            continue
        if (base, off) in saved:                      # rewritten in place: the original bytes are in the backup
            before = open(os.path.join(BACKUPS, saved[(base, off)]), 'rb').read()[:size]
        else:
            before = read(base, off, size)
        now = read(*new[h])
        if before != now:
            out[h] = (before, now)
    return out


def tree_changes(a, b, path=()):
    """Changed, added and removed properties of two property trees (by key path)."""
    def index(node):
        d = {}
        for kind, entries in node:
            for e in entries:
                d[(kind, e[0])] = e
        return d

    x, y = index(a), index(b)
    out = []
    for key in sorted(set(x) | set(y)):
        here = path + (key[1],)
        if key not in x:
            out.append(('added', here, 'node' if key[0] == 4 else 'value'))
        elif key not in y:
            out.append(('removed', here, 'node' if key[0] == 4 else 'value'))
        elif key[0] == 4:
            out += tree_changes(x[key][1], y[key][1], here)
        elif x[key] != y[key]:
            out.append(('changed', here, 'value'))
    return out


def describe(data):
    try:
        return 'property tree', P.read(data)
    except Exception:
        pass
    try:
        files = sarc.read(data)
        if files:
            return 'container', dict((n, d) for n, d in files)
    except Exception:
        pass
    return 'binary', data


def main():
    archives = os.path.join(sys.argv[1], 'game', 'archives')
    for h, (before, now) in sorted(before_and_now(archives).items()):
        kind, a = describe(before)
        kind2, b = describe(now)
        print(f'#{h:08X}  {kind}  {len(before)} -> {len(now)} bytes')
        if kind == kind2 == 'property tree':
            changes = tree_changes(a, b)
            count = {}
            for what, path, _ in changes:
                count[what] = count.get(what, 0) + 1
            print('     ', count)
            for what, path, node in changes[:6]:
                print('        %-7s %-5s %s' % (what, node, '/'.join('%08X' % p for p in path)))
        elif kind == kind2 == 'container':
            changed = [n for n in a if n in b and a[n] != b[n]]
            print('      files changed', changed[:6], 'added', [n for n in b if n not in a][:6],
                  'removed', [n for n in a if n not in b][:6])
        elif kind2 == 'binary':
            n = min(len(before), len(now))
            diff = [i for i in range(n) if before[i] != now[i]] if n < 3_000_000 else None
            head = now[:16]
            same = 'appended only' if now.startswith(before) else \
                   (f'{len(diff)} bytes differ' if diff is not None else 'large')
            print('     ', head, same, ('first diff at %d' % diff[0]) if diff else '')


if __name__ == '__main__':
    main()
