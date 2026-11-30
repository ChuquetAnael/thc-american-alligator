"""Take the alligator's additions to the shared property files out of this PC's install, and check them.

usage: python make_patches.py "<theHunter>"     writes installer/patches.json
Check: the file before the alligator + the patch must hold exactly what the installed file holds.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'installer'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
import analyze
import merge
import propbin_rw as P

SPECIES_ID = 61                      # the alligator's id on this PC
# shared property files (DESIGN.md): name in the patch file -> archive entry hash
FILES = {'ragdoll_settings': 0x83AEC4B5, 'clue_table': 0xD533E076, 'trophy_item': 0x8EDB6B32,
         'paperdoll': 0xFDCE68EA, 'species_list': 0x599EC7BD, 'hunter_skills': 0x8AA2072B,
         'sound_settings': 0xFBA7C251, 'trophy_poses': 0xE51E903B}


def same(a, b):
    """Equal content, whatever the order of the entries."""
    def norm(node):
        return sorted((kind, sorted((e[0], norm(e[1])) if kind == 4 else e for e in entries))
                      for kind, entries in node if entries)
    return norm(P.read(a)) == norm(P.read(b))


def main():
    changed = analyze.before_and_now(os.path.join(sys.argv[1], 'game', 'archives'))
    patches, bad = {}, 0
    for name, h in FILES.items():
        before, now = changed[h]
        ops = merge.extract(before, now, SPECIES_ID, id_values=name == 'species_list')
        result = merge.apply(before, ops, SPECIES_ID)
        exact = result == now
        ok = exact or same(result, now)
        bad += not ok
        twice = merge.apply(result, ops, SPECIES_ID) == result
        patches[name] = {'entry': h, 'ops': ops}
        print(f"  {name:17} {len(ops):3} additions  {'byte identical' if exact else 'same content' if ok else 'DIFFERENT'}"
              f"{'' if twice else '  NOT IDEMPOTENT'}")
    with open(os.path.join(HERE, 'installer', 'patches.json'), 'w', encoding='utf-8') as f:
        json.dump(patches, f, separators=(',', ':'))
    print('patches.json written,', bad, 'mismatch(es)')


if __name__ == '__main__':
    main()
