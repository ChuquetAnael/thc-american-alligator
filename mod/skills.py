"""The alligator's rows in the hunter skill settings (called by apply.py).

Settings pc10 #8AA2072B lists, for tracking (node 490CBBD2) and spotting (82E234D7), one entry per species keyed by
its name (skill / min_skill / max_skill). CHunterSkills::LoadAnimalBasedSkillInfo walks the species list and skips a
species without an entry, so the new 'american_alligator' (own id since 2026-11-28) had no level at all: the game
asked for a higher level to show its weight and score. Its entries are copies of the T_REX slot's.

usage (game closed), to add them to an install without re-running apply.py:
    python skills.py "<theHunter>"       (backup: apply.py's own, mods/alligator/backup, so apply.py --undo covers it)
"""
import copy, glob, os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import propbin_rw as P
import slot
from avahash import name_hash

SKILLS_FILE = 0x8AA2072B
NODES = (0x490CBBD2, 0x82E234D7)                      # tracking, spotting


def add(data):
    """The settings file with the alligator's two entries (unchanged when they are there)."""
    tree = P.read(data)
    done = []

    def walk(node):
        for kind, entries in node:
            if kind != 4:
                continue
            for key, child in entries:
                if key in NODES:
                    species = next(es for k, es in child if k == 4)
                    by_key = dict(species)
                    if name_hash(slot.KEY) not in by_key:
                        species.append((name_hash(slot.KEY), copy.deepcopy(by_key[name_hash(slot.OLD_KEY)])))
                        species.sort(key=lambda kv: kv[0])
                    done.append(key)
                else:
                    walk(child)

    walk(tree)
    assert sorted(done) == sorted(NODES), done
    return P.write(tree)


def main():
    root = sys.argv[1]
    archives = os.path.join(root, 'game', 'archives')
    found = None
    for tab in glob.glob(os.path.join(archives, '*.tab')):
        raw = open(tab, 'rb').read()
        for i in range((len(raw) - 4) // 16):
            h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
            if h == SKILLS_FILE:
                found = (tab[:-4] + '.arc', off, size)
    with open(found[0], 'rb') as f:
        f.seek(found[1])
        data = f.read(found[2])
    new = add(data)
    if new == data:
        print('the alligator already has its skill entries')
        return
    build = os.path.join(HERE, 'build')
    os.makedirs(build, exist_ok=True)
    path = os.path.join(build, 'hunter_skills.bin')
    open(path, 'wb').write(new)
    subprocess.run([sys.executable, os.path.join(TOOLS, 'arc_put.py'), archives, os.path.join(HERE, 'backup'),
                    f'#{SKILLS_FILE:08X}', path], check=True)
    print(f'alligator tracking and spotting entries added ({len(data)} -> {len(new)} bytes)')


if __name__ == '__main__':
    main()
