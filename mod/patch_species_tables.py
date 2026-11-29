"""NEEDED for a species with its own id (61+): bigger per-species clothing sense tables in theHunter.exe.

Without it the game stops with a Visual C++ "Runtime Error" (exit code 3) as soon as such an animal senses a hunter:
the tables of clothing sense modifiers are vectors of exactly 61 entries (ids 0-60), built in two places
(SAIClothingModifier::GetClothIndexOrSetup 0x541550 and CPartsManager::GetModelAndAIInfo 0x5A0620), and
CCharacter::GetAIParams throws "invalid vector<T> subscript" for the alligator's id (found 2026-11-28 with
tools/watch_abort.py; analysis/species_ids.md). The patch makes both 100 entries long (ids 61-99, the usable range):
in each place `cmp eax, 61`, `mov ecx, 61` and the end pointer `lea ecx, [reg + 61 * 12]`, same instruction lengths.

This modifies theHunter.exe: only for PCs WITHOUT Windows Smart App Control (it blocks modified programs: the game
would no longer start). Never ship a patched exe; this script may be shipped. Standard library only.

usage (game closed):
    python patch_species_tables.py "<theHunter>"           patch (backup: game\\theHunter.exe.before_species_tables)
    python patch_species_tables.py "<theHunter>" --check   say whether it is patched, change nothing
    python patch_species_tables.py "<theHunter>" --undo    put the original instructions back (the rest is kept)
"""
import os, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_estimate import offset

OLD, NEW, ENTRY = 61, 100, 12


def patches(count):
    """(virtual address, bytes) of the six instructions for tables of `count` entries."""
    out = []
    # (cmp eax, N) (mov ecx, N) (lea ecx, [reg + N*12]); reg: edi (8D 8F) in the first place, ebx (8D 8B) in the other
    for cmp_va, mov_va, lea_va, modrm in ((0x541894, 0x54189F, 0x5418B3, 0x8F), (0x5A072C, 0x5A0737, 0x5A0748, 0x8B)):
        out.append((cmp_va, bytes([0x83, 0xF8, count])))
        out.append((mov_va, b'\xB9' + struct.pack('<I', count)))
        out.append((lea_va, bytes([0x8D, modrm]) + struct.pack('<I', count * ENTRY)))
    return out


def state(data):
    """'original', 'patched' or an error text."""
    for count, name in ((OLD, 'original'), (NEW, 'patched')):
        if all(data[offset(va):offset(va) + len(code)] == code for va, code in patches(count)):
            return name
    return 'this theHunter.exe is not the version the patch was written for (or was changed by something else)'


def patched(root):
    exe = os.path.join(root, 'game', 'theHunter.exe')
    return os.path.exists(exe) and state(open(exe, 'rb').read()) == 'patched'


def main():
    exe = os.path.join(sys.argv[1], 'game', 'theHunter.exe')
    data = bytearray(open(exe, 'rb').read())
    now = state(data)
    if '--check' in sys.argv:
        print(now)
        return
    assert now in ('original', 'patched'), now
    undo = '--undo' in sys.argv
    if now == ('original' if undo else 'patched'):
        print('nothing to do: ' + now)
        return
    backup = exe + '.before_species_tables'
    if not undo and not os.path.exists(backup):
        shutil.copy2(exe, backup)
    for va, code in patches(OLD if undo else NEW):
        data[offset(va):offset(va) + len(code)] = code
    with open(exe, 'wb') as f:
        f.write(data)
    assert state(open(exe, 'rb').read()) == ('original' if undo else 'patched')
    print('species tables patch removed' if undo else
          f'theHunter.exe patched: clothing sense tables now hold {NEW} species')


if __name__ == '__main__':
    main()
