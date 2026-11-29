"""OPTIONAL: the alligator's trophy shot pose pack (item 1233) with its own species id (61+). Patches theHunter.exe.

This modifies theHunter.exe, so it is only for PCs WITHOUT Windows Smart App Control (it blocks modified programs: the
game would no longer start). Never ship a patched exe; this script may be shipped. Standard library only.

usage (game closed; run it BEFORE mods/alligator/apply.py, which installs the pose data only when the exe is patched
for the alligator's current id; run both again if that id changes):
    python patch_poses.py "<theHunter>"           patch (backup: game\\theHunter.exe.before_alligator_poses)
    python patch_poses.py "<theHunter>" --check   say whether it is patched and for which id, change nothing
    python patch_poses.py "<theHunter>" --undo    put the original instructions back (the rest of the exe is kept)

Why: CTrophyAnimalPoses (the trophy shot pose pie menu) only knows species 0-60. Its constructor (0x74DF70) loops over
the ids 0..60 (`cmp eax, 0x3D` at 0x74E31F), asks GetAnimalNameByType (0x74EE20: names[type] from a 61-entry table at
0x103CAF8, no bounds check) for "trophy_animal_poses_<name>" in settings\\trophy_poses.bin and keeps the pose pack per
type (std::map m_AnimalPoseIds, read by HasAvailablePoses); the menu's show/hide events are named after the same name.
Patch: the loop runs to the alligator's id, and GetAnimalNameByType gives the alligator's id the T_REX name (56: its
pose data, trophy.py, kept the T_REX names) and every other id above 60 a name without a pose pack
(DOG_LABRADOR_RETRIEVER), instead of reading past the table (other mods' species, e.g. an id 61 Arctic Wolf).
Hook: the 6 bytes `mov eax,[esp+0x44] / mov eax,[eax]` at 0x74EE51 (no relocation in them; the next instruction holds
one and is left alone) jump to a routine after patch_estimate.py's in the unused end of the code section. Same exe as
patch_estimate.py (the one theHunter_F.pdb matches).
"""
import os, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from patch_estimate import offset, text_header, code_size, TEXT_RAW, TEXT_RVA

HOOK_VA, BACK_VA, ORIGINAL = 0x74EE51, 0x74EE57, bytes.fromhex('8b4424448b00')
NEXT = bytes.fromhex('8b0c85f8ca0301')                  # mov ecx, [eax*4 + 0x103CAF8] (the name table): checked only
LOOP_VA, LOOP_ORIGINAL = 0x74E31F, bytes.fromhex('83f83d')       # cmp eax, 61 (end of the constructor's loop)
CAVE_VA = 0xD594E0                                      # after patch_estimate.py's routine (0xD59470..0xD594D6)
EXE_TYPES, T_REX, NO_POSES = 61, 56, 22                 # 22 = DOG_LABRADOR_RETRIEVER: has no pose pack


def routine(species_id):
    code = bytearray(ORIGINAL)                           # mov eax, [esp+0x44] ; mov eax, [eax]   (the EAnimalType)
    code += bytes([0x83, 0xF8, EXE_TYPES, 0x72, 0x11])   # cmp eax, 61 ; jb back   (the game's own species)
    code += bytes([0x83, 0xF8, species_id, 0x75, 0x07])  # cmp eax, <id> ; jne other
    code += b'\xB8' + struct.pack('<i', T_REX) + b'\xEB\x05'      # mov eax, 56 ; jmp back
    code += b'\xB8' + struct.pack('<i', NO_POSES)        # other: mov eax, 22
    code += b'\xE9' + struct.pack('<i', BACK_VA - (CAVE_VA + len(code) + 5))     # back: jmp 0x74EE57
    assert code[len(ORIGINAL) + 4] == 0x11 and len(code) == 6 + 5 + 5 + 7 + 5 + 5
    return bytes(code)


def hook():
    return b'\xE9' + struct.pack('<i', CAVE_VA - (HOOK_VA + 5)) + b'\x90'


def state(data):
    """('original', None), ('patched', species id) or (error text, None)."""
    if data[offset(BACK_VA):offset(BACK_VA) + len(NEXT)] != NEXT:
        return 'this theHunter.exe is not the version the patch was written for', None
    here, loop = data[offset(HOOK_VA):offset(HOOK_VA) + 6], data[offset(LOOP_VA):offset(LOOP_VA) + 3]
    if here == ORIGINAL and loop == LOOP_ORIGINAL:
        return 'original', None
    if here == hook() and loop[:2] == LOOP_ORIGINAL[:2]:
        sid = data[offset(CAVE_VA) + 13]
        if data[offset(CAVE_VA):offset(CAVE_VA) + len(routine(sid))] == routine(sid) and loop[2] == sid + 1:
            return 'patched', sid
    return 'the trophy pose code was already changed by something else', None


def patched_for(root):
    """The species id the installed theHunter.exe is patched for, or None."""
    exe = os.path.join(root, 'game', 'theHunter.exe')
    if not os.path.exists(exe):
        return None
    now, sid = state(open(exe, 'rb').read())
    return sid if now == 'patched' else None


def main():
    root = sys.argv[1]
    exe = os.path.join(root, 'game', 'theHunter.exe')
    backup = exe + '.before_alligator_poses'
    data = bytearray(open(exe, 'rb').read())
    now, sid = state(data)
    if '--check' in sys.argv:
        print(now + (f' for species id {sid}' if sid is not None else ''))
        return
    assert now in ('original', 'patched'), now
    header = text_header(data)
    vsize, rva, raw_size = struct.unpack_from('<III', data, header + 8)
    assert rva == TEXT_RVA
    cave = offset(CAVE_VA)
    if '--undo' in sys.argv:
        if now == 'original':
            print('not patched: nothing to undo')
            return
        data[offset(HOOK_VA):offset(HOOK_VA) + 6] = ORIGINAL
        data[offset(LOOP_VA):offset(LOOP_VA) + 3] = LOOP_ORIGINAL
        data[cave:cave + len(routine(sid))] = bytes(len(routine(sid)))
        struct.pack_into('<I', data, header + 8, code_size(data))
    else:
        import slot
        species_id = slot.species_id(root, must_exist=False)
        assert EXE_TYPES <= species_id < 127, f'species id {species_id}: nothing to patch (or out of range)'
        code = routine(species_id)
        assert cave + len(code) <= TEXT_RAW + raw_size, 'no room after the code'
        assert now == 'patched' or not any(data[cave:cave + len(code)]), 'the free space is already used'
        if now == 'original' and not os.path.exists(backup):
            shutil.copy2(exe, backup)
        data[cave:cave + len(code)] = code
        data[offset(HOOK_VA):offset(HOOK_VA) + 6] = hook()
        data[offset(LOOP_VA):offset(LOOP_VA) + 3] = LOOP_ORIGINAL[:2] + bytes([species_id + 1])
        struct.pack_into('<I', data, header + 8, max(vsize, code_size(data)))
    with open(exe, 'wb') as f:
        f.write(data)
    print('trophy pose patch removed' if '--undo' in sys.argv else
          f'theHunter.exe patched: species {species_id} uses the T_REX pose pack and menu (run mods/alligator/apply.py)')


if __name__ == '__main__':
    main()
