"""OPTIONAL: the in-game score estimate of the alligator (length in cm). Without it the HunterMate shows "Score: 0".

This modifies theHunter.exe, so it is only for PCs WITHOUT Windows Smart App Control (it blocks modified programs: the
game would no longer start). Everything else of the alligator works without it. Standard library only.

usage (game closed):
    python patch_estimate.py "<theHunter>"           patch (backup: game\\theHunter.exe.before_alligator_estimate)
    python patch_estimate.py "<theHunter>" --check   say whether it is patched, change nothing
    python patch_estimate.py "<theHunter>" --undo    put the original instructions back (the rest of the exe is kept)

How: SAnimalScoring::CalcScore (0x62B370) picks a formula by species id and has none for the alligator (it falls to the
antler formula, which finds nothing: 0). The 5 bytes `cmp edi,7 / jne` at 0x62B3BA jump to a small routine written in the unused
end of the code section: the alligator's species id (slot.py, read from the install) returns the length in cm from the weight (same formula as size.py and the server's
scorer patch), any other species goes on as before. The routine is position independent (the exe is relocated at load).
The bounds of the estimate's range are in the game data (american_alligator.bin, installed by apply.py). Run it again
when the alligator's id changes (2026-11-28: 56 -> its own id).
"""
import os, shutil, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import size as AS

TEXT_RAW, TEXT_RVA = 0x400, 0x1000
TEXT_VSIZE = 0x958464                                   # code size of the original exe (the routine is added after it)
HOOK_VA, CAVE_VA = 0x62B3BA, 0xD59470                   # CAVE: zeros after the code section's last function
BACK_PHEASANT, BACK_OTHER, DONE = 0x62B3BF, 0x62B3D5, 0x62B6C6
ORIGINAL = bytes.fromhex('83ff077516')                  # cmp edi, 7 ; jne 0x62B3D5
CONTEXT_VA, CONTEXT = 0x62B3AB, bytes.fromhex('8b861c1200008b48048b79048b4108')
EPILOGUE = bytes.fromhex('8b8c2458030000')              # mov ecx, [esp+0x358] at DONE
KG_SLOT = 0x12A8                                        # CAnimal weight, kg


def offset(va):
    return va - 0x400000 - TEXT_RVA + TEXT_RAW


def coefficients():
    """length_cm = a + b x kg, between lo and hi (mods/alligator/size.py)."""
    metres = 100 * AS.MODEL_LENGTH
    span = AS.SIZE_MAX - AS.SIZE_MIN
    kg = AS.KG_MALE_MAX - AS.KG_FEMALE_MIN
    a = metres * (AS.SIZE_MIN + span * (0.1 - AS.KG_FEMALE_MIN / kg))
    b = metres * span / kg
    return a, b, metres * AS.SIZE_MIN, metres * AS.SIZE_MAX


def routine(species_id):
    a, b, lo, hi = coefficients()
    code = bytearray()

    def rel32(opcode, target):
        code.extend(opcode)
        code.extend(struct.pack('<i', target - (CAVE_VA + len(code) + 4)))

    def constant(value):                                 # mov dword [esp+0x10], value
        code.extend(b'\xC7\x44\x24\x10' + struct.pack('<f', value))

    def sse(op):                                         # <op> xmm0, [esp+0x10]
        code.extend(bytes([0xF3, 0x0F, op, 0x44, 0x24, 0x10]))

    code.extend(bytes([0x83, 0xFF, species_id]))         # cmp edi, <id> (imm8: id < 128)
    code.extend(b'\x0F\x85\x00\x00\x00\x00')             # jne other (filled below)
    jne = len(code)
    constant(b)
    code.extend(b'\xF3\x0F\x10\x86' + struct.pack('<I', KG_SLOT))     # movss xmm0, [esi+kg]
    sse(0x59)                                            # mulss
    constant(a)
    sse(0x58)                                            # addss
    constant(lo)
    sse(0x5F)                                            # maxss
    constant(hi)
    sse(0x5D)                                            # minss
    sse(0x11)                                            # movss [esp+0x10], xmm0
    code.extend(b'\xD9\x44\x24\x10')                     # fld dword [esp+0x10]
    rel32(b'\xE9', DONE)
    code[jne - 4:jne] = struct.pack('<i', len(code) - jne)
    code.extend(b'\x83\xFF\x07')                         # other: cmp edi, 7
    rel32(b'\x0F\x85', BACK_OTHER)
    rel32(b'\xE9', BACK_PHEASANT)
    return bytes(code)


def hook():
    return b'\xE9' + struct.pack('<i', CAVE_VA - (HOOK_VA + 5))


def text_header(data):
    """File offset of the code section's header."""
    pe = struct.unpack_from('<I', data, 0x3C)[0]
    assert data[pe:pe + 4] == b'PE\0\0', 'not a Windows program'
    first = pe + 24 + struct.unpack_from('<H', data, pe + 20)[0]
    assert data[first:first + 5] == b'.text', 'unexpected first section'
    return first


def code_size(data):
    """Code section size covering the original code and every routine written after it (this one, patch_poses.py's)."""
    header = text_header(data)
    raw_size = struct.unpack_from('<I', data, header + 16)[0]
    tail = data[TEXT_RAW + TEXT_VSIZE:TEXT_RAW + raw_size]
    return TEXT_VSIZE + max((i + 1 for i, b in enumerate(tail) if b), default=0)


def state(data):
    """'original', 'patched', or an error text."""
    if data[offset(CONTEXT_VA):offset(CONTEXT_VA) + len(CONTEXT)] != CONTEXT \
            or data[offset(DONE):offset(DONE) + len(EPILOGUE)] != EPILOGUE:
        return 'this theHunter.exe is not the version the patch was written for'
    here = data[offset(HOOK_VA):offset(HOOK_VA) + 5]
    if here == ORIGINAL:
        return 'original'
    if here == hook():
        return 'patched'
    return 'the score function was already changed by something else'


def main():
    exe = os.path.join(sys.argv[1], 'game', 'theHunter.exe')
    backup = exe + '.before_alligator_estimate'
    data = bytearray(open(exe, 'rb').read())
    now = state(data)
    if '--check' in sys.argv:
        print(now)
        return
    assert now in ('original', 'patched'), now
    import slot
    species_id = slot.species_id(sys.argv[1], must_exist=False)
    assert 0 < species_id < 128
    at, cave, code = offset(HOOK_VA), offset(CAVE_VA), routine(species_id)
    if '--undo' in sys.argv:
        if now == 'original':
            print('not patched: nothing to undo')
            return
        data[at:at + 5] = ORIGINAL
        data[cave:cave + len(code)] = bytes(len(code))
        struct.pack_into('<I', data, text_header(data) + 8, code_size(data))
    else:
        header = text_header(data)
        vsize, rva, raw_size = struct.unpack_from('<III', data, header + 8)
        assert rva == TEXT_RVA and cave + len(code) <= TEXT_RAW + raw_size, 'no room after the code'
        assert now == 'patched' or not any(data[cave:cave + len(code)]), 'the free space is already used'
        if now == 'original' and not os.path.exists(backup):
            shutil.copy2(exe, backup)
        data[cave:cave + len(code)] = code
        data[at:at + 5] = hook()
        struct.pack_into('<I', data, header + 8, max(vsize, cave + len(code) - TEXT_RAW))
    with open(exe, 'wb') as f:
        f.write(data)
    print('score estimate patch removed' if '--undo' in sys.argv else
          f'theHunter.exe patched ({len(code)} bytes added): species {species_id}\'s estimate is its length in cm')


if __name__ == '__main__':
    main()
