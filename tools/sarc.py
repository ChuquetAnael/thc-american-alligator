"""Read and write SARC containers (Avalanche Engine 2), as stored zlib-compressed in the .arc archives.

Layout: u32 4, 'SARC', u32 version (2), u32 directory size, then per file: u32 name length, name,
u32 data offset, u32 data size; the directory is padded to 16 bytes, file data starts right after it and
each file is aligned to 4 bytes. `write(read(x)) == x` holds for the containers tested.

API:
  files = read(raw_or_zlib_bytes)       -> list of [name, data]
  raw   = write(files, version=2)       -> uncompressed SARC bytes
  comp  = compress(raw)                 -> zlib stream as stored in the archives
usage (self-test): python sarc.py <archives folder> <pcN> <container hash>
"""
import struct, zlib


def read(blob):
    if blob[:1] == b'\x78':
        blob = zlib.decompress(blob)
    assert blob[4:8] == b'SARC', 'not a SARC container'
    dirsize = struct.unpack_from('<I', blob, 12)[0]
    p, end, files = 16, 16 + dirsize, []
    while p + 4 <= end:
        ln = struct.unpack_from('<I', blob, p)[0]
        if not ln:
            break
        name = blob[p + 4:p + 4 + ln].rstrip(b'\0').decode('latin-1')
        p += 4 + ln
        off, size = struct.unpack_from('<II', blob, p)
        p += 8
        files.append([name, blob[off:off + size]])
    return files


MIB = 1 << 20


CHUNK = 3 * MIB


def write(files, version=2, big_textures_on_mib=False, chunks=True):
    """chunks (default, 2026-11-26): Avalanche's packing rule, found by comparing their containers (reserve_6.blz,
    wolverine/mallard/gadwall/bobcat/moose/coyote/mandarin_duck.eez: 0 mismatches): files 4-byte aligned, and a file
    of 3 MiB or less that would straddle a 3 MiB boundary starts at that boundary (the game reads containers in 3 MiB
    chunks; a straddling texture renders as noise: the black-and-specks ducks and the tight wolverine.eez).
    big_textures_on_mib: the old guess (every .dds >= 512 KiB on a 1 MiB boundary); wrong, kept for reference only."""
    entries = sum(4 + len(n.encode('latin-1')) + 8 for n, _ in files)
    dirsize = (entries + 15) // 16 * 16
    out = bytearray(struct.pack('<I4sII', 4, b'SARC', version, dirsize))
    offset = 16 + dirsize
    layout = []
    for name, data in files:
        if big_textures_on_mib and name.lower().endswith('.dds'):
            offset = (offset + 15) // 16 * 16
            if len(data) >= 512 * 1024:
                offset = (offset + MIB - 1) // MIB * MIB
        if chunks and len(data) <= CHUNK and offset // CHUNK != (offset + len(data) - 1) // CHUNK:
            offset = (offset // CHUNK + 1) * CHUNK
        layout.append(offset)
        offset = (offset + len(data) + 3) // 4 * 4
    for (name, data), off in zip(files, layout):
        nb = name.encode('latin-1')
        out += struct.pack('<I', len(nb)) + nb + struct.pack('<II', off, len(data))
    out += b'\0' * (16 + dirsize - len(out))
    for (name, data), off in zip(files, layout):
        out += b'\0' * (off - len(out))
        out += data
    return bytes(out)


def write_preserving(original, replace=None, add=None, like=None):
    """Rebuild a container keeping every original file at its original offset (all shifted by whole MiBs so
    every alignment is kept), with same-size replacements and new files appended at the end.
    original: raw or zlib bytes; replace: {name: data} (same size); add: [(name, data)];
    like: {new name: original name}: the new file starts at the same offset modulo 1 MiB as that original file
    (Avalanche's packer puts some files on MiB boundaries by a rule not understood; a copy placed like its source
    keeps whatever that rule gave the source).
    2026-11-26: the directory may hold garbage after its last entry, inside its declared size (Avalanche's
    reserve_6.blz): parsing stops at the first entry that does not fit (before, garbage became bogus entries, the
    likely cause of the 2026-11 wolverine.eez crash in hkBinaryPackfileReader)."""
    if original[:1] == b'\x78':
        original = zlib.decompress(original)
    version, dirsize = struct.unpack_from('<II', original, 8)
    old = []
    p = 16
    while p + 4 <= 16 + dirsize:
        ln = struct.unpack_from('<I', original, p)[0]
        if not ln or ln > 512 or p + 4 + ln + 8 > 16 + dirsize:
            break
        off_, size_ = struct.unpack_from('<II', original, p + 4 + ln)
        if off_ < 16 + dirsize or off_ + size_ > len(original):
            break
        name = original[p + 4:p + 4 + ln].rstrip(b'\0').decode('latin-1')
        p += 4 + ln
        off, size = struct.unpack_from('<II', original, p)
        p += 8
        old.append([name, off, size])
    replace = {k.lower(): v for k, v in (replace or {}).items()}
    add = list(add or [])
    names = [n for n, _, _ in old] + [n for n, _ in add]
    new_dirsize = (sum(4 + len(n.encode('latin-1')) + 8 for n in names) + 15) // 16 * 16
    data_start = min(o for _, o, _ in old)
    shift = 0
    while 16 + new_dirsize > data_start + shift:
        shift += MIB
    end = max(o + s for _, o, s in old) + shift
    layout = [(n, o + shift, s) for n, o, s in old]
    like = {k.lower(): v.lower() for k, v in (like or {}).items()}
    src_off = {n.lower(): o for n, o, _ in old}
    for name, data in add:
        if name.lower() in like:
            want = src_off[like[name.lower()]] % MIB
            start = end // MIB * MIB + want
            if start < end:
                start += MIB
            end = start
        else:
            end = (end + 15) // 16 * 16
        layout.append((name, end, len(data)))
        end += len(data)
    out = bytearray(struct.pack('<I4sII', 4, b'SARC', version, new_dirsize))
    for name, off, size in layout:
        nb = name.encode('latin-1')
        out += struct.pack('<I', len(nb)) + nb + struct.pack('<II', off, size)
    out += b'\0' * (end - len(out))
    for name, off, size in layout[:len(old)]:
        o = next(oo for nn, oo, _ in old if nn == name)
        data = replace.get(name.lower(), original[o:o + size])
        assert len(data) == size, f'{name}: replacement must keep the size'
        out[off:off + size] = data
    for (name, data), (_, off, size) in zip(add, layout[len(old):]):
        out[off:off + size] = data
    return bytes(out)


def write_tail_change(original, replace):
    """Rebuild a container changing files whose new size may differ, without moving anything before them.
    Only the files stored after the first changed one move (kept 4-byte aligned); the directory keeps its size.
    Refuses to move textures (.dds) or animations (.ban): moving them broke textures / crashed the Havok reader.
    original: raw or zlib bytes; replace: {name: data}."""
    if original[:1] == b'\x78':
        original = zlib.decompress(original)
    version, dirsize = struct.unpack_from('<II', original, 8)
    entries = []          # [name, entry position of (offset, size), offset, size] in directory order
    p = 16
    while p + 4 <= 16 + dirsize:
        ln = struct.unpack_from('<I', original, p)[0]
        if not ln:
            break
        name = original[p + 4:p + 4 + ln].rstrip(b'\0').decode('latin-1')
        p += 4 + ln
        off, size = struct.unpack_from('<II', original, p)
        entries.append([name, p, off, size])
        p += 8
    replace = {k.lower(): v for k, v in replace.items()}
    by_offset = sorted(entries, key=lambda e: e[2])
    first = min(e[2] for e in entries if e[0].lower() in replace)
    out = bytearray(original[:first])
    for e in by_offset:
        if e[2] < first:
            continue
        if e[0].lower().endswith(('.dds', '.ban')) and e[0].lower() not in replace:
            raise ValueError(f'{e[0]} would move')
        data = replace.get(e[0].lower(), original[e[2]:e[2] + e[3]])
        out += b'\0' * ((-len(out)) % 4)
        struct.pack_into('<II', out, e[1], len(out), len(data))
        out += data
    return bytes(out)


def write_same_directory(original, replace=None, rename=None, add=None):
    """Like write_tail_change, plus renamed and new files, still without moving any file before the first
    replaced one: the directory keeps its size (renaming files to shorter names frees the room the new entries
    take; raises ValueError when they do not fit), new files go after the last file (16-byte aligned).
    original: raw or zlib bytes; replace: {name: data}; rename: {old name: new name}; add: [(name, data)]."""
    if original[:1] == b'\x78':
        original = zlib.decompress(original)
    version, dirsize = struct.unpack_from('<II', original, 8)
    entries = []          # [name, offset, size] in directory order
    p = 16
    while p + 4 <= 16 + dirsize:
        ln = struct.unpack_from('<I', original, p)[0]
        if not ln:
            break
        name = original[p + 4:p + 4 + ln].rstrip(b'\0').decode('latin-1')
        p += 4 + ln
        off, size = struct.unpack_from('<II', original, p)
        entries.append([name, off, size])
        p += 8
    replace = {k.lower(): v for k, v in (replace or {}).items()}
    rename = {k.lower(): v for k, v in (rename or {}).items()}
    add = list(add or [])
    data_start = min(e[1] for e in entries)
    names = [rename.get(n.lower(), n) for n, _, _ in entries] + [n for n, _ in add]
    used = 16 + sum(4 + len(n.encode('latin-1')) + 8 for n in names)
    if used > 16 + dirsize or 16 + dirsize > data_start:
        raise ValueError(f'directory needs {used - 16} bytes, it holds {dirsize}')
    # data: unchanged up to the first replaced file, then the replaced and following files (4-byte aligned)
    first = min([e[1] for e in entries if e[0].lower() in replace] or [len(original)])
    out = bytearray(original[:first])
    layout = {}
    for e in sorted(entries, key=lambda e: e[1]):
        if e[1] < first:
            layout[e[0]] = (e[1], e[2])
            continue
        if e[0].lower().endswith(('.dds', '.ban')) and e[0].lower() not in replace:
            raise ValueError(f'{e[0]} would move')
        data = replace.get(e[0].lower(), original[e[1]:e[1] + e[2]])
        out += b'\0' * ((-len(out)) % 4)
        layout[e[0]] = (len(out), len(data))
        out += data
    added = []
    for name, data in add:
        out += b'\0' * ((-len(out)) % 16)
        added.append((name, len(out), len(data)))
        out += data
    directory = bytearray()
    for (name, _, _), new_name in zip(entries, names):
        nb = new_name.encode('latin-1')
        directory += struct.pack('<I', len(nb)) + nb + struct.pack('<II', *layout[name])
    for name, off, size in added:
        nb = name.encode('latin-1')
        directory += struct.pack('<I', len(nb)) + nb + struct.pack('<II', off, size)
    out[16:16 + dirsize] = bytes(directory) + b'\0' * (dirsize - len(directory))
    return bytes(out)


def compress(raw):
    return zlib.compress(raw, 9)


def get(files, name):
    return next(d for n, d in files if n.lower() == name.lower())


def put(files, name, data, new_name=None):
    for f in files:
        if f[0].lower() == name.lower():
            f[1] = data
            if new_name:
                f[0] = new_name
            return
    raise KeyError(name)


if __name__ == '__main__':
    import os, sys
    folder, base, h = sys.argv[1], sys.argv[2], int(sys.argv[3], 16)
    raw = open(os.path.join(folder, base + '.tab'), 'rb').read()
    for i in range((len(raw) - 4) // 16):
        eh, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
        if eh == h:
            with open(os.path.join(folder, base + '.arc'), 'rb') as f:
                f.seek(off)
                data = zlib.decompress(f.read(size))
            files = read(data)
            same = write(files) == data
            print(f'{len(files)} files, rebuild identical: {same}')
            for n, d in files:
                print(f'  {len(d):9} {n}')
            break
