"""Read or replace one Python module inside a PyInstaller executable (CArchive + PYZ), in place.

The Reloaded server (TheHunterServer.exe) is a PyInstaller build. Each PYZ module is a zlib-compressed marshal
of the module's code object. write_module() recompresses the new marshal bytes and writes them into the module's
existing slot (zlib ignores the bytes after the end of the stream, so a shorter blob is padded with zeros); the
archive layout and every offset stay the same. It fails when the new blob does not fit.

Python 3.15 code objects cannot be built by an older Python, so callers edit the marshal bytes directly
(constants such as tuples of ints and strings), see mods/wolverine_redfeather/apply.py.

usage: python pyz_module.py <exe> <module name> <out file>     extract the module's marshal bytes
"""
import marshal, struct, sys, zlib

MAGIC = b'MEI\014\013\012\013\016'


def _pyz(data):
    """(offset of the PYZ inside the exe, its length)."""
    pos = data.rfind(MAGIC)
    # cookie: magic(8) len(4) toc_off(4) toc_len(4) pyver(4) pylib(64)
    pkg_len, toc_off, toc_len, _ = struct.unpack_from('!IIII', data, pos + 8)
    start = pos + 88 - pkg_len
    p = start + toc_off
    while p < start + toc_off + toc_len:
        entry_len, doff, dlen, ulen, flag, typ = struct.unpack_from('!IIIIBc', data, p)
        if typ == b'z':
            assert not flag, 'compressed PYZ entry: not supported'
            assert data[start + doff:start + doff + 4] == b'PYZ\0'
            return start + doff, dlen
        p += entry_len
    raise ValueError('no PYZ in this executable')


def _slot(data, name):
    base, _ = _pyz(data)
    toc_pos = struct.unpack_from('!I', data, base + 8)[0]
    toc = marshal.loads(data[base + toc_pos:])
    toc = dict(toc.items() if isinstance(toc, dict) else toc)
    ispkg, moff, mlen = toc[name]
    return base + moff, mlen


def read_module(data, name):
    off, mlen = _slot(data, name)
    return zlib.decompress(data[off:off + mlen])


def write_module(data, name, code):
    """New exe bytes with the module's marshal bytes replaced (same slot)."""
    off, mlen = _slot(data, name)
    blob = zlib.compress(code, 9)
    if len(blob) > mlen:
        raise ValueError(f'{name}: {len(blob)} compressed bytes, the slot holds {mlen}')
    out = bytearray(data)
    out[off:off + mlen] = blob + b'\0' * (mlen - len(blob))
    return bytes(out)


if __name__ == '__main__':
    open(sys.argv[3], 'wb').write(read_module(open(sys.argv[1], 'rb').read(), sys.argv[2]))


def int_tuples(code):
    """Every small marshalled tuple of ints in `code` (any ref flag), as lists: an element stored as a back
    reference ('r' + index) reads None. Used to tell whether a species id is already in a scorer rule whatever the
    marshal flags (a module re-marshalled inside another one, e.g. mods/crocodile_test's wrapper, flags differently)."""
    import re as _re
    out = []
    for m in _re.finditer(rb'[\x29\xa9]', code):
        n = code[m.end()] if m.end() < len(code) else 0
        p, vals = m.end() + 1, []
        for _ in range(n):
            tag = code[p:p + 1]
            if tag in (b'i', b'\xe9'):
                vals.append(struct.unpack_from('<i', code, p + 1)[0])
            elif tag == b'r':
                vals.append(None)
            else:
                break
            p += 5
        if n and len(vals) == n:
            out.append(vals)
    return out
