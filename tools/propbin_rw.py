"""Byte-exact read / write of theHunter Classic binary property files.

Tree: Node = list of sections; section = (kind, entries)
  kind 4: entries = [(hash, Node)]
  kind 5: entries = [(hash, type, raw value bytes)]
Usage:
  tree = read(bytes); data = write(tree); write(read(x)) == x
Helpers: prop_int, prop_str build properties; get_prop, children read them.
"""
import struct

SIZES = {1: 4, 2: 4, 4: 8, 5: 12, 6: 16, 7: 36, 8: 48}


def _value_len(d, p, t):
    if t in SIZES:
        return SIZES[t]
    if t == 3:
        return 2 + struct.unpack_from('<H', d, p)[0]
    if t in (9, 10):
        return 4 + 4 * struct.unpack_from('<I', d, p)[0]
    if t == 11:
        return 4 + struct.unpack_from('<I', d, p)[0]
    raise ValueError(f'unknown type {t} at {p}')


def _read_node(d, p):
    nsec = d[p]; p += 1
    node = []
    for _ in range(nsec):
        kind, count = struct.unpack_from('<HH', d, p); p += 4
        entries = []
        if kind == 4:
            for _ in range(count):
                h = struct.unpack_from('<I', d, p)[0]; p += 4
                child, p = _read_node(d, p)
                entries.append((h, child))
        elif kind == 5:
            for _ in range(count):
                h = struct.unpack_from('<I', d, p)[0]; t = d[p + 4]; p += 5
                n = _value_len(d, p, t)
                entries.append((h, t, d[p:p + n])); p += n
        else:
            raise ValueError(f'unknown kind {kind} at {p}')
        node.append((kind, entries))
    return node, p


def read(data):
    node, p = _read_node(data, 0)
    if p != len(data):
        raise ValueError(f'{len(data) - p} bytes left unread')
    return node


def _write_node(node, out):
    out.append(bytes([len(node)]))
    for kind, entries in node:
        out.append(struct.pack('<HH', kind, len(entries)))
        for e in entries:
            if kind == 4:
                out.append(struct.pack('<I', e[0])); _write_node(e[1], out)
            else:
                out.append(struct.pack('<IB', e[0], e[1])); out.append(e[2])


def write(node):
    out = []
    _write_node(node, out)
    return b''.join(out)


def prop_int(h, v):
    return (h, 1, struct.pack('<i', v))


def prop_str(h, s):
    b = s.encode('latin-1')
    return (h, 3, struct.pack('<H', len(b)) + b)


def get_prop(node, h):
    for kind, entries in node:
        if kind == 5:
            for e in entries:
                if e[0] == h:
                    t, raw = e[1], e[2]
                    if t == 1:
                        return struct.unpack('<i', raw)[0]
                    if t == 3:
                        return raw[2:].decode('latin-1')
                    return raw
    return None


def children(node):
    for kind, entries in node:
        if kind == 4:
            yield from entries
