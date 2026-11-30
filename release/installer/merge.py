"""Add the alligator's elements to the player's own property files (standard library only).

A patch is a list of operations taken from the developer's files (extract): the property or node that the alligator
added, with its path. Applying inserts it into the player's version of the same file and leaves everything else as it
is, so other mods' and game updates' changes stay. Two lists are read by position (trophy_item.bin: the keys are
name_hash('trophy_animal_<n>')): their new element takes the next free number. The species id is not fixed: strings
a_<id> / s_<id>... and the id of the species list row are stored as placeholders.
"""
import struct

import propbin_rw as P
from avahash import name_hash

# node path -> name of its position keys
INDEXED = {(0xF089B24F,): 'trophy_skull', (0xFD41EE58,): 'trophy_animal'}
ID_MARK = '{id}'


def children(node):
    """{key: child node} of every sub-node."""
    return {e[0]: e[1] for kind, entries in node if kind == 4 for e in entries}


def values(node):
    return {e[0]: e for kind, entries in node if kind == 5 for e in entries}


def walk_to(tree, path):
    node = tree
    for key in path:
        node = children(node)[key]
    return node


def added(before, now, path=()):
    """[(path of the parent node, kind 4 or 5, key)] of what `now` has and `before` does not."""
    out = []
    old_nodes, old_values = children(before), values(before)
    for key, child in children(now).items():
        if key not in old_nodes:
            out.append((path, 4, key))
        else:
            out += added(old_nodes[key], child, path + (key,))
    for key in values(now):
        if key not in old_values:
            out.append((path, 5, key))
    return out


def mark(entry, species_id, id_values):
    """A value as stored in a patch: [type, hex], with the species id replaced by a placeholder."""
    _, kind, raw = entry
    if kind == 3:
        text = raw[2:].decode('latin-1')
        for form in (f'a_{species_id}', f's_{species_id}'):
            if text.rstrip('\0') == form or text.startswith(form + '_'):
                return [kind, None, text.replace(form, form[:2] + ID_MARK, 1)]
    if kind == 1 and id_values and struct.unpack('<i', raw)[0] == species_id:
        return [kind, None, ID_MARK]
    return [kind, raw.hex()]


def unmark(key, stored, species_id):
    kind = stored[0]
    if stored[1] is not None:
        return (key, kind, bytes.fromhex(stored[1]))
    if kind == 1:
        return (key, kind, struct.pack('<i', species_id))
    text = stored[2].replace(ID_MARK, str(species_id)).encode('latin-1')
    return (key, kind, struct.pack('<H', len(text)) + text)


def pack_node(node, species_id, id_values):
    return [[kind, [[e[0], pack_node(e[1], species_id, id_values)] if kind == 4 else
                    [e[0]] + mark(e, species_id, id_values) for e in entries]] for kind, entries in node]


def unpack_node(stored, species_id):
    return [(kind, [(e[0], unpack_node(e[1], species_id)) if kind == 4 else unmark(e[0], e[1:], species_id)
                    for e in entries]) for kind, entries in stored]


def extract(before, now, species_id, id_values=False):
    """The patch turning `before` into `now` (bytes). id_values: integers equal to the species id are the id."""
    a, b = P.read(before), P.read(now)
    ops = []
    for path, kind, key in added(a, b):
        parent = walk_to(b, path)
        op = {'path': list(path), 'kind': kind, 'key': key}
        if kind == 4:
            op['node'] = pack_node(children(parent)[key], species_id, id_values)
        else:
            op['value'] = mark(values(parent)[key], species_id, id_values)
        if path in INDEXED:
            prefix = INDEXED[path]
            numbers = {name_hash(f'{prefix}_{i}'): i for i in range(1000)}
            op['index'] = [prefix, numbers[key]]
        ops.append(op)
    ops.sort(key=lambda o: (o['path'], o.get('index', ['', 0])[1]))
    return ops


def insert(entries, key, item):
    """Insert keeping the file's key order (the game's lists are sorted by key)."""
    at = next((i for i, e in enumerate(entries) if e[0] > key), len(entries))
    entries.insert(at, item)


def section(node, kind):
    for k, entries in node:
        if k == kind:
            return entries
    entries = []
    node.append((kind, entries))
    return entries


def apply(data, ops, species_id):
    """`data` (a property file) with the patch's elements added; those already there are left alone."""
    tree = P.read(data)
    for op in ops:
        parent = walk_to(tree, op['path'])
        kind = op['kind']
        item = unpack_node(op['node'], species_id) if kind == 4 else unmark(op['key'], op['value'], species_id)
        entries = section(parent, kind)
        key = op['key']
        if 'index' in op:
            prefix = op['index'][0]
            if any(child == item for _, child in entries):
                continue
            key = name_hash(f'{prefix}_{len(entries)}')
        elif any(e[0] == key for e in entries):
            continue
        insert(entries, key, (key, item) if kind == 4 else item)
    return P.write(tree)
