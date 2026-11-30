"""Give the shipped files the species id of the player's game (standard library only).

Only the animal file (its species id) and the trophy descriptions inside the four trophy containers (a_<id>,
s_<id>...) hold the id; ids 59-99 all have two digits, so the containers keep their layout.
"""
import re
import struct

import propbin_rw as P
import sarc

PACKAGED_ID = 61                 # the id the package's files were built with
H_SPECIES_ID = 0x1D2EC2D0


def animal_file(data, species_id):
    """The animal file with `species_id` (the coat entries use the same property name with small numbers)."""
    tree = P.read(data)
    found = []

    def walk(node):
        for kind, entries in node:
            for i, e in enumerate(entries):
                if kind == 4:
                    walk(e[1])
                elif e[0] == H_SPECIES_ID and e[1] == 1 and struct.unpack('<i', e[2])[0] == PACKAGED_ID:
                    entries[i] = P.prop_int(H_SPECIES_ID, species_id)
                    found.append(1)

    walk(tree)
    if len(found) != 1:
        raise ValueError('the animal file does not hold the species id once')
    return P.write(tree)


def trophy_container(data, species_id):
    """A trophy container with a_<id> / s_<id> renumbered."""
    pattern = re.compile(rb'(?<![A-Za-z0-9])([as])_' + str(PACKAGED_ID).encode() + rb'(?![0-9])')
    files = sarc.read(data)
    changed = 0
    for f in files:
        if f[0].endswith('.trophy'):
            f[1], n = pattern.subn(lambda m: m.group(1) + b'_' + str(species_id).encode(), f[1])
            changed += n
    if not changed:
        raise ValueError('no species id found in the trophy container')
    return sarc.compress(sarc.write(files))


def retarget(data, how, species_id):
    """The shipped bytes for `species_id`; how: None, 'animal' or 'trophy' (entries.json)."""
    if how is None or species_id == PACKAGED_ID:
        return data
    if not 59 <= species_id <= 99:
        raise ValueError(f'species id {species_id} out of range')
    return (animal_file if how == 'animal' else trophy_container)(data, species_id)
