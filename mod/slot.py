"""The alligator's own species slot: its names and its species id (shared by every alligator script).

Since 2026-11-28 the alligator is a species of its own instead of the T_REX slot (id 56): a new row of the game's
species list settings\\animal_types.bin, key 'american_alligator', at the id tools/species_ids.py gives (the next free
one: 61 on a clean install, 62 when another mod already took 61...). Every script asks species_id(root) instead of
hard-coding a number; mods/alligator/apply.py adds the game row and claims the id in <theHunter>\\species_registry.json.

What changes with an id above 60 (analysis/species_ids.md): no dog tracking/retrieval, no trophy pose pack unless
theHunter.exe is patched (patch_poses.py, optional, never shipped), can_fight must stay 0 (it is), id 61 = INVALID in
the exe (scents and electronic callers made for it are ignored: the alligator has none).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
import species_ids

KEY = 'american_alligator'          # animal_types.bin row key = animal file type name = server short name
DEFINE = 'AMERICAN_ALLIGATOR'       # server / web define (lower case = KEY: picture folders, locale key)
NAME_EN = 'American Alligator'
LOC_KEY = f'[hun_species_{KEY}]'    # the game's localization table key
ANIMAL_FILE = f'animal_type_{KEY}.bin'                          # the game reads animal files by bare name
ANIMAL_PATH = f'settings\\animal_types\\{ANIMAL_FILE}'          # what the animal_types.bin row names
FEATURES_FILE = f'{KEY}.bin'                                     # settings/animal_features/<type name>.bin
MOD = 'American Alligator (mods/alligator)'
# the T_REX slot the alligator used until 2026-11-28 (cleaned up by the scripts: see README)
OLD_ID, OLD_KEY, OLD_DEFINE = 56, 't_rex', 'T_REX'


def species_id(root, must_exist=True):
    """The alligator's id in the install at <root>. must_exist: the game row must already be there (every script but
    apply.py, which adds it). Stops on an id allocation problem."""
    pick = species_ids.pick(root, KEY)
    if pick['problems']:
        sys.exit('species ids: ' + '; '.join(pick['problems']))
    if must_exist and pick['action'] != 'reuse':
        sys.exit(f"the game has no '{KEY}' species yet: run mods/alligator/apply.py first")
    return pick['id']
