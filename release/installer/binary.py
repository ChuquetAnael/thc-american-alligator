"""The shared files that are not property trees: the translation table and the sound bank and project
(standard library only). The sound code is the mod's own sound.py (copied into the package with its clips)."""
import slot
import sound
import species_names


def localization(data):
    """The game's translation table with the alligator's name row (replaced when present, every other row kept)."""
    marker = f'#D#{slot.LOC_KEY}#D#'.encode()
    lines = [line for line in data.split(b'\n') if line and not line.startswith(marker)]
    row = '#D#,#D#'.join([f'#D#{slot.LOC_KEY}'] + species_names.NAMES[slot.KEY] + ['XXXX#D#']).encode('utf-8')
    if row.count(b'#D#,#D#') != lines[0].count(b'#D#,#D#'):
        raise ValueError('the translation table does not have the expected columns')
    return b'\n'.join(lines) + b'\n' + row + b'\n'


def sounds(bank, project):
    """(global sample bank, FMOD project) with the alligator's calls, built from the player's own files."""
    new_bank, first_sample = sound.fsb(bank)
    return new_bank, sound.fev(project, first_sample)
