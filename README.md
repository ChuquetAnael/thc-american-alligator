# American alligator for theHunter Classic

A fan-made mod that adds the **American alligator** to *theHunter Classic* as a new huntable species in the Rougarou
Bayou reserve, played offline with Luke JC's *theHunter Classic Reloaded* server mod (the official servers closed).

![Alligator walking](screenshots/pose_walking.webp)

## Download

**Version 1.0 is out: [American Alligator on GameBanana](https://gamebanana.com/mods/748140).** Free.

You need theHunter Classic (Steam) with theHunter Classic Reloaded, and Python 3.8 or newer. Windows **Smart App
Control** must be off (see below). How to install, update and uninstall: [release/README.txt](release/README.txt).

## What the mod adds

- A species of its own (not a re-skin of an existing animal), with its own model, skeleton and about 100 animations
- Swimming, walking, running, charging, and a ragdoll with hit organs
- Coats from common to rare (piebald, leucistic, melanistic, albino)
- Its own bellow and threat sounds, footprints, droppings and HunterMate pictures
- Score by body length, mission arc, kill page and statistics pictures
- Lodge trophies, wall plaques, trophy shot poses and a skull trophy

| Bellowing | Resting | Gaping |
|---|---|---|
| ![](screenshots/pose_head_up.webp) | ![](screenshots/pose_lying.webp) | ![](screenshots/pose_mouth_open.webp) |

![Skull trophy model](screenshots/skull_model.png)

## State of this repository

This repository shows **how the mod is made**. It is **not the download** of the mod: get it from the GameBanana page
above.

- It holds the Python scripts that build the mod from an installed copy of the game, and the code of the installer.
- It holds **no game files**, no server files, none of the installer's game data and none of the third party models
  and sounds. The scripts therefore do not run on their own.
- Archive formats of the Avalanche Engine 2 handled here: `.tab` / `.arc` archives, SARC containers, property files,
  `.rbm` models, Havok animation and ragdoll data.

| Folder | Content |
|---|---|
| `mod/` | The alligator: model conversion, animations, ragdoll, textures, sounds, game and server changes |
| `release/` | The release package: the installer (`installer/`) and the scripts that build the package |
| `tools/` | Readers and writers for the game's file formats |
| `screenshots/` | In-game pictures and a render of the skull |

## Important

- A new species id needs a patch of `theHunter.exe` (`mod/patch_species_tables.py`). Windows **Smart App Control**
  blocks modified programs, so the mod cannot be played on PCs where it is turned on. No patched program is ever
  distributed, only the patcher.
- Free fan project. **Never sold, never behind a paywall** (the alligator model's licence forbids it).
- Not affiliated with or endorsed by Expansive Worlds or Avalanche Studios. *theHunter* belongs to its owners.

## Credits

See [CREDITS.md](CREDITS.md).
