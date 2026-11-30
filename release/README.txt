AMERICAN ALLIGATOR MOD 1.0 for theHunter Classic Reloaded
=========================================================

A new animal for theHunter Classic: the American alligator, at Rougarou Bayou (Louisiana).

- About 30 alligators living on the water and the banks of Rougarou Bayou, mostly alone, a few pairs
- Its own model, animations and ragdoll; it swims, rests on the banks and flees to the water
- Do not surprise it at close range: it may charge
- Sizes from about 1.8 m (6 ft) to about 4 m (13 ft); males are much bigger than females
- 5 coats: common, and the rare piebald, melanistic, leucistic and albino ones
- Its own bellow and threat sounds, footprints, droppings and HunterMate pictures
- Score = length in centimetres; its own score sheet, harvest payout, profile rank, achievement, statistics and
  skills pages
- Ethical with medium and big calibres and with bows (the polar bear's list)
- Lodge trophy (platforms and wall plaques) and a skull trophy (bought from the hunt statistics page of the
  launcher, like the other skulls)
- 10 missions by MilkaMax: "Alligator Missions: Thaddeus' Ledger"
- Optional: score = the real length of each alligator (else the server draws it between 183 and 395 cm), the
  in-game score estimate shows that length, and a trophy shot pose pack (4 poses)
Dogs do not track or fetch alligators.

Requirements
------------
- theHunter Classic (Steam) with theHunter Classic Reloaded installed and working (start the game once with
  Reloaded before installing the mod)
- Python 3.8 or newer (free): https://www.python.org/downloads/
  When installing Python, tick "Add python.exe to PATH".
- Windows Smart App Control OFF (or absent, as on Windows 10): see "theHunter.exe and Smart App Control" below.

Install
-------
1. Close the game AND the launcher. Wait about 30 seconds (the server stops by itself).
2. Extract this folder anywhere (with 7-Zip, like Reloaded).
3. Double-click install.bat and answer its questions (just press Enter for the default answer).
   The installer finds the game in your Steam libraries. If it does not, open a command prompt in this folder:
       install.bat "D:\SteamLibrary\steamapps\common\theHunter"
4. Start the game from Steam as usual.

Run install.bat again after an update of theHunter Classic Reloaded. Running it again is always safe: it first
takes out what the previous install changed.

Uninstall
---------
Close the game and the launcher, wait 30 seconds, double-click uninstall.bat. Every game, server and web file
the mod changed gets its original back (the backups are in <theHunter>\alligator_mod_backup). Your kills stay in
your statistics. Take any alligator trophy out of your lodges first.

With the Wolverine & Mandarin Duck mod
--------------------------------------
Both mods work together, installed in any order, with the Wolverine & Mandarin Duck mod 2.2.1 or newer: its
installer sets the alligator aside and puts it back by itself. (With its older versions, 2.2 and before: run the
alligator's uninstall.bat before their installer, then this install.bat again.)

theHunter.exe and Smart App Control
-----------------------------------
The game numbers its species, and theHunter.exe only has room for 61 of them (0 to 60, the wolverine and the
mandarin duck included). The alligator is number 61, so the installer patches theHunter.exe to make room (without
it the game stops with a "Runtime Error" as soon as an alligator notices you). Two optional extras (score
estimate, pose pack) are small patches of theHunter.exe too, and "score = real length" patches the server program
(TheHunterServer.exe: only the versions the mod knows, Reloaded's and the Wolverine & Mandarin Duck mod's). Backups
are kept and uninstall.bat takes every patch out again.
Windows 11 Smart App Control (Settings > Privacy & security > Windows Security > App & browser control) blocks
changed programs: while it is on, the installer stops without changing anything. Turning it off cannot be undone
without reinstalling Windows: decide for yourself.

Problems
--------
- install.bat says the archives changed since the install: Steam updated or repaired the game. Steam: right-click
  theHunter Classic > Properties > Installed Files > Verify integrity, then run install.bat again.
- The last run is written to last_run.log next to install.bat: join it to your message when you ask for help.

Credits: see CREDITS.md. The alligator model is CC BY-NC 4.0: this mod is free and must never be sold.
