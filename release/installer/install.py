"""American Alligator mod for theHunter Classic Reloaded: installer and uninstaller (standard library only).

usage: python install.py [--uninstall] [--game "<theHunter folder>"] [--estimate | --no-estimate]
                         [--poses | --no-poses] [--scorer | --no-scorer]
(install.bat / uninstall.bat run it; without --game the Steam folder is found automatically; without the option flags
the installer asks)

The alligator gets the next free species id of your game: 61 (the game's data already holds 0-60, the wolverine
and the mandarin duck included), or more when another species mod took 61 (<theHunter>\\species_registry.json
records it). theHunter.exe only knows 61 species (0-60): an id above 60 needs it patched (its clothing sense tables;
without the patch the game stops as soon as an alligator senses the hunter). That patch, and the optional ones
below, change theHunter.exe, which Windows Smart App Control blocks: the mod needs Smart App Control off. Every patch
keeps a backup and uninstall takes it out again.
- estimate: the in-game score estimate shows the alligator's length (else 0);
- poses: the alligator's trophy shot pose pack (the exe's pose menus stop at id 60);
- scorer: TheHunterServer.exe scores each alligator by its real length (183-395 cm, the length the game draws);
  else the server draws the score between 183 and 395 cm from the trophy quality. Its `scorer` module comes
  precomputed (files/scorer.json, Python 3.15 code) for the server programs the mod knows: Reloaded's, and the
  Wolverine & Mandarin Duck mod's realistic-weight variants; the original exe is kept by the tracker.

Game side: game_side.py (entries appended to pc11, records in <theHunter>/alligator_mod_backup).
Server side: server_side.py (backups and fingerprints: track.py).
Every install first takes out what an earlier install of the mod changed, so running install.bat again is safe.
Other species mods (Wolverine & Mandarin Duck 2.2.1+) run the copy kept in <theHunter>/alligator_mod_backup/installer
with --step-aside before changing the game files and --resume afterwards (the player's choices are kept).
"""
import os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, 'lib')
sys.path.insert(0, HERE)
sys.path.insert(0, LIB)
import game_side
import server_side
import slot
import species_ids
from track import Tracker

VERSION = '1.0'
MOD = 'American Alligator mod'
LOG_LINES = []
PATCHES = {   # name: (script, what it does)
    'species_tables': ('patch_species_tables.py', 'room for species ids above 60'),
    'estimate': ('patch_estimate.py', 'score estimate = length'),
    'poses': ('patch_poses.py', 'trophy shot pose pack'),
}


def log(msg=''):
    print(msg)
    LOG_LINES.append(msg)


def fail(msg):
    log()
    log('ERROR: ' + msg)
    raise SystemExit(1)


def ask(question, default):
    if not sys.stdin or not sys.stdin.isatty():
        return default
    try:
        answer = input(question).strip()
    except EOFError:
        return default
    return answer or default


def yes(question, default, flag):
    if f'--{flag}' in sys.argv:
        return True
    if f'--no-{flag}' in sys.argv:
        return False
    return ask(question, 'y' if default else 'n').lower().startswith('y')


# ------------------------------------------------------------------------------------------------ find the game
def steam_libraries():
    roots = []
    for base in (os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'), os.environ.get('ProgramFiles', '')):
        if base:
            roots.append(os.path.join(base, 'Steam'))
    try:
        import winreg
        for hive, key in ((winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam'),
                          (winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\WOW6432Node\Valve\Steam')):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for name in ('SteamPath', 'InstallPath'):
                        try:
                            roots.append(winreg.QueryValueEx(k, name)[0])
                        except OSError:
                            pass
            except OSError:
                pass
    except ImportError:
        pass
    libs = []
    for root in roots:
        root = os.path.normpath(root)
        libs.append(root)
        vdf = os.path.join(root, 'steamapps', 'libraryfolders.vdf')
        if os.path.exists(vdf):
            with open(vdf, encoding='utf-8', errors='replace') as f:
                for m in re.finditer(r'"path"\s+"([^"]+)"', f.read()):
                    libs.append(os.path.normpath(m.group(1).replace('\\\\', '\\')))
    return list(dict.fromkeys(libs))


def find_game():
    if '--game' in sys.argv:
        return sys.argv[sys.argv.index('--game') + 1]
    for lib in steam_libraries():
        path = os.path.join(lib, 'steamapps', 'common', 'theHunter')
        if os.path.isdir(os.path.join(path, 'game', 'archives')):
            return path
    fail('theHunter Classic was not found in your Steam libraries. Run from a command prompt:\n'
         '  install.bat "<your theHunter folder>"   (the folder that holds game, launcher and server)')


def check_folder(root):
    if not os.path.isdir(os.path.join(root, 'game', 'archives')):
        fail(f'{root} is not a theHunter folder (no game\\archives).')
    if not os.path.exists(os.path.join(root, 'server', 'TheHunterServer.exe')) or \
            not os.path.exists(os.path.join(root, 'server', 'served', 'connect_blob.fresh.json')):
        fail('theHunter Classic Reloaded is not installed in this folder (server\\TheHunterServer.exe missing). '
             'Install Reloaded first.')


def check_closed():
    try:
        out = (subprocess.run(['tasklist', '/fo', 'csv', '/nh'], capture_output=True).stdout or b'').decode(
            'utf-8', 'replace').lower()
    except OSError:
        return
    running = [n for n in ('thehunter.exe', 'launcher.exe', 'thehunterserver.exe') if f'"{n}"' in out]
    if running:
        fail('Close the game and the launcher first, then wait about 30 seconds for the server to stop '
             f'(still running: {", ".join(running)}).')


def smart_app_control():
    """'off', 'on', 'evaluation' or 'absent' (Windows 10 / older Windows 11)."""
    if '--assume-sac-off' in sys.argv:          # tests on a copy
        return 'off'
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\CI\Policy') as k:
            value = winreg.QueryValueEx(k, 'VerifiedAndReputablePolicyState')[0]
    except (ImportError, OSError):
        return 'absent'
    return {0: 'off', 1: 'on', 2: 'evaluation'}.get(value, 'on')


# ------------------------------------------------------------------------------------------------ exe patches
def run_patch(root, name, undo=False):
    args = [sys.executable, '-B', os.path.join(LIB, PATCHES[name][0]), root] + (['--undo'] if undo else [])
    res = subprocess.run(args, capture_output=True, text=True)
    if res.returncode:
        detail = (res.stderr or res.stdout).strip().splitlines()
        fail(f'theHunter.exe patch "{PATCHES[name][1]}" failed: {detail[-1] if detail else res.returncode}. '
             'Is theHunter.exe the Steam version? (Steam: verify the game files)')


def check_patch(root, name):
    res = subprocess.run([sys.executable, '-B', os.path.join(LIB, PATCHES[name][0]), root, '--check'],
                         capture_output=True, text=True)
    return res.stdout.strip()


# ------------------------------------------------------------------------------------------------ server scorer
def scorer_state(root, species_id):
    """('known', table entry) when files/scorer.json has this server's scorer module, ('patched', None) when the
    alligator's length rule for this species id is already in it, else ('unknown', None)."""
    import hashlib, json
    from pyz_module import read_module
    try:
        code = read_module(open(server_exe(root), 'rb').read(), 'scorer')
    except Exception:
        return 'unknown', None
    if b'alligator-length-v5' in code and f'alligator-species-{species_id}'.encode() in code:
        return 'patched', None
    with open(os.path.join(HERE, 'scorer.json'), encoding='utf-8') as f:
        table = json.load(f)
    entry = table.get(hashlib.sha256(code).hexdigest())
    if entry and str(species_id) in entry['ids']:
        return 'known', entry
    return 'unknown', None


def server_exe(root):
    return os.path.join(root, 'server', 'TheHunterServer.exe')


def patch_scorer(root, tracker, species_id):
    """Put the precomputed scorer module (files/scorer.json) into TheHunterServer.exe, in the module's own slot.
    The tracker keeps the original exe: uninstall.bat (and every reinstall) puts it back."""
    import base64
    from pyz_module import _slot, read_module
    exe = server_exe(root)
    tracker.before_change(exe)                      # a reinstall: back to the original first
    state, entry = scorer_state(root, species_id)
    if state == 'patched':
        log('  server program: already scores the alligator by its length')
        return
    if state != 'known':
        fail('the server program changed since the scorer option was offered (TheHunterServer.exe).')
    blob = base64.b64decode(entry['ids'][str(species_id)])
    with open(exe, 'rb') as f:
        data = bytearray(f.read())
    off, room = _slot(bytes(data), 'scorer')
    if room != entry['slot'] or len(blob) > room:
        fail('the server program is not the version the scorer patch was made for.')
    data[off:off + room] = blob + bytes(room - len(blob))
    with open(exe, 'wb') as f:
        f.write(data)
    if b'alligator-species-%d' % species_id not in read_module(open(exe, 'rb').read(), 'scorer'):
        fail('the server program patch could not be checked.')
    log(f'  server program: score = the length of each alligator ({entry["name"]} scorer)')


def choose_patches(root, species_id):
    """The theHunter.exe patches to apply (in order)."""
    sac = smart_app_control()
    can_patch = sac in ('off', 'absent')
    chosen = []
    if species_id > 60:
        if not can_patch:
            fail(f'the alligator is species number {species_id} in your game, and theHunter.exe only has room for '
                 'species 0 to 60: it must be patched, and Windows Smart App Control (on) blocks a changed '
                 'theHunter.exe. The mod cannot be installed while Smart App Control is on (README.txt).')
        state = check_patch(root, 'species_tables')
        if state not in ('original', 'patched'):
            fail('theHunter.exe is not the version the mod knows (Steam: verify the game files).')
        log(f'Species number {species_id}: theHunter.exe gets the species table patch (needed above 60).')
        chosen.append('species_tables')
    if not can_patch:
        log('Windows Smart App Control is on: theHunter.exe is not changed (the in-game score estimate of the '
            'alligator shows 0; no trophy shot pose pack).')
        return chosen
    log()
    log('Optional theHunter.exe patches (a backup is kept; uninstall.bat takes them out):')
    if yes('  Show the alligator\'s length in the in-game score estimate? [Y/n]: ', True, 'estimate'):
        chosen.append('estimate')
    if species_id > 60:
        if yes('  Add the alligator\'s trophy shot pose pack (4 poses)? [Y/n]: ', True, 'poses'):
            chosen.append('poses')
    else:
        log('  (trophy shot pose pack: only when the alligator\'s species id is above 60)')
    state, _ = scorer_state(root, species_id)
    if state == 'unknown':
        log('  (score = real length: this server program is not one the mod knows, it is left as it is; the score '
            'is then drawn between 183 and 395 cm)')
        if '--scorer' in sys.argv:
            fail('--scorer: the server program (TheHunterServer.exe) is not one the mod knows.')
    elif yes('  Score = the real length of each alligator (patches the server program, TheHunterServer.exe; '
             'without it the score is drawn between 183 and 395 cm)? [Y/n]: ', True, 'scorer'):
        chosen.append('scorer')
    return chosen


# ------------------------------------------------------------------------------------------------ steps
def uninstall_all(root, tracker, profile=True):
    """Take out everything an earlier install changed. Returns False when there was nothing. profile=False (a
    reinstall): the profile entries stay (mission progress, pose pack), the install updates them."""
    record = tracker.data.get('alligator')
    has_game = os.path.exists(os.path.join(tracker.dir, 'game.json'))
    if not record and not has_game and not any(not v.get('profile') for v in tracker.data['files'].values()):
        return False
    log('Putting back the original files:')
    game_side.uninstall(root)                      # entries another mod or Steam changed since are left to them
    if profile:
        server_side.Server(root, tracker, log, (record or {}).get('species_id', 0), False, HERE).remove_profile()
    left = tracker.restore_all(lambda m: None)
    if left:
        log(f'  {len(left)} file(s) changed since the install (Reloaded update?) were left as they are')
    tracker.data['files'] = {r: v for r, v in tracker.data['files'].items() if v.get('profile')}
    for name in reversed((record or {}).get('patches', [])):
        if name == 'species_tables':
            continue
        run_patch(root, name, undo=True)
        log(f'  theHunter.exe: "{PATCHES[name][1]}" patch taken out')
    species_ids.unclaim(root, slot.KEY)
    registry = os.path.join(root, species_ids.REGISTRY)
    if os.path.exists(registry) and not species_ids.load_registry(root)['species']:
        os.remove(registry)                        # no species mod left
    if 'species_tables' in (record or {}).get('patches', []):
        others = [int(k) for k in species_ids.load_registry(root)['species'] if int(k) > 60]
        if others:
            log('  theHunter.exe: species table patch kept (another species mod uses an id above 60)')
        else:
            run_patch(root, 'species_tables', undo=True)
            log('  theHunter.exe: species table patch taken out')
    tracker.data.pop('alligator', None)
    tracker.save()
    return True


def keep_installer(tracker):
    """A copy of this installer in <theHunter>/alligator_mod_backup/installer: other species mods run it to set the
    alligator aside (--step-aside) and to put it back (--resume) around their own install or uninstall."""
    dest = os.path.join(tracker.dir, 'installer')
    if os.path.normcase(os.path.abspath(dest)) == os.path.normcase(HERE):
        return
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(HERE, dest, ignore=shutil.ignore_patterns('__pycache__'))


def main():
    uninstall = '--uninstall' in sys.argv
    step_aside, resume = '--step-aside' in sys.argv, '--resume' in sys.argv
    action = 'uninstall' if uninstall else 'set aside' if step_aside else 'put back' if resume else 'install'
    log(f'{MOD} {VERSION} - {action}')
    root = os.path.normpath(find_game())
    log(f'theHunter folder: {root}')
    check_folder(root)
    check_closed()
    tracker = Tracker(root)
    if uninstall:
        aside = tracker.data.pop('stepped_aside', None)
        if not uninstall_all(root, tracker) and not aside:
            fail('the mod is not installed in this folder (no alligator_mod_backup).')
        tracker.save()
        shutil.rmtree(os.path.join(tracker.dir, 'installer'), ignore_errors=True)
        log()
        log('Done: the mod is uninstalled. Your kills stay in your statistics.')
        return
    if step_aside:
        # another species mod is about to change the game files: take the alligator out (profile entries kept) and
        # remember the player's choices for --resume
        choices = (tracker.data.get('alligator') or {}).get('choices', [])
        if uninstall_all(root, tracker, profile=False):
            tracker.data['stepped_aside'] = {'choices': choices, 'version': VERSION}
            tracker.save()
            log('Done: the alligator is set aside (its installer puts it back with --resume).')
        else:
            log('The alligator is not installed: nothing to set aside.')
        return
    if resume:
        aside = tracker.data.get('stepped_aside')
        if not aside:
            log('The alligator was not set aside: nothing to put back.')
            return
        for name in ('estimate', 'poses', 'scorer'):
            sys.argv.append(f'--{name}' if name in aside['choices'] else f'--no-{name}')
    log()
    uninstall_all(root, tracker, profile=False)
    pick = species_ids.pick(root, slot.KEY)
    problems = [p for p in pick['problems'] if 'patch_species_tables' not in p]
    if problems:
        fail('species ids: ' + '; '.join(problems))
    species_id = pick['id']
    log()
    patches = choose_patches(root, species_id)
    record = {'version': VERSION, 'species_id': species_id, 'patches': [],
              'choices': [n for n in patches if n in ('estimate', 'poses', 'scorer')]}
    tracker.data['alligator'] = record
    tracker.data.pop('stepped_aside', None)
    tracker.save()
    try:
        for name in [n for n in patches if n in PATCHES]:
            before = check_patch(root, name)
            if name == 'species_tables' and before == 'patched':
                continue                           # already there (another species mod)
            run_patch(root, name)                  # the other two are written again for this species id
            if not before.startswith('patched'):
                record['patches'].append(name)     # uninstall takes out only what this mod put in
            tracker.save()
        log()
        log('Game files:')
        game_side.install(root)
        species_ids.claim(root, slot.KEY, species_id, MOD, VERSION)
        log('Server and web pages:')
        srv = server_side.Server(root, tracker, log, species_id, 'poses' in patches, HERE)
        srv.install()
        if 'scorer' in patches:
            patch_scorer(root, tracker, species_id)
            record['scorer'] = True
    finally:
        tracker.finish()          # record every changed file, even after an error, so uninstall.bat can undo it
    keep_installer(tracker)
    log()
    log('Done! Start the game from Steam: about 30 American alligators live on the water and the banks of '
        'Rougarou Bayou (Louisiana).')
    log('After an update of theHunter Classic Reloaded, run install.bat again.')


if __name__ == '__main__':
    try:
        main()
    finally:
        try:
            with open(os.path.join(HERE, '..', 'last_run.log'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(LOG_LINES) + '\n')
        except OSError:
            pass
