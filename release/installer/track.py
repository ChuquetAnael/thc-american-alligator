"""Backups for the American Alligator mod, safe across theHunter Classic Reloaded updates.

Every file the installer changes is recorded in <theHunter>/alligator_mod_backup/manifest.json with the SHA-256 it
had right after the install. That fingerprint tells, later, whether the file is still the one the mod wrote:
- reinstall: a file still in the mod's state is first put back to its saved original, then changed again; a file
  that changed since (a Reloaded update replaced it) is saved again as the new original;
- uninstall: a file still in the mod's state gets its original back (or is deleted if the mod created it); a file
  that changed since is left alone (an update already replaced it with a clean copy).
Profile files (your hunting data, rewritten by the server while you play) are never restored from a backup: the
installer adds and removes its own entries in them instead. A safety copy is still kept.
"""
import hashlib, json, os, shutil

BACKUP_NAME = 'alligator_mod_backup'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Tracker:
    def __init__(self, root):
        self.root = root
        self.dir = os.path.join(root, BACKUP_NAME)
        self.path = os.path.join(self.dir, 'manifest.json')
        self.data = {'files': {}, 'game': {}}
        if os.path.exists(self.path):
            with open(self.path, encoding='utf-8') as f:
                self.data = json.load(f)
        self.touched = set()

    def rel(self, path):
        return os.path.relpath(os.path.abspath(path), self.root).replace('\\', '/')

    def is_profile(self, rel):
        return rel.startswith('server/profile/')

    def before_change(self, path):
        """Call before writing a file. Returns True when the file was put back to its original first."""
        rel = self.rel(path)
        if rel in self.touched:
            return False
        self.touched.add(rel)
        rec = self.data['files'].get(rel)
        exists = os.path.exists(path)
        backup = os.path.join(self.dir, 'files', rel)
        if self.is_profile(rel):
            safety = os.path.join(self.dir, 'profile_safety_copy', rel)
            if exists and not os.path.exists(safety):
                os.makedirs(os.path.dirname(safety), exist_ok=True)
                shutil.copy2(path, safety)
            self.data['files'][rel] = {'profile': True, 'after': None}
            return False
        if rec and exists and sha(path) == rec.get('after'):
            if rec.get('backup'):
                shutil.copy2(backup, path)          # back to the original, then the mod changes it again
            else:
                os.remove(path)                     # created by the mod: start from nothing
            return True
        # first install, or the file changed since (Reloaded update): its current state is the new original
        if exists:
            os.makedirs(os.path.dirname(backup), exist_ok=True)
            shutil.copy2(path, backup)
        self.data['files'][rel] = {'backup': exists, 'after': None}
        return True

    def finish(self):
        for rel in self.touched:
            path = os.path.join(self.root, rel)
            rec = self.data['files'][rel]
            if not rec.get('profile'):
                rec['after'] = sha(path) if os.path.exists(path) else None
        self.save()

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=1)

    def restore_all(self, log):
        """Uninstall of the non-profile files. Returns the files left alone."""
        left = []
        for rel, rec in sorted(self.data['files'].items()):
            if rec.get('profile'):
                continue
            path = os.path.join(self.root, rel)
            backup = os.path.join(self.dir, 'files', rel)
            if not os.path.exists(path):
                continue
            if sha(path) != rec.get('after'):
                left.append(rel)
                continue
            if rec.get('backup'):
                shutil.copy2(backup, path)
                log(f'  restored {rel}')
            else:
                os.remove(path)
                log(f'  removed  {rel}')
        return left
