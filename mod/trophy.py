"""Alligator lodge trophy and trophy shot pose pack, game side (called by apply.py).

- trophy_alligator.eez: the coyote trophy's settings with the alligator's model, skeleton and textures (every coat),
  species key a_56 and the "fur" texture declared (the eyes; a trophy without it crashes the lodge, like the wolverine's);
  6 lodge poses (pose N = frame N of the clip).
- floor and wall (owner 2026-11-27): the animation set is the feral hog's, which has two clips: AnimTrophyPose2 on the
  platforms (MOD_FULL_MOUNT: here with the tail curled round, so a long alligator fits) and AnimTrophyPose on the wall
  plaques (MOD_WALL_MOUNT: head and neck come out of the wall, the rest of the body is behind it, tail and legs folded
  into the body so nothing shows through the other side).
- settings\\trophy_item.bin: trophy_animal_N = a_<species id> -> exported\\items\\trophy_alligator.ee (the lodge's list).
- trophy shot clip: the 4 poses go into the clip the animation set uses for TrophyPose1 (inside alligator.eez).
ONLY with theHunter.exe patched by patch_poses.py (the exe has pose packs for ids 0-60 only; the patch gives the
alligator's id the T_REX names, so these stay as in the T_REX slot days):
- settings\\trophy_poses.bin: "trophy_animal_poses_t_rex" -> pose pack item 1233.
- pose menu: theHunter.exe preloads the pose menus from a fixed list of names, with none for T_REX. The WENDIGO's menu
  file (a Halloween monster, a copy of the werewolf's) is rewritten to answer the T_REX events: the wendigo loses its
  pose menu while this is installed. Without the patch both files go back to Avalanche's.
"""
import copy, os, re, struct, subprocess, sys, uuid

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(HERE, 'anims'))
sys.path.insert(0, os.path.join(HERE, 'model'))
import propbin_rw as P
import sarc, havok_spline, ban_write, render_rbm
import make_clips as MC
from from_wildmesh import OUR_TAIL
from dds_dxt5 import encode as dxt5
from avahash import name_hash

OLD_ID, OLD_KEY = 56, 't_rex'                      # the T_REX slot (slot.py): its pose names are the alligator's
TROPHY_FILE = 'exported\\items\\trophy_alligator.ee'
POSE_PACK_ITEM = 1233                              # keep equal in lodge_server.py
# Open jaws: idleeat 42 (head up) keeps the lower jaw above the ground; call_short sank it 10 cm (owner 2026-11-26).
# (clip, frame): lodge = resting, jaws wide open, bellowing, walking, head up, head turned
LODGE_POSES = [('idle', 0), ('idleeat', 42), ('idle_2', 80), ('walkfwd', 12), ('idle_4', 90), ('idlelooklft', 60)]
SHOT_POSES = [('idle', 0), ('idleeat', 42), ('walkfwd', 12), ('idle_2', 80)]      # trophy shot pose pack
TAIL_CURL = 245.0                  # degrees the tail turns on the lodge platforms, more toward the tip
WALL_PITCH = 10.0                  # nose raised on the wall plaques
# folded into their parent for the wall mount (nothing may stick out behind the wall): every bone below these, and the
# tail bone itself
WALL_FOLDED = ('Tail', 'LeftShoulder', 'RightShoulder', 'LeftUpLeg', 'RightUpLeg')
MENU = 'gui_pie_menu_trophy_animal_wendigo_poses'
H_TROPHY_KEY, H_FUR = 0xF11E942F, 0x8B07EF67
# CTrophyItem::LoadModelAndAnimations / Update: H_BOTH = full body pose on floor slots, wall pose on wall plaques (the
# hog's). H_FULL_ON_WALL forces the full body pose on the plaques too: never set it (it was, until 2026-11-28).
H_BOTH, H_FULL_ON_WALL = 0xDDA01053, 0x9DD89970
H_TROPHY_ANIMALS, H_TROPHY_SPECIES, H_TROPHY_FILE = 0xFD41EE58, 0xECA0F73D, 0xF85849B4


def retarget(blob, mapping):
    """Replace text inside the type-3 strings (u8 3, u16 length, text) of a property/entity file."""
    out, p, n = bytearray(), 0, 0
    for m in re.finditer(rb'(?=\x03..)', blob, re.S):
        i = m.start()
        if i < p:
            continue
        ln = struct.unpack_from('<H', blob, i + 1)[0]
        text = blob[i + 3:i + 3 + ln]
        if not ln or len(text) != ln or not all(32 <= c < 127 for c in text):
            continue
        new = text.decode('latin-1')
        for old, rep in mapping:
            new = new.replace(old, rep)
        if new == text.decode('latin-1'):
            continue
        nb = new.encode('latin-1')
        out += blob[p:i] + b'\x03' + struct.pack('<H', len(nb)) + nb
        p = i + 3 + ln
        n += 1
    out += blob[p:]
    return bytes(out), n


def own_name(data):
    """'wolverine' -> 'alligator' (both 9 letters, so binary files keep their layout), case kept."""
    def sub(m):
        t = m.group(0)
        return b'ALLIGATOR' if t.isupper() else (b'Alligator' if t[:1] == b'W' else b'alligator')
    return re.sub(rb'(?i)wolverine', sub, data)


class Poses:
    """Pose clips and pose pictures, from the alligator's own clips (build/clips)."""
    def __init__(self, clip_dir, model, out_dir):
        self.clip_dir, self.out = clip_dir, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.rbm = os.path.join(out_dir, 'model.rbm')
        open(self.rbm, 'wb').write(model['wolverine_lod1-a.rbm'])
        self.skel = os.path.join(out_dir, 'model.skeleton')
        open(self.skel, 'wb').write(model['wolverine_reference.skeleton'])
        self.tex = os.path.join(out_dir, 'common.dds')
        open(self.tex, 'wb').write(next(d for n, d in model.items() if n.endswith('_tset0_dif.dds') and 'fur' not in n))
        self.blocks = render_rbm.read_blocks(self.rbm)
        self.sk = MC.Skel(self.skel)

    def ban(self, name):
        return os.path.join(self.clip_dir, f'a_wolverine_{name}.ban')

    def frames(self, poses):
        """The chosen frames, each raised so no vertex goes below the ground / the stand."""
        out, names = [], None
        for clip, frame in poses:
            anim = havok_spline.decode(self.ban(clip))
            names = names or anim.track_names
            assert anim.track_names == names, clip
            values = [list(v) for v in anim.frames[frame]]
            posed = render_rbm.pose_blocks(self.blocks, self.skel, self.ban(clip), frame)
            low = min(float(b[1][:, 1].min()) for b in posed)
            values[0] = ([0.0, max(0.0, -low), 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])     # root: no travel
            out.append([tuple(v) for v in values])
        return names, out

    def clip(self, poses, path, shape=None):
        names, frames = self.frames(poses)
        if shape:
            frames = [shape(names, f, path) for f in frames]
        data = ban_write.write(self.ban('idle'), names, frames)
        open(path, 'wb').write(data)
        assert len(havok_spline.decode(path).frames) == len(poses)
        return data

    # ---- lodge mounts
    def curled(self, names, frame, path):
        """Platform mount: the tail turned round to one side (the pose's own height is kept)."""
        out = list(frame)
        tail = [b for b in OUR_TAIL if b in names]
        weight = np.sqrt(np.arange(1, len(tail) + 1, dtype=float))
        for bone, deg in zip(tail, TAIL_CURL * weight / weight.sum()):
            k = names.index(bone)
            parent = np.array([0.0, 0.0, 0.0, 1.0])        # posed world rotation of the parent: the turn is about
            for up in self._chain(bone)[1:]:               # the true vertical, whatever the pose's own tail slope
                local = out[names.index(up)][1] if up in names else self.sk.rest_q[self.sk.index[up]]
                parent = MC.qmul(np.array(local, float), parent)
            parent = parent / np.linalg.norm(parent)
            t, q, sc = out[k]
            turn = MC.axis_angle((0, 1, 0), float(deg))
            q = MC.qmul(MC.qconj(parent), MC.qmul(turn, MC.qmul(parent, np.array(q, float))))
            out[k] = (t, [float(v) for v in q / np.linalg.norm(q)], sc)
        return out

    def _chain(self, name):
        i, chain = self.sk.index[name], []
        while i >= 0:
            chain.append(self.sk.names[i])
            i = self.sk.parents[i]
        return chain

    def _posed(self, names, frame, path):
        """World vertices and bone positions of one frame."""
        probe = path + '.probe.ban'
        open(probe, 'wb').write(ban_write.write(self.ban('idle'), names, [frame, frame]))
        verts = np.vstack([b[1] for b in render_rbm.pose_blocks(self.blocks, self.skel, probe, 0)])
        os.remove(probe)
        local = {n: (self.sk.rest_t[i], self.sk.rest_q[i], (1.0, 1.0, 1.0)) for i, n in enumerate(self.sk.names)}
        local.update(zip(names, frame))
        world = render_rbm.world_matrices(self.sk.parents, [local[n] for n in self.sk.names])
        return verts, {n: world[i][:3, 3] for i, n in enumerate(self.sk.names)}

    def wall(self, names, frame, path):
        """Wall mount: the wall is the plane z = 0 just behind the head and neck (at the front legs), the head (toward
        -z) comes out of it, centred on the plaque. The offset and the pitch go on the HIPS: the lodge ignores the root
        track's travel (owner 2026-11-28: with the offset on the root, the plaque sat mid-body)."""
        assert self.sk.names[0] == names[0] and self.sk.parents[self.sk.index['Hips']] == 0      # (the other root children are IK targets)
        out = list(frame)
        for k, name in enumerate(names):
            if name not in self.sk.index:
                continue
            chain = self._chain(name)
            if name == 'Tail' or any(bone in chain[1:] for bone in WALL_FOLDED):
                out[k] = ([0.0, 0.0, 0.0] if name != 'Tail' else out[k][0], out[k][1], out[k][2])
        pitch = np.array(MC.axis_angle((1, 0, 0), WALL_PITCH), float)
        out[0] = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        k = names.index('Hips')
        t, q, sc = out[k]
        a = np.radians(WALL_PITCH)
        turned = [t[0], t[1] * np.cos(a) - t[2] * np.sin(a), t[1] * np.sin(a) + t[2] * np.cos(a)]
        quat = MC.qmul(pitch, np.array(q, float))
        out[k] = ([float(v) for v in turned], [float(v) for v in quat], sc)
        verts, bones = self._posed(names, out, path)
        z = float(bones['LeftArm'][2] + bones['RightArm'][2]) / 2
        cut = verts[np.abs(verts[:, 2] - z) < 0.025]
        y = float(cut[:, 1].min() + cut[:, 1].max()) / 2
        t, q, sc = out[k]
        out[k] = ([t[0], t[1] - y, t[2] - z], q, sc)
        check, bones = self._posed(names, out, path)
        assert abs(float(bones['LeftArm'][2] + bones['RightArm'][2]) / 2) < 0.002          # the wall is at the front legs
        return out

    def silhouette(self, clip, frame, png):
        subprocess.run([sys.executable, os.path.join(TOOLS, 'render_rbm.py'), self.rbm, self.tex, png, '--size', '256',
                        '--yaw', '-70', '--pitch', '12', '--pose', self.skel, self.ban(clip), str(frame)],
                       check=True, capture_output=True)
        return Image.open(png).convert('RGBA')


def child_list(node):
    return next(e for k, e in node if k == 4)


def build(files, entry, out_dir, species_id, with_poses, templates):
    """files: the alligator container's [name, data] list (the trophy shot clip is replaced in it). species_id: the
    alligator's id (slot.py); with_poses: theHunter.exe is patched by patch_poses.py (the pose pack works), else the pose
    pack entry and the wendigo menu go back to Avalanche's; templates: folder of the pristine files (backup_templates).
    Returns [(archive name, file name, data)]."""
    SPECIES_ID = species_id
    model = dict((n, d) for n, d in files)
    poses = Poses(os.path.join(os.path.dirname(out_dir), 'clips'), model, out_dir)
    coyote = dict(sarc.read(entry('trophy_coyote.eez')))

    # ---- trophy shot poses (inside alligator.eez): the clip the animation set names for TrophyPose1
    assert b'a_wolverine_idle_to_layidle.hkx' in model['wolverine.asb'].lower()
    shot = poses.clip(SHOT_POSES, os.path.join(out_dir, 'trophy_shot_poses.ban'))
    next(f for f in files if f[0] == 'a_wolverine_idle_to_layidle.ban')[1] = shot

    # ---- .trophy
    t = P.read(coyote['trophy_item_coyote.trophy'])
    node = dict(P.children(t))[0x30A7489A]
    for kind, entries in node:
        if kind == 5:
            entries[:] = [P.prop_str(H_TROPHY_KEY, f'a_{SPECIES_ID}') if e[0] == H_TROPHY_KEY else e for e in entries]
    for _, variant in P.children(dict(P.children(node))[0xFEE78848]):
        props = next(e for k, e in variant if k == 5)
        props[:] = [e for e in props if e[0] not in (H_FUR, H_BOTH, H_FULL_ON_WALL)] + [P.prop_str(H_FUR, 'alligator_fur_tset0_dif.dds')]
        props.append(P.prop_int(H_BOTH, 1))
        props.sort(key=lambda e: e[0])
    trophy, _ = retarget(P.write(t), [
        ('Characters/Coyote/CoyoteMale-body.lod', 'Characters/alligator/alligator-a.lod'),
        ('Animations/Skeletons/Canine01_Reference.skeleton', 'Animations/Skeletons/alligator_reference.skeleton'),
        ('animations/animationsets/coyote_trophy_item.asb', 'animations/animationsets/alligator_trophy_item.asb'),
        ('CoyoteMale_DIF.dds', 'alligator_tset0_dif.dds')])
    trophy = trophy.replace(b'\x03\x06\x00coyote', b'\x03\x09\x00alligator')
    assert b'coyote' not in trophy.lower(), 'coyote left in the .trophy'
    hog = dict(sarc.read(entry('trophy_feral_hog.eez')))         # the set with a wall and a floor clip
    asb, n1 = retarget(hog['feral_hog_trophy_item.asb'], [
        ('animations\\character\\FeralHog\\a_h01_TrophyPose0',
         'animations\\character\\alligator\\a_alligator_TrophyPose0')])
    gid = '{' + str(uuid.uuid5(uuid.NAMESPACE_URL, 'thc-mod-alligator-trophy')).upper() + '}'
    epe, _ = retarget(coyote['trophy_coyote.ee.epe'], [
        ('{C80FDBBE-1C03-4E63-B139-1CAED196F6BD}', gid), ('trophy_coyote', 'trophy_alligator'),
        ('models\\characters\\coyote\\coyotemale-body.lod', 'models\\characters\\alligator\\alligator-a.lod'),
        ('trophy_item_coyote.trophy', 'trophy_item_alligator.trophy'),
        ('coyote_trophy_item.as', 'alligator_trophy_item.as'),
        ('canine01_reference.skeleton', 'alligator_reference.skeleton')])
    assert n1 == 2 and b'coyote' not in epe.lower() and b'a_h01' not in asb, n1
    wall = poses.clip(LODGE_POSES, os.path.join(out_dir, 'wall_poses.ban'), poses.wall)
    floor = poses.clip(LODGE_POSES, os.path.join(out_dir, 'lodge_poses.ban'), poses.curled)
    out_files = [['a_alligator_trophypose01.ban', wall],
                 ['a_alligator_trophypose02.ban', floor],
                 ['trophy_animal_item_common.afsm', coyote['trophy_animal_item_common.afsm']],
                 ['alligator_reference.skeleton', own_name(model['wolverine_reference.skeleton'])]]
    out_files += [[n, d] for n, d in model.items() if n.endswith('.dds')]
    out_files += [['alligator_lod1-a.rbm', own_name(model['wolverine_lod1-a.rbm'])],
                  ['alligator-a.lod', own_name(model['wolverine-a.lod'])],
                  ['alligator_trophy_item.asb', asb],
                  ['trophy_alligator.ee.epe', epe],
                  ['trophy_item_alligator.trophy', trophy]]
    assert all('wolverine' not in n.lower() for n, _ in out_files), 'wolverine names left in the trophy'
    results = [('trophy_alligator.eez', 'trophy_alligator.eez', sarc.compress(sarc.write(out_files)))]

    # ---- pose menu: the wendigo's file rewritten for T_REX (see the top of this file), from Avalanche's file
    original_menu = open(os.path.join(templates, MENU + '.blz'), 'rb').read()
    if not with_poses:
        if entry(MENU + '.blz') != original_menu:
            results.append((MENU + '.blz', MENU + '.blz', original_menu))
        return results + [trophy_list(entry, SPECIES_ID), pose_pack(entry, False)]
    pie = sarc.read(original_menu)
    gui = sarc.get(pie, MENU + '.gui_json').decode('latin-1')
    gui = re.sub(r'trophy_animal_(wendigo|werewolf)_poses', 'trophy_animal_t_rex_poses', gui)
    old = sorted(set(re.findall(r'gui_hunter_(?!animal_)[a-z_]+?_pose_[1-4]\.dds', gui)))
    assert len(old) == 4 and 'trophy_animal_t_rex_poses_show' in gui, old
    for i, name in enumerate(old):
        new = f'gui_hunter_alligator_pose_{i + 1}.dds'
        gui = gui.replace(name, new)
        clip, frame = SHOT_POSES[i]
        alpha = poses.silhouette(clip, frame, os.path.join(out_dir, f'pose_{i + 1}.png')).getchannel('A')
        alpha = alpha.crop(alpha.getbbox())
        alpha.thumbnail((58, 58), Image.LANCZOS)
        icon = Image.new('RGBA', (64, 64), (255, 255, 255, 0))
        icon.paste(Image.merge('RGBA', [Image.new('L', alpha.size, 255)] * 3 + [alpha]),
                   ((64 - alpha.width) // 2, (64 - alpha.height) // 2))
        icon.save(os.path.join(out_dir, f'pose_{i + 1}.png'))
        sarc.put(pie, name, dxt5(icon), new)
    sarc.put(pie, MENU + '.gui_json', gui.encode('latin-1'))
    results.append((MENU + '.blz', MENU + '.blz', sarc.compress(sarc.write(pie))))

    return results + [trophy_list(entry, SPECIES_ID), pose_pack(entry, True)]


def trophy_list(entry, species_id):
    """The lodge's trophy list (settings\\trophy_item.bin, read live: wolverine skulls and the mandarin are in it; read
    by index, no gap): a_<id> -> TROPHY_FILE. The T_REX slot's entry of the old installs (a_56) is taken out and the
    list renumbered."""
    ti = P.read(entry('trophy_item.bin'))
    animals = child_list(dict(next(e for k, e in ti if k == 4))[H_TROPHY_ANIMALS])
    order = {name_hash(f'trophy_animal_{i}'): i for i in range(len(animals) + 8)}
    assert all(h in order for h, _ in animals), 'unexpected trophy list keys'
    ours = {f'a_{species_id}', f'a_{OLD_ID}'}
    old = next((n for _, n in animals if P.get_prop(n, H_TROPHY_SPECIES) == f'a_{OLD_ID}'), None)
    assert old is None or P.get_prop(old, H_TROPHY_FILE) == TROPHY_FILE, 'a_56 is not ours'
    kept = [n for h, n in sorted(animals, key=lambda kv: order[kv[0]]) if P.get_prop(n, H_TROPHY_SPECIES) not in ours]
    new = copy.deepcopy(next(n for n in kept if P.get_prop(n, H_TROPHY_SPECIES) == 'a_59'))
    for kind, entries in new:
        if kind == 5:
            entries[:] = [P.prop_str(h, f'a_{species_id}') if h == H_TROPHY_SPECIES else
                          P.prop_str(h, TROPHY_FILE) if h == H_TROPHY_FILE else (h, ty, raw)
                          for h, ty, raw in entries]
    kept.append(new)
    animals[:] = sorted(((name_hash(f'trophy_animal_{i}'), n) for i, n in enumerate(kept)), key=lambda kv: kv[0])
    return ('trophy_item.bin', 'trophy_item.bin', P.write(ti))


def pose_pack(entry, with_poses):
    """settings\\trophy_poses.bin: "trophy_animal_poses_t_rex" -> pose pack item. The game builds that name from its
    61-name table (ids 0-60); patch_poses.py makes the alligator's id read the T_REX name, so the pack stays under it.
    Without the patch the entry is taken out (Avalanche's file has none)."""
    tp = P.read(entry('trophy_poses.bin'))
    key = name_hash(f'trophy_animal_poses_{OLD_KEY}')
    done = []

    def add(node):
        for kind, entries in node:
            if kind == 5 and not done:
                entries[:] = [e for e in entries if e[0] != key] + ([P.prop_int(key, POSE_PACK_ITEM)] if with_poses else [])
                entries.sort(key=lambda e: e[0])
                done.append(True)
            elif kind == 4:
                for _, c in entries:
                    add(c)
    add(tp)
    assert done
    return ('trophy_poses.bin', 'trophy_poses.bin', P.write(tp))
