"""American alligator, game side: a new container alligator.eez, its own species (slot.py: row 'american_alligator' of
settings\\animal_types.bin at the id tools/species_ids.py gives, 61+), ragdoll and sound banks at Rougarou. Its bellow
and threat: sound.py.

The alligator reuses the WOLVERINE's complete character set (skeleton, animation set, state machine, ragdolls) so it
walks, runs, flees and dies with real clips. The container is a copy of the live wolverine.eez in which
- wolverine_lod1-a.rbm is the procedural alligator (build_mesh.py), skinned to the wolverine skeleton, its single block
  naming wolverine_tset0_dif.dds / wolverine_nrm.dds / wolverine_mpm.dds, so wolverine.cdoll still swaps the coat;
- wolverine_tset{0,1,2,4,12}_dif.dds, wolverine_nrm.dds, wolverine_mpm.dds are the alligator skins
  (make_textures.py): tset0 common, tset1 piebald, tset4 melanistic, tset12 leucistic, tset2 albino (tset1 and
  tset12 are renamed tset5 / tset16 in the container so the kill screen names them Piebald / Leucistic);
- wolverine.ee.epe is renamed alligator.ee.epe (the animal file names alligator.ee).
Coat odds are the wolverine's paperdoll specification for now (0: 6000, 1: 3000, 12: 996, 2: 2, 4: 2).
Trophy, trophy shot poses and pose pack: trophy.py (game) and lodge_server.py (server).
Footprints, droppings and HunterMate pictures: clues.py.
Rougarou (reserve 6 in the game's numbering) gets the wolverine's ragdoll sets and its sound banks (wolf 68, bobcat 84).

The animal file is the live wolverine one (settings\animal_types\animal_type_wolverine.bin, hash A474D13C) with the
alligator's species id, type name, weights and name, written as animal_type_american_alligator.bin. Until 2026-11-28
the alligator lived in the T_REX slot (id 56, animal_type_t_rex.bin, the hog's Rougarou maps): every run puts
Avalanche's T_REX file, the hog's maps and (without patch_poses.py) the wendigo's pose menu back.
Order: [patch_poses.py], apply.py, then mods/crocodile_test/apply.py (server species data), missions.py,
[crocodile_test/patch_scorer.py], [patch_estimate.py] ([...] = optional exe patches, this PC only).

usage: python apply.py "<theHunter>"            build and install (game, launcher, server closed)
       python apply.py "<theHunter>" --build    only build into ./build
       python apply.py "<theHunter>" --undo
       --equal-coats   TEST ONLY: the 5 coats equally likely (to check them in game); reinstall without it after
"""
import copy, os, re, shutil, struct, subprocess, sys, zlib
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, '..', '..', 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import propbin_rw as P
import sarc, dds_dxt5
from avahash import hashlittle, name_hash

root = sys.argv[1]
ARCHIVES = os.path.join(root, 'game', 'archives')
BACKUP = os.path.join(HERE, 'backup')
BUILD = os.path.join(HERE, 'build')
os.makedirs(BUILD, exist_ok=True)
import slot
import species_ids

if '--undo' in sys.argv:
    # the archives go back to their state before the first alligator install (animal_types.bin row included)
    subprocess.run([sys.executable, '-I', os.path.join(TOOLS, 'arc_put.py'), '--undo', ARCHIVES, BACKUP], check=True)
    _pops = os.path.join(root, 'server', 'served', 'populations.json')
    if os.path.exists(_pops + '.before_alligator'):
        shutil.copyfile(_pops + '.before_alligator', _pops)
    import lodge_server
    lodge_server.apply(os.path.join(root, 'server'), remove=True)
    import clues
    clues.server(os.path.join(root, 'server'), remove=True)
    print('  species registry claims removed:', species_ids.unclaim(root, slot.KEY))
    sys.exit(0)

SLOT = slot.species_id(root, must_exist=False)
import patch_poses
POSES = patch_poses.patched_for(root) == SLOT        # the trophy shot pose pack needs theHunter.exe patched (id > 60)
import patch_species_tables
if SLOT > 60 and not patch_species_tables.patched(root):
    print('  WARNING: the game will CRASH (Runtime Error) when an alligator senses the hunter: run '
          'patch_species_tables.py (patches theHunter.exe)')
print(f"  species id {SLOT} ('{slot.KEY}'), trophy shot poses {'ON (patch_poses.py)' if POSES else 'off'}")

index = {}
for tab in sorted(os.listdir(ARCHIVES)):
    if tab.endswith('.tab'):
        raw = open(os.path.join(ARCHIVES, tab), 'rb').read()
        for i in range((len(raw) - 4) // 16):
            h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
            index[h] = (tab[:-4], off, size)


def entry(name_or_hash):
    h = name_or_hash if isinstance(name_or_hash, int) else name_hash(name_or_hash)
    base, off, size = index[h]
    with open(os.path.join(ARCHIVES, base + '.arc'), 'rb') as f:
        f.seek(off)
        return f.read(size)


outputs = []


def emit(arc_name, file_name, data):
    path = os.path.join(BUILD, file_name)
    open(path, 'wb').write(data)
    outputs.append((arc_name, path))
    print(f'  built {file_name} ({len(data):,} bytes)')


# ---------------------------------------------------------------- 1. textures with a full mip chain (DXT1)
def dds_mips(img, normal_fade=None):
    """DXT1 with a full mip chain; cached in build/dds_cache by the image's hash (the pure-Python encoder takes
    minutes for 2048 textures). normal_fade: per mip level a factor on a normal map's tilt (missing levels = flat)."""
    import hashlib
    img = img.convert('RGB')
    key = hashlib.sha1(img.tobytes() + repr(img.size).encode() + repr(normal_fade).encode()).hexdigest()
    cache = os.path.join(BUILD, 'dds_cache', key + '.dds')
    if os.path.exists(cache):
        return open(cache, 'rb').read()
    data = _dds_mips(img, normal_fade)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    open(cache, 'wb').write(data)
    return data


def _dds_mips(img, normal_fade=None):
    w, h = img.size
    levels, data = 0, bytearray()
    while True:
        lvl = img.resize((max(w, 1), max(h, 1)), Image.LANCZOS) if (w, h) != img.size else img
        if normal_fade is not None:
            k = normal_fade[levels] if levels < len(normal_fade) else 0.0
            n = np.asarray(lvl, float) / 127.5 - 1.0
            n[..., :2] *= k
            n[..., 2] = np.sqrt(np.clip(1.0 - n[..., 0] ** 2 - n[..., 1] ** 2, 0.0, 1.0))
            lvl = Image.fromarray(np.clip((n + 1.0) * 127.5, 0, 255).astype(np.uint8))
        pad = Image.new('RGB', (max(w, 4), max(h, 4)))
        pad.paste(lvl.resize((max(w, 4), max(h, 4))) if min(w, h) < 4 else lvl, (0, 0))
        data += dds_dxt5.encode_dxt1(pad)[128:]
        levels += 1
        if w == 1 and h == 1:
            break
        w, h = max(w // 2, 1), max(h // 2, 1)
    W, H = img.size
    head = struct.pack('<4s7I44s', b'DDS ', 124, 0xA1007, H, W, W * H // 2, 0, levels, b'\0' * 44)
    head += struct.pack('<2I4s5I', 32, 4, b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<5I', 0x401008, 0, 0, 0, 0)
    return head + bytes(data)


sys.path.insert(0, HERE)
import make_textures as MT
TEX_COAT = {'common': 0, 'piebald': 1, 'melanistic': 4, 'leucistic': 12, 'albino': 2}
textures = {}
for coat, tset in TEX_COAT.items():
    textures[f'wolverine_tset{tset}_dif.dds'] = dds_mips(Image.fromarray(MT.paint(**MT.COATS[coat])))
flat = Image.new('RGB', (512, 512), (128, 128, 255))
textures['wolverine_nrm.dds'] = dds_mips(flat)
textures['wolverine_mpm.dds'] = dds_mips(Image.new('RGB', (512, 512), (0, 2, 33)))
print('  textures:', ', '.join(f'{k} {len(v):,}' for k, v in textures.items()))

# ---------------------------------------------------------------- 2. model (+ skeleton and clips)
# Default (2026-11-25, owner's choice): the WildMesh 3D model (CC BY-NC 4.0, model/from_wildmesh.py: our alligator
# skeleton = the wolverine's 93 bones + 8 tail bones fitted to its joints, its skinning transferred), its textures
# (model/wm_textures.py: 5 coats, a normal map, per-coat eyes in the spare fur slots), every wolverine clip retargeted
# to the skeleton and the walkfwd clips replaced by a generated reptile walk (anims/make_clips.py, tools/ban_write.py).
# --test-mesh: the placeholder mesh on the scripted skeleton (skeleton/test_mesh.py); --wolverine-skeleton: the first
# placeholder on the wolverine's skeleton.
import build_mesh, rbm_write
NEW_SKELETON = '--wolverine-skeleton' not in sys.argv
# --swim (test, 2026-11-27): the polar bear's swim states and the water clips (swim.py)
import swim
SWIM = '--swim' in sys.argv
assert not SWIM or (NEW_SKELETON and '--test-mesh' not in sys.argv), '--swim needs the WildMesh model'
TEX3 = ['wolverine_tset0_dif.dds', 'wolverine_nrm.dds', 'wolverine_mpm.dds']
files = sarc.read(entry('wolverine.eez'))      # the live wolverine container (fixes of the other mods included)
replace = {}
water_files = []
if NEW_SKELETON:
    import tempfile
    sys.path.insert(0, os.path.join(HERE, 'skeleton'))
    sys.path.insert(0, os.path.join(HERE, 'anims'))
    import build_skeleton, test_mesh, make_clips, ban_write
    tmp = tempfile.mkdtemp(prefix='alligator_')
    wolf_skel = os.path.join(tmp, 'wolverine_reference.skeleton')
    for f in files:
        if f[0] == 'wolverine_reference.skeleton':
            open(wolf_skel, 'wb').write(f[1])
        elif f[0].endswith('.ban'):
            open(os.path.join(tmp, f[0]), 'wb').write(f[1])
    if '--test-mesh' in sys.argv:
        xml, _, _, _ = build_skeleton.build(wolf_skel)
        skel_path = os.path.join(BUILD, 'alligator_reference.skeleton')
        open(skel_path, 'w', encoding='latin-1', newline='\r\n').write(xml)          # CRLF like Avalanche's file
        rbm, xyz, uv, faces, blocks = test_mesh.write(skel_path, TEX3)
        print(f'  model: {len(xyz)} vertices, {len(faces)} triangles, {len(blocks)} block(s), {len(rbm):,} bytes')
    else:
        sys.path.insert(0, os.path.join(HERE, 'model'))
        import from_wildmesh, wm_textures
        src = os.path.join(HERE, 'source', 'wildmesh', 'alligator_-_realistic_3d_model_demo_free')
        wm_dir = os.path.join(BUILD, 'wm')
        skel_path = from_wildmesh.convert(os.path.join(src, 'scene.gltf'), wolf_skel, wm_dir)
        rbm = open(os.path.join(wm_dir, 'alligator_wm.rbm'), 'rb').read()
        body_png = os.path.join(src, 'textures', 'M_American_Alligator_diffuse.png')
        eye_png = os.path.join(src, 'textures', 'M_American_Alligator_Eye_diffuse.png')
        import gltf_read
        prim = gltf_read.load(os.path.join(src, 'scene.gltf'))['prims'][0]
        pos = wm_textures.position_map(from_wildmesh.conv(prim['pos']), prim['uv'], prim['tri'], 2048)
        body, eyes = wm_textures.body_coats(body_png, pos), wm_textures.eye_coats(eye_png)
        for coat, tset in TEX_COAT.items():
            textures[f'wolverine_tset{tset}_dif.dds'] = dds_mips(body[coat])
            textures[f'wolverine_fur_tset{tset}_dif.dds'] = dds_mips(eyes[coat])
        # the scale relief fades out in the small mip levels and the skin is matt (mpm blue 14, the bobcat's ~12): seen
        # from afar the first version glittered in green/blue stripes (owner's screenshot 2026-11-25), like the wolverine
        # 1.1 did with a glossy material map
        textures['wolverine_nrm.dds'] = dds_mips(wm_textures.body_normal(body_png), normal_fade=(1.0, 0.8, 0.45, 0.2, 0.05))
        textures['wolverine_mpm.dds'] = dds_mips(Image.new('RGB', (512, 512), (0, 2, 14)))
        textures['wolverine_fur_nrm.dds'] = dds_mips(Image.new('RGB', (64, 64), (128, 128, 255)))
        textures['wolverine_fur_mpm.dds'] = dds_mips(Image.new('RGB', (64, 64), (0, 2, 90)))    # glossy eyes
        print('  WildMesh textures:', ', '.join(f'{k} {len(v):,}' for k, v in textures.items()))
    replace['wolverine_reference.skeleton'] = open(skel_path, 'rb').read()
    clip_dir = os.path.join(BUILD, 'clips')
    make_clips.main(skel_path, wolf_skel, tmp, os.path.join(tmp, 'a_wolverine_walkfwd.ban'), clip_dir)
    if '--test-mesh' not in sys.argv:
        # every clip remade for the alligator (anims/library.py: the source's idle/trot, the generated walk, layers and
        # transitions; same frame counts and root motion as the wolverine clips they replace)
        import library
        remade = library.build_all(skel_path, os.path.join(src, 'scene.gltf'), tmp, clip_dir)
        print(f'  animations: {len(remade)} clips remade for the alligator')
        if SWIM:                                    # water clips, added to the container (swim.py)
            import amphibious
            amphibious.build_all(skel_path, os.path.join(src, 'scene.gltf'), tmp, os.path.join(tmp, 'water'))
            water = {c for names in swim.CLIPS.values() for c in names}
            for c in sorted(water):
                with open(os.path.join(tmp, 'water', f'a_alligator_{c}.ban'), 'rb') as fh:
                    water_files.append([f'a_alligator_{c}.ban', fh.read()])
    for f in files:
        if f[0].endswith('.ban'):
            replace[f[0]] = open(os.path.join(clip_dir, f[0]), 'rb').read()
    files += water_files
    shutil.rmtree(tmp)
else:
    xyz, uv, faces, weights, local, palette, names = build_mesh.build()
    rbm = rbm_write.build(build_mesh.TEMPLATE, TEX3, xyz, uv, faces, weights, local, palette)
    print(f'  model: {len(xyz)} vertices, {len(faces)} triangles, {len(rbm):,} bytes')

# ---------------------------------------------------------------- 3. the container
seen = set()
for f in files:
    if f[0] == 'wolverine_lod1-a.rbm':
        f[1] = rbm; seen.add(f[0])
    elif f[0] in textures:
        f[1] = textures[f[0]]; seen.add(f[0])
    elif f[0] == 'wolverine.ee.epe':
        f[0] = 'alligator.ee.epe'; seen.add('epe')
    elif f[0] in replace:
        f[1] = replace[f[0]]; seen.add(f[0])
assert len(seen) == 1 + len(textures) + 1 + len(replace), seen
# The kill screen names a coat by its texture set number (hun_texture_<N>: 1 = "Common", 12 = "Grey"), whatever the
# paperdoll label says (owner's test 2026-11-25: a leucistic kill still read "Grey"): the piebald and leucistic texture
# sets are renamed tset5 ("Piebald") and tset16 ("Leucistic") in the file names and the cdoll (same lengths), and in the
# paperdoll variant names below.
TSET_RENAME = [(b'tset12_', b'tset16_'), (b'tset1_', b'tset5_')]


def tset_rename(data):
    for a, b in TSET_RENAME:
        data = data.replace(a, b).replace(a.upper(), b.upper())
    return data


for f in files:
    f[0] = tset_rename(f[0].encode()).decode()
    if f[0] == 'wolverine.cdoll':
        f[1] = tset_rename(f[1])
        if NEW_SKELETON and '--test-mesh' not in sys.argv:          # ragdoll set prefix (section 5): own ragdolls
            assert f[1].count(b'\x03\x09\x00wolverine') == 1
            f[1] = f[1].replace(b'\x03\x09\x00wolverine', b'\x03\x09\x00alligator')
# Texture names of our own ("wolverine_tset0_dif.dds" -> "alligator_tset0_dif.dds", same length): the lodge looks a
# trophy's coat up by the texture name of the kill, which collided with the wolverine trophy's textures.
def tex_rename(data):
    return re.sub(rb'(?i)wolverine(?=_(?:fur_)?(?:tset|nrm|mpm))',
                  lambda m: b'ALLIGATOR' if m.group(0).isupper() else (b'Alligator' if m.group(0)[:1] == b'W' else b'alligator'),
                  data)


for f in files:
    f[0] = tex_rename(f[0].encode()).decode()
    if not f[0].endswith('.dds'):
        f[1] = tex_rename(f[1])
# trophy, pose pack and trophy shot poses (trophy.py; replaces the trophy shot clip in `files`)
if NEW_SKELETON and '--test-mesh' not in sys.argv:
    import trophy
    for arc_name, file_name, data in trophy.build(files, entry, os.path.join(BUILD, 'trophy'), SLOT, POSES,
                                                   os.path.join(HERE, 'backup_templates')):
        emit(arc_name, file_name, data)


# No file name of the container may stay the wolverine's: the game caches resources by bare file name, and alligators
# stay loaded while the player is in the lodge, so the WOLVERINE trophy took the alligator's 'wolverine-a.lod' /
# 'wolverine_lod1-a.rbm' and showed an alligator (owner's screenshot 2026-11-26). Same-length renames ('wolverine' ->
# 'alligator', 'a_w_' -> 'a_x_') in names and contents; the cdoll also stores hashlittle('Wolverine_Reference').
def unshare(data):
    data = re.sub(rb'(?i)wolverine', lambda m: b'ALLIGATOR' if m.group(0).isupper() else
                  (b'Alligator' if m.group(0)[:1] == b'W' else b'alligator'), data)
    return re.sub(rb'(?i)(a_)w(_[ct]\d\d)', lambda m: m.group(1) + b'x' + m.group(2), data)


if NEW_SKELETON and '--test-mesh' not in sys.argv:
    old_ref, new_ref = (struct.pack('<I', hashlittle(n)) for n in (b'Wolverine_Reference', b'Alligator_Reference'))
    for f in files:
        f[0] = unshare(f[0].encode()).decode()
        if not f[0].endswith('.dds'):
            f[1] = unshare(f[1])
        if f[0] == 'alligator.cdoll':
            assert f[1].count(old_ref) == 1
            f[1] = f[1].replace(old_ref, new_ref)
    assert not [n for n, _ in files if 'wolverine' in n.lower() or n.startswith('a_w_')]
import sound                                    # its own bellow and threat (sound.py)
if NEW_SKELETON and '--test-mesh' not in sys.argv:
    sound.event_tracks(files)
if SWIM:
    swim.graft(files, entry)
    print(f'  swimming: ON (depth {swim.SWIM_DEPTH} m, from {swim.ENTER} m of water)')
raw = sarc.write(files, big_textures_on_mib=True)
emit('alligator.eez', 'alligator.eez', sarc.compress(raw))

# ---------------------------------------------------------------- 4. the animal file
ANIMAL_FILE = 0xA474D13C
animal = P.read(entry(ANIMAL_FILE))
H_SPECIES_ID, H_IDENTITY, H_CAN_FIGHT = 0x1D2EC2D0, 0xF3A38320, 0x77CCF366
WEIGHTS = {0x384B63FC: 150.0, 0x6E839E0D: 450.0, 0xE9DBE33D: 40.0, 0xE6D9BCB7: 100.0}   # kg: male min/max, female min/max
counts = {'spec': 0, 'id': 0, 'w': 0, 'ee': 0, 'name': 0, 'ident': 0, 'short': 0}
for _, node in P.children(animal):
    for kind, entries in node:
        if kind != 5:
            continue
        for i, (h, t, rawv) in enumerate(entries):
            if h == H_SPECIES_ID:
                entries[i] = P.prop_int(H_SPECIES_ID, SLOT); counts['id'] += 1
            elif h in WEIGHTS:
                entries[i] = (h, 2, struct.pack('<f', WEIGHTS[h])); counts['w'] += 1
            elif h == H_IDENTITY:
                entries[i] = P.prop_str(h, 'AA'); counts['ident'] += 1
            elif t == 3 and rawv[2:] == b'wolverine_specification_generic_1':
                entries[i] = P.prop_str(h, 'alligator_specification_generic_1'); counts['spec'] += 1
            elif t == 3 and rawv[2:] == b'wolverine.ee':
                entries[i] = P.prop_str(h, 'alligator.ee'); counts['ee'] += 1
            elif t == 3 and rawv[2:] == b'wolverine':
                # the type name (8C837CAD): it must be the key of the animal_types.bin row (a name without a row:
                # types[id] null, crash in SetupHostPopulations, 2026-11-25) and it builds the map names
                # (<name>_zone7.bmp, <name>_reserve_6.apm: section 4c)
                entries[i] = P.prop_str(h, slot.KEY); counts['short'] += 1
            elif t == 3 and rawv[2:] == b'[hun_species_wolverine]':
                entries[i] = P.prop_str(h, slot.LOC_KEY); counts['name'] += 1
            elif h == H_CAN_FIGHT and struct.unpack('<i', rawv)[0] != 0:
                # above id 60 a fighter overflows CAnimalFightManager's 61-entry table (analysis/species_ids.md)
                entries[i] = P.prop_int(h, 0); counts['fight'] = 1
print('  animal file:', counts)
assert counts['spec'] == 2 and counts['short'] == 1 and counts['id'] == 1 and counts['w'] == 4 and counts['ee'] >= 1 and counts['name'] == 1, counts
# ---- toughness and charge (2026-11-25: the polar bear's file has health 50000, a Halloween event variant, so the first
# install was unkillable; the real grizzly's 2500 / 625 / 3750 / 1250 and its agent are used): the wolverine file is a coyote copy (health 450, no charge turn rate). The property names come
# from the game's own symbols (analysis/pdb/animaltype_symbols.txt, hashlittle of the name): the polar bear's Health 50000,
# critical_injury_damage_threshold 20000, critical_death_health_threshold 120000, immobilized_at_health_threshold 40000,
# flee_speed 2.75 (a coyote's 6 is a sprint), max_rotation_speed_charge 180, and node 9E34D22F (per-ammo / per-hit
# thresholds, bear 450-550 vs coyote 161-411) are copied into the alligator's file.
polar = P.read(entry('animal_type_grizzly_bear.bin'))       # the polar bear file is an event variant (health 50000: unkillable)
BEHAVIOUR = {0x54885263: 'health', 0x33A599F6: 'critical injury', 0xADE5A037: 'critical death', 0x298321C0: 'immobilized',
             0xE30EAAC9: 'flee speed', 0xE211A7C7: 'charge turn rate', 0xA375A5A0: 'agent',
             0x0FD0F320: 'male trots to interest', 0x1A8EF207: 'female trots to interest',      # a big ambusher does not trot to every noise
             0x16C9336A: 'turn walk', 0x4AC00C9A: 'turn run', 0xC6D506B1: 'turn trot'}


def prop_lists(tree):
    root = list(P.children(tree))[0][1]
    out = {}

    def walk(node, path):
        for kind, entries in node:
            if kind == 5:
                out[path] = entries
        for h, c in P.children(node):
            walk(c, path + '/%08X' % h)
    walk(root, '')
    return out


mine, theirs = prop_lists(animal), prop_lists(polar)
copied = 0
main_path = max(mine, key=lambda k: len(mine[k]))
for path, entries in mine.items():
    src = {e[0]: e for e in theirs.get(path, [])}
    for i, e in enumerate(entries):
        if e[0] in src and ((path == main_path and e[0] in BEHAVIOUR) or path.startswith('/9E34D22F')):
            if e != src[e[0]]:
                entries[i] = src[e[0]]
                copied += 1
have = {e[0] for e in mine[main_path]}
for h in BEHAVIOUR:
    if h not in have and h in {e[0] for e in theirs[main_path]}:
        mine[main_path].append(next(e for e in theirs[main_path] if e[0] == h))
        mine[main_path].sort(key=lambda e: e[0])
        copied += 1
# harder to kill than the grizzly (owner 2026-11-29): the water buffalo's health and thresholds, the toughest real
# (non-event) animal. Health, critical injury, critical death, immobilized.
TOUGH = {0x54885263: 5000.0, 0x33A599F6: 1250.0, 0xADE5A037: 7500.0, 0x298321C0: 2500.0}
for i, e in enumerate(mine[main_path]):
    if e[0] in TOUGH:
        mine[main_path][i] = (e[0], 2, struct.pack('<f', TOUGH[e[0]]))
assert sum(e[0] in TOUGH for e in mine[main_path]) == 4
# wading depth: an alligator lives in the channels (max depth the animal may walk in, metres; wolverine 0.5 / 0.1 idle)
# swimming (--swim): no limit, or an alligator spawned in deep water finds no allowed destination and never moves
# (11698E9B: steering and flee targets, 71CAAC02: stroll targets; owner's test 2026-11-27)
DEPTH = {0x11698E9B: swim.NO_DEPTH_LIMIT, 0x71CAAC02: swim.NO_DEPTH_LIMIT} if SWIM else {0x11698E9B: 1.5, 0x71CAAC02: 1.2}
for i, e in enumerate(mine[main_path]):
    if e[0] in DEPTH:
        mine[main_path][i] = (e[0], 2, struct.pack('<f', DEPTH[e[0]]))
if SWIM:
    assert swim.SWIM_DEPTH_PROPERTY not in {e[0] for e in mine[main_path]}
    classes = [(es, i) for es in mine.values() for i, e in enumerate(es) if e[0] == swim.CLASS_PROPERTY]
    assert len(classes) == 1, classes
    es, i = classes[0]
    es[i] = P.prop_str(swim.CLASS_PROPERTY, swim.SWIM_CLASS)    # stays level while swimming
    mine[main_path].append(swim.animal_property())
    mine[main_path].sort(key=lambda e: e[0])
print(f'  grizzly toughness/charge values copied: {copied}')
# body size bounds (size.py: the alligator is as long as its score says)
import size as AS
SIZES = {0x9C86BB53: AS.SIZE_MIN, 0xE2BF3187: AS.SIZE_MAX}
sized = 0
for i, e in enumerate(mine[main_path]):
    if e[0] in SIZES:
        mine[main_path][i] = (e[0], 2, struct.pack('<f', SIZES[e[0]]))
        sized += 1
assert sized == 2, f'size bounds found: {sized}'
assert (WEIGHTS[0xE9DBE33D], WEIGHTS[0x6E839E0D]) == (AS.KG_FEMALE_MIN, AS.KG_MALE_MAX)
print(f'  size {AS.SIZE_MIN} - {AS.SIZE_MAX}: {AS.length_cm(40):.0f} - {AS.length_cm(450):.0f} cm')
assert copied > 20, copied
# Coat ids: the animal file maps each texture variation name (FBDB7D47) to the coat id the game reports (1D2EC2D0, the
# kill screen's hun_texture_<id>), twice (node 5CBB4D48). The wolverine's say tset1 -> 1 ("Common") and tset12 -> 12
# ("Grey"); with the sets renamed and this table left alone, every renamed coat read "Common" (owner's test 2026-11-25).
H_TEX_NAME = 0xFBDB7D47
renamed_ids = 0


def fix_coat_ids(node):
    global renamed_ids
    for k, e in node:
        if k == 5 and any(h == H_TEX_NAME for h, t, r in e):
            name = next(r[2:] for h, t, r in e if h == H_TEX_NAME)
            new = tset_rename(name)
            tset = int(new.split(b'tset')[1].split(b'_')[0])
            for i, (h, t, r) in enumerate(e):
                if h == H_TEX_NAME:
                    e[i] = P.prop_str(H_TEX_NAME, new.decode())
                elif h == H_ID:
                    e[i] = P.prop_int(H_ID, tset)
            renamed_ids += 1
        elif k == 4:
            for h, n in e:
                fix_coat_ids(n)


H_ID = 0x1D2EC2D0
fix_coat_ids(animal)
assert renamed_ids == 10, renamed_ids
print('  coat ids in the animal file:', renamed_ids, 'entries (piebald 5, leucistic 16)')
# Floating (dead animal in water): node #338716E4 names 4 ANIMATION bones the floating controller pushes; each must have
# a ragdoll body (CRagdollInstanceImpl::ApplyForceToBone reads the mapper without a null check: CLAUDE.md gotchas).
# The wolverine's were LeftPelvis 2, Hips 1, LeftUpLeg 3, LeftLeg 4: with the alligator's own ragdoll (no body on
# LeftPelvis) the game crashed in trophy-shot mode on a dead alligator in water (owner's test 2026-11-25). Now four
# bodies spread along the animal: chest, tail, hips, head.
FLOAT_NODE = 0x338716E4
FLOAT_BONES = {0x32DBB148: 'Spine3', 0x4CBAE3FB: 'Tail03', 0x9FA0DC5E: 'Hips', 0xA635C040: 'Head'}
if NEW_SKELETON and '--test-mesh' not in sys.argv:
    sys.path.insert(0, os.path.join(HERE, 'ragdoll'))
    import build_ragdoll
    skel_names = build_ragdoll.read_skeleton(os.path.join(BUILD, 'wm', 'alligator_reference.skeleton'))['names']
    body_bones = {an for _, an, _ in build_ragdoll.BODIES}
    assert set(FLOAT_BONES.values()) <= body_bones, 'a floating bone without a ragdoll body crashes the game'
    float_node = dict(P.children(list(P.children(animal))[0][1]))[FLOAT_NODE]
    fdone = 0
    for kind, entries in float_node:
        if kind == 5:
            for i, e in enumerate(entries):
                if e[0] in FLOAT_BONES:
                    entries[i] = P.prop_int(e[0], skel_names.index(FLOAT_BONES[e[0]]))
                    fdone += 1
    assert fdone == 4, f'floating bones found: {fdone}'
    print('  floating bones:', ', '.join(FLOAT_BONES.values()))
    # body part names of the hit report (node 795322EE/9E34D22F/9CE62021: hashlittle(ragdoll body name) ->
    # [hun_gui_body_part_*], from the coyote): our 7 tail bodies get "tail" (the wolverine's tail bodies had none)
    part_map = None

    def find_parts(node, path):
        global part_map
        for k, e in node:
            if k == 5 and path[-1:] == [0x9CE62021]:
                part_map = e
            elif k == 4:
                for h, c in e:
                    find_parts(c, path + [h])
    find_parts(animal, [])
    assert part_map is not None, 'body part map not found'
    for bn, _, _ in build_ragdoll.BODIES:
        key = hashlittle(bn.encode())
        part = ('[hun_gui_body_part_tail]' if bn.startswith('ragdoll_Tail') else
                '[hun_gui_body_part_neck]' if bn.startswith('ragdoll_Neck') else '[hun_gui_body_part_body]')
        if part and not any(e[0] == key for e in part_map):
            part_map.append(P.prop_str(key, part))
    part_map.sort(key=lambda e: e[0])
    missing = [bn for bn, _, _ in build_ragdoll.BODIES if not any(e[0] == hashlittle(bn.encode()) for e in part_map)]
    print("  hit body parts: missing ones added (tail, neck, body); bodies without a part name:", missing or "none")
animal_bytes = tex_rename(P.write(animal))
if NEW_SKELETON and '--test-mesh' not in sys.argv:          # the container's doll, renamed like its files
    assert animal_bytes.count(b'wolverine.cdoll') == 2          # male and female
    animal_bytes = animal_bytes.replace(b'wolverine.cdoll', b'alligator.cdoll')
    # ---- footprints, droppings and HunterMate pictures of its own (clues.py)
    import clues
    animal_bytes = clues.rename_animal(animal_bytes)
    for arc_name, file_name, data in clues.build(entry, BUILD):
        emit(arc_name, file_name, data)
if NEW_SKELETON and '--test-mesh' not in sys.argv:
    calls = P.read(animal_bytes)
    sound.set_calls(calls)
    animal_bytes = P.write(calls)
    bank, first_sample = sound.fsb(entry(sound.FSB_HASH))
    emit(f'#{sound.FSB_HASH:08X}', 'global.fsb', bank)
    emit(f'#{sound.FEV_HASH:08X}', 'global.fev', sound.fev(entry(sound.FEV_HASH), first_sample))
    print(f'  sounds: call {sound.CALL}, threat {sound.THREAT}, samples from {first_sample} in the global bank')
emit(slot.ANIMAL_FILE, slot.ANIMAL_FILE, animal_bytes)
import skills                                   # tracking / spotting levels: without them no weight / score
emit(f'#{skills.SKILLS_FILE:08X}', 'hunter_skills.bin', skills.add(entry(skills.SKILLS_FILE)))
# the T_REX slot gets Avalanche's file back (the alligator lived there until 2026-11-28; pristine copy kept in
# backup_templates/ from the untouched game)
emit(f'animal_type_{slot.OLD_KEY}.bin', f'animal_type_{slot.OLD_KEY}.bin',
     open(os.path.join(HERE, 'backup_templates', f'animal_type_{slot.OLD_KEY}.bin'), 'rb').read())

# ---- the game's species list (settings\animal_types.bin, read by full path): the alligator's row (id, type name, animal
# file), ids dense 0..N-1 (tools/species_ids.py, analysis/species_ids.md)
TYPES_FILE = 'settings\\animal_types.bin'
H_ROW_FILE, H_ROW_KEY = 0x88A56FE6, 0x8C837CAD
types = P.read(entry(TYPES_FILE))
rows = next(e for k, e in list(P.children(types))[0][1] if k == 4)
rows[:] = [(h, r) for h, r in rows if P.get_prop(r, H_ROW_KEY) != slot.KEY]       # (re)written below, same id
ids = sorted([P.get_prop(r, H_SPECIES_ID) for _, r in rows] + [SLOT])
assert ids == list(range(len(ids))), f'species ids would not be dense with {SLOT}: {ids[-6:]}'
rows.append((name_hash(slot.KEY), [(5, [P.prop_int(H_SPECIES_ID, SLOT), P.prop_str(H_ROW_FILE, slot.ANIMAL_PATH),
                                        P.prop_str(H_ROW_KEY, slot.KEY)])]))
rows.sort(key=lambda kv: kv[0])
emit(TYPES_FILE, 'animal_types.bin', P.write(types))
print(f'  species list: {len(rows)} rows, {slot.KEY} = {SLOT}')

# bounds of the score estimate's range (settings/animal_features/<type name>.bin: the game had none):
# 193D7EFC max, B43FCA44 min, in cm. The estimate itself needs the optional patch_estimate.py (theHunter.exe).
features = P.read(entry('coyote.bin'))                     # a file holding just those two numbers
bounds = {0x193D7EFC: AS.length_cm(AS.KG_MALE_MAX), 0xB43FCA44: AS.length_cm(AS.KG_FEMALE_MIN)}
found = 0
for kind, entries in features:
    if kind == 5:
        for i, (h, ty, raw) in enumerate(entries):
            if h in bounds:
                entries[i] = (h, 2, struct.pack('<f', bounds[h]))
                found += 1
assert found == 2, f'score bounds found: {found}'
emit(slot.FEATURES_FILE, slot.FEATURES_FILE, P.write(features))

# ---------------------------------------------------------------- 4b. coat odds: our own paperdoll specification
# (settings\paperdoll_specifications.bin = pc10 FDCE68EA, looked up by full path), a copy of the wolverine's with the
# odds out of 10,000 (owner 2026-11-27: rare coats half as likely as the first design): common 9750 (tset0), piebald
# 125 (tset1), melanistic 75 (tset4), leucistic 35 (tset12), albino 15 (tset2). The animal file names it; the variant names stay wolverine_tset<N>_DIF (the cdoll's textures).
SPEC_FILE, SPEC_NAME, WOLVERINE_SPEC = 0xFDCE68EA, 'alligator_specification_generic_1', 'wolverine_specification_generic_1'
ODDS = {0: 9750, 1: 125, 4: 75, 12: 35, 2: 15}
LABEL = {1: 5, 12: 16}                   # texture set -> coat label id (owner's test 2026-11-25: wrong names shown)
if '--equal-coats' in sys.argv:          # TEST ONLY (owner's coat check): every coat equally likely; never for a release
    ODDS = {k: 2000 for k in ODDS}
    print('  TEST: equal coat odds (--equal-coats)')
H_NAME, H_ID, H_WEIGHT, H_VARIANT = 0xCC97AAD2, 0x1D2EC2D0, 0x84205939, 0xFED86EE0
spec_tree = P.read(entry(SPEC_FILE))
spec_root = list(P.children(spec_tree))[0][1]
spec_kids = next(e for k, e in spec_root if k == 4)
spec_kids[:] = [(h, n) for h, n in spec_kids if P.get_prop(n, H_NAME) != SPEC_NAME]       # idempotent
src_spec = next(n for h, n in spec_kids if P.get_prop(n, H_NAME) == WOLVERINE_SPEC)
new_spec = copy.deepcopy(src_spec)
for k, entries in new_spec:
    if k == 5:
        for i, e in enumerate(entries):
            if e[0] == H_NAME:
                entries[i] = P.prop_str(H_NAME, SPEC_NAME)
for _, group in P.children(new_spec):
    for _, mat in P.children(group):
        tex = P.get_prop(mat, H_ID)
        for k, entries in mat:
            if k == 5:
                for i, e in enumerate(entries):
                    if e[0] == H_WEIGHT:
                        entries[i] = P.prop_int(H_WEIGHT, ODDS[tex])
                    elif e[0] == H_ID:
                        # the coat's label ([hun_texture_<id>]): the wolverine's ids 1 / 12 read "Common" / "Grey":
                        # 5 = "Piebald", 16 = "Leucistic"
                        entries[i] = P.prop_int(H_ID, LABEL.get(tex, tex))
                    elif e[0] == H_VARIANT:                # wolverine_tset<N>_DIF, renamed like the container's files
                        entries[i] = P.prop_str(H_VARIANT, tex_rename(tset_rename(e[2][2:])).decode())
                    elif e[1] == 3:
                        # the texture the variant REPLACES (171A9810 = wolverine_tset0_dif.dds): renamed with the model's
                        # textures, or no coat is applied at all (owner's report 2026-11-26)
                        entries[i] = P.prop_str(e[0], tex_rename(e[2][2:]).decode())
# every texture the specification names must be one of the container's
spec_names = {e[2][2:].decode().lower() for _, g in P.children(new_spec) for _, m in P.children(g)
              for k, es in m if k == 5 for e in es if e[1] == 3}
assert not [n for n in spec_names if 'wolverine' in n], spec_names
spec_kids.append((hashlittle(SPEC_NAME.encode()), new_spec))
spec_kids.sort(key=lambda x: x[0])
print('  paperdoll specifications:', len(spec_kids), 'with', SPEC_NAME)
emit(f'#{SPEC_FILE:08X}', 'paperdoll_specifications.bin', P.write(spec_tree))

# ---------------------------------------------------------------- 4c. habitat: density and forbidden maps from the owner's map
# screenshots (water_map.py -> habitat.py). The game builds both names from the animal type's type_id_name
# ("Textures/AnimalDensity/<name>_zone<reserve+1>", "<name>_reserve_<n>.apm", SetupHostPopulations / SetupForbiddenMap).
# In the T_REX slot the type had to be called 'feral_hog' ('alligator' and 't_rex' had no row / no maps: crash at launch
# 2026-11-25) and the alligator's maps replaced the HOG's Rougarou maps. With its own row (2026-11-28) they are
# american_alligator_zone7.bmp / american_alligator_reserve_6.apm, built from the hog's maps (the frame and format), and
# the hog's maps go back to Avalanche's (pristine copies kept in backup_templates/ at the first run).
import habitat
TEMPLATES = os.path.join(HERE, 'backup_templates')
os.makedirs(TEMPLATES, exist_ok=True)
tpl = {}
for n in ('feral_hog_zone7.bmp', 'feral_hog_reserve_6.apm'):
    keep = os.path.join(TEMPLATES, n)
    if not os.path.exists(keep):
        open(keep, 'wb').write(entry(n))
    tpl[n] = open(keep, 'rb').read()
bmp, apm, hstats = habitat.build(tpl['feral_hog_zone7.bmp'], tpl['feral_hog_reserve_6.apm'])
print('  habitat:', hstats)
emit(f'{slot.KEY}_zone7.bmp', f'{slot.KEY}_zone7.bmp', bmp)
emit(f'{slot.KEY}_reserve_6.apm', f'{slot.KEY}_reserve_6.apm', apm)
for n in ('feral_hog_zone7.bmp', 'feral_hog_reserve_6.apm'):
    if entry(n) != tpl[n]:
        emit(n, n, tpl[n])

# ---------------------------------------------------------------- 5. the alligator's own ragdolls (2026-11-25)
# The game names a ragdoll set "<cdoll prefix>_<size>" (the cdoll's last name string: 'wolverine', renamed 'alligator'
# in the container above, same length) with the size in tens of percent (100-250, size.py). Files:
# ragdoll/build_ragdoll.py (the wolverine's ragdoll moved onto the alligator, built at every size) and
# ragdoll/build_intorg.py (the wolverine's organs warped into the alligator, size 100 scaled by tools/ragdoll_scale.py); archive entries by bare file
# name like Avalanche's. Character settings (pc0 #83AEC4B5, container 932E9257): a body-ragdoll group (34525969) and an
# organ group (EA3D5786) loaded at Rougarou only (reserves C4767A70 = [6]), one child per size keyed by
# name_hash("Alligator_<kind>_<size>"); per size a state group in FA9A4561 named "alligator_<size>" (E0B69D09) with the
# wolverine's four states (Default, DeadLyingDown, Dead, PosematchingBlendIn) on the new file. The wolverine's groups
# go back to Redfeather only (the first alligator test borrowed them at Rougarou).
sys.path.insert(0, os.path.join(HERE, 'ragdoll'))
import build_ragdoll, build_intorg
RAGDOLL_SETTINGS, H_RESERVES, H_HKX = 0x83AEC4B5, 0xC4767A70, 0x6F57DC91
H_STATE_NAME, H_STATE_FILE, H_SET_NAME, H_ORGAN_NAME = 0x82EB551D, 0x82EB551D, 0xE0B69D09, 0x5DF6FB75
ALLIGATOR_RAGDOLL_SIZES = AS.RAGDOLL_SIZES
RAG_DIR = 'Animations/Ragdoll/Alligator/'
if NEW_SKELETON and '--test-mesh' not in sys.argv:
    src_dir = os.path.join(HERE, 'source', 'wildmesh', 'alligator_-_realistic_3d_model_demo_free')
    wm_skel = os.path.join(BUILD, 'wm', 'alligator_reference.skeleton')
    template = entry('Wolverine_ragdoll_100.hkx').decode('latin-1')
    mesh = build_ragdoll.mesh_points(os.path.join(src_dir, 'scene.gltf'),
                                     build_ragdoll.read_skeleton(wm_skel)['names'])
    org100 = build_intorg.build(entry('Wolverine_intorg_100.hkx').decode('latin-1'), wm_skel)
    org100 = org100.replace('Wolverine_Reference<', 'Alligator_Reference<')       # the name the game's skeleton has
    base = os.path.join(BUILD, 'Alligator_intorg_100.hkx')
    open(base, 'w', encoding='latin-1', newline='').write(org100)
    for size in ALLIGATOR_RAGDOLL_SIZES:
        for kind in ('ragdoll', 'intorg'):
            name = f'Alligator_{kind}_{size}.hkx'
            dst = os.path.join(BUILD, name)
            if kind == 'ragdoll':                 # built at every size: its masses grow with the animal
                open(dst, 'w', encoding='latin-1', newline='').write(
                    build_ragdoll.build(template, wm_skel, None, size, mesh=mesh))
            elif size != 100:
                r = subprocess.run([sys.executable, '-I', os.path.join(TOOLS, 'ragdoll_scale.py'), base, dst, str(size / 100)],
                                   capture_output=True, text=True)
                if r.returncode:
                    sys.exit(f'{name}: {r.stdout}{r.stderr}')
            outputs.append((name, dst))
    print(f'  ragdolls: {len(build_ragdoll.BODIES)} bodies + organs, sizes {ALLIGATOR_RAGDOLL_SIZES}')

    rag = P.read(entry(RAGDOLL_SETTINGS))
    rag_root = dict(P.children(dict(P.children(rag))[0x932E9257]))

    def reserves(group, res):
        for kind, entries in group:
            if kind == 5:
                for i, e in enumerate(entries):
                    if e[0] == H_RESERVES:
                        entries[i] = (e[0], e[1], struct.pack(f'<I{len(res)}i', len(res), *res))
                        return
        raise KeyError('reserves')

    for cont, kind in ((0x34525969, 'ragdoll'), (0xEA3D5786, 'intorg')):
        groups = next(e for k, e in rag_root[cont] if k == 4)
        groups[:] = [(h, g) for h, g in groups if h != name_hash(f'Alligator_{kind}')]          # idempotent
        wolf = next(g for h, g in groups
                    if any(c == name_hash(f'Wolverine_{kind}_100') for c, _ in next(e for k, e in g if k == 4)))
        reserves(wolf, [3])
        new = copy.deepcopy(wolf)
        reserves(new, [6])
        kids = next(e for k, e in new if k == 4)
        src = next(c for h, c in kids if h == name_hash(f'Wolverine_{kind}_100'))
        kids[:] = []
        for size in ALLIGATOR_RAGDOLL_SIZES:
            child = copy.deepcopy(src)
            for k2, props in child:
                if k2 == 5:
                    props[:] = [P.prop_str(H_HKX, f'{RAG_DIR}Alligator_{kind}_{size}.hkx') if e[0] == H_HKX else
                                P.prop_str(H_ORGAN_NAME, f'alligator_{size}') if e[0] == H_ORGAN_NAME else e for e in props]
            kids.append((name_hash(f'Alligator_{kind}_{size}'), child))
        kids.sort(key=lambda x: x[0])
        groups.append((name_hash(f'Alligator_{kind}'), new))
        groups.sort(key=lambda x: x[0])
    states = next(e for k, e in rag_root[0xFA9A4561] if k == 4)
    wolf_state = next(g for h, g in states if P.get_prop(g, H_SET_NAME) == 'wolverine_100')
    states[:] = [(h, g) for h, g in states if not str(P.get_prop(g, H_SET_NAME)).startswith('alligator_')]
    for size in ALLIGATOR_RAGDOLL_SIZES:
        g = copy.deepcopy(wolf_state)
        for k2, props in g:
            if k2 == 5:
                props[:] = [P.prop_str(H_SET_NAME, f'alligator_{size}') if e[0] == H_SET_NAME else e for e in props]
        for _, st in P.children(g):
            for k2, props in st:
                if k2 == 5:
                    props[:] = [P.prop_str(H_STATE_FILE, f'{RAG_DIR}Alligator_ragdoll_{size}.hkx') if e[0] == H_STATE_FILE
                                else e for e in props]
        states.append((name_hash(f'alligator_{size}'), g))
    states.sort(key=lambda x: x[0])
    print('  ragdoll settings: alligator sets at Rougarou, wolverine sets back to Redfeather only')
    emit(f'#{RAGDOLL_SETTINGS:08X}', 'character_settings.bin', P.write(rag))

# ---------------------------------------------------------------- 6. sound banks at Rougarou (reserve_06)
SOUND_SETTINGS, ADDED_BANKS = 0xFBA7C251, (68, 84) + sound.BANKS
ss = P.read(entry(SOUND_SETTINGS))
H_RESERVE_BANKS = hashlittle(b'reserve_sound_banks')
banks_node = None
for _, top in P.children(ss):
    for _, section in P.children(top):
        lists = dict(P.children(section))
        if H_RESERVE_BANKS in lists:
            banks_node = dict(P.children(lists[H_RESERVE_BANKS]))[hashlittle(b'reserve_06')]
bank_props = next(e for k, e in banks_node if k == 5)
bank_keys = {hashlittle(f'reserve_sound_bank_{i:02d}'.encode()): i for i in range(64)}
assert sorted(bank_keys[e[0]] for e in bank_props) == list(range(len(bank_props))), 'unexpected bank list keys'
for bank in ADDED_BANKS:
    if bank not in [struct.unpack('<i', e[2])[0] for e in bank_props]:
        bank_props.append(P.prop_int(hashlittle(f'reserve_sound_bank_{len(bank_props):02d}'.encode()), bank))
bank_props.sort(key=lambda e: e[0])
print('  Rougarou sound banks:', [struct.unpack('<i', e[2])[0] for e in bank_props])
emit(f'#{SOUND_SETTINGS:08X}', 'sound_settings.bin', P.write(ss))

# ---------------------------------------------------------------- name in the game's localization table
# mods/wolverine_game_files and mandarin_game_files rebuild this table from their own base and drop the alligator's row
# (2026-11-25: spotted alligators named [hun_species_t_rex] again): written here too, from the live table. The T_REX
# slot's row of the old installs is taken out.
import species_names
LOC_HASH = 0xAD45D6C4
loc = entry(LOC_HASH)
lines = [l for l in loc.split(b'\n') if l and not l.startswith((f'#D#{slot.LOC_KEY}#D#'.encode(),
                                                                 f'#D#[hun_species_{slot.OLD_KEY}]#D#'.encode()))]
row = '#D#,#D#'.join([f'#D#{slot.LOC_KEY}'] + species_names.NAMES[slot.KEY] + ['XXXX#D#']).encode('utf-8')
assert row.count(b'#D#,#D#') == lines[0].count(b'#D#,#D#'), 'localization column count'
emit(f'#{LOC_HASH:08X}', 'localization.csv', b'\n'.join(lines) + b'\n' + row + b'\n')

if '--build' in sys.argv:
    sys.exit(0)
args = [sys.executable, '-I', os.path.join(TOOLS, 'arc_put.py'), ARCHIVES, BACKUP]
for name, path in outputs:
    args += [name, path]
subprocess.run(args, check=True)
species_ids.claim(root, slot.KEY, SLOT, slot.MOD)
print(f'  species registry: id {SLOT} claimed for {slot.KEY}')
# (the herd and the server's species data: mods/crocodile_test/apply.py, to run next)
if NEW_SKELETON and '--test-mesh' not in sys.argv:          # lodge, pose pack item and pictures
    import lodge_server
    lodge_server.apply(os.path.join(root, 'server'), species_id=SLOT, poses=POSES)
    import clues
    clues.server(os.path.join(root, 'server'))
print('installed: now run mods/crocodile_test/apply.py and mods/alligator/missions.py')
