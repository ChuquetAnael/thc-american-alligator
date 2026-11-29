"""The alligator's own voice: a bellow (the call, both sexes) and a threat (fight, defence, bluff charge). Used by
apply.py. The recordings are sounds/clips/*.mp3 (sources and licences: sounds/cut_clips.py).

An animal sound is an event of the game's FMOD Designer project (pc10 #D9693D5D, data in its LGCY chunk) addressed by
(sound bank id, event position in the bank's group); the event plays a "sound definition", a list of samples of the
global sample bank (pc10 #EA95FF61, FSB5). Two events nothing uses offline are taken over:
- call:   bank 84 event 5, the lynx mating call, which no animal uses: a real far call with curves on the distance
          (the crow's call, tried first, has none and sounded right next to the player);
- threat: bank 31 event 6, the ghost kangaroo's call (Halloween variant, not spawned by the offline server).
The samples are appended to the global bank (names alligator_*, replaced on every run) and the events' sound
definitions point to them: the project file is edited in place, without changing its size. The animal file names the
two events, the AnimCall clip gets an event track playing the call, and both banks are loaded at Rougarou.
mods/mandarin_game_files rebuilds both files from their originals: run apply.py again after it.
"""
import os, re, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..', 'mandarin_game_files', 'flying_call'))
import propbin_rw as P
import build_call                                     # build_call.frames: the MPEG frames of an .mp3

FEV_HASH, FSB_HASH = 0xD9693D5D, 0xEA95FF61
CALL, THREAT = (84, 5), (31, 6)                       # (sound bank id, event position)
BANKS = (CALL[0], THREAT[0])                          # to load at Rougarou
CLIPS = {'call': ['call_1', 'call_2', 'call_3'], 'threat': ['threat_1', 'threat_2', 'threat_3']}
# event name, sound definition index, its name
EVENTS = {'call': ('05_lynx_mating_call', 588, '/animal/lynx/snd_lynx_call_rvb-001'),
          'threat': ('06_kangaroo_call_spooky', 365, '/animal/kangaroo_ghost/vox_spky_kang_call01')}
VOLUME = 1.0                                          # event and sound instance volume (0 dB)
PREFIX = 'alligator_'
CALL_TRACK, CHARGE_TRACK = 'a_x_t90', 'a_x_t91'       # new event tracks of alligator.eez
# The charge itself is the looping AnimCharge run: attack/defence clips only play on contact (owner 2026-11-27: charged
# without a sound). Like the grizzly's, whose charge loop's track holds its roar, AnimCharge plays the threat at every
# cycle and the event allows one playback at a time (u32 at event +44: 8 for the ghost call).
THREAT_PLAYBACKS = 1
# With one playback, "max playbacks behaviour" (u32 at event +120) 3 = steal restarted the sound at every cycle of the
# run (owner: only its beginning was heard); 4 = just fail: the new one is dropped while the sound plays.
JUST_FAIL = 4
H_EVENTS, H_TIME, H_EVENT, H_EVENT_PARAM = 0x49F74DFD, 0x420FF89E, 0xCB0CC3F4, 0x065B3289
H_CLIP, H_CLIP_NAME, H_EVENT_TRACK = 0x28FA9C38, 0x0703FC2D, 0x4D026D5B
FIRST_EVENT_ID, SECOND_EVENT_ID = 0xAB79387C, 0xA78A31B4
# animal file: call descriptions
H_MALE_CALL, H_FEMALE_CALL, H_FIGHT = 0x0F18DDA4, 0xCAA37F93, 0x115DD3E5
H_BANK, H_SOUND = 0x260A4DE6, 0x8E51E9E6


def clip(name):
    return open(os.path.join(HERE, 'sounds', 'clips', name + '.mp3'), 'rb').read()


def samples():
    """[(sample name, mp3)] in the order they are appended."""
    return [(PREFIX + n, clip(n)) for kind in ('call', 'threat') for n in CLIPS[kind]]


def fsb(data):
    """The global sample bank with the alligator's samples (earlier ones removed first)."""
    ver, num, shdr, nsize, dsize, mode = struct.unpack_from('<IIIIII', data, 4)
    assert data[:4] == b'FSB5' and ver == 1 and mode == 11
    head, rest = data[:60], data[60:]
    shdrs, names_blk, body = rest[:shdr], rest[shdr:shdr + nsize], rest[shdr + nsize:shdr + nsize + dsize]
    names = [names_blk[o:names_blk.index(b'\0', o)] for o in struct.unpack_from(f'<{num}I', names_blk, 0)]
    starts, offsets, p = [], [], 0
    for _ in range(num):
        starts.append(p)
        v = struct.unpack_from('<Q', shdrs, p)[0]
        offsets.append(((v >> 6) & 0xFFFFFFF) * 16)
        p += 8
        extra = v & 1
        while extra:
            c = struct.unpack_from('<I', shdrs, p)[0]
            extra = c & 1
            p += 4 + ((c >> 1) & 0xFFFFFF)
    ours = [i for i, n in enumerate(names) if n.startswith(PREFIX.encode())]
    keep = ours[0] if ours else num
    assert ours == list(range(keep, num)), 'alligator samples are not the last ones of the bank'
    if ours:
        shdrs, body, names = shdrs[:starts[keep]], body[:offsets[keep]], names[:keep]
    shdrs, body = bytearray(shdrs), bytearray(body)
    for name, mp3 in samples():
        while len(body) % 32:
            body.append(0)
        frames = build_call.frames(mp3)
        n = len(frames) * 1152
        v = 1 | (8 << 1) | (1 << 5) | ((len(body) // 16) << 6) | (n << 34)       # 44.1 kHz stereo, loop chunk
        shdrs += struct.pack('<Q', v) + struct.pack('<III', (3 << 25) | (8 << 1), 0, n - 1)
        body += b''.join(f + bytes(-len(f) % 4) for f in frames)
        names.append(name.encode())
    table, strings = bytearray(4 * len(names)), bytearray()
    for i, name in enumerate(names):
        struct.pack_into('<I', table, 4 * i, 4 * len(names) + len(strings))
        strings += name + b'\0'
    names_blk = bytes(table + strings)
    names_blk += bytes(-len(names_blk) % 32)
    while len(body) % 32:
        body.append(0)
    head = bytearray(head)
    struct.pack_into('<IIIII', head, 8, len(names), len(shdrs), len(names_blk), len(body), mode)
    return bytes(head) + bytes(shdrs) + names_blk + bytes(body), len(names) - len(samples())


def fev(data, first_sample):
    """The sound project with the two events playing the alligator's samples (same size)."""
    out = bytearray(data)
    s = data.index(b'STRR') + 8
    count = struct.unpack_from('<I', data, s)[0]
    offs = struct.unpack_from(f'<{count}I', data, s + 4)
    base = s + 4 + 4 * count
    strings = [data[base + o:data.index(b'\0', base + o)].decode('latin-1') for o in offs]
    lg = data.index(b'LGCY') + 8
    g = data[lg:data.index(b'EPRP', lg)]

    # sound definitions: u32 count, then [name][property set][n waves] + waves [type][weight]
    # (type 0: [length][path\0][wave bank][sample][ms]; type 1, oscillator: 8 bytes)
    n_defs, first_name = 745, 0x2F6                    # count, string index of the first definition's name
    p = g.find(struct.pack('<II', n_defs, first_name))
    assert p >= 0, 'sound definition table not found'
    q, defs = p + 4, []
    for i in range(n_defs):
        name, _, n_waves = struct.unpack_from('<III', g, q)
        assert name == first_name + i, f'sound definition {i}'
        q += 12
        waves = []
        for _ in range(n_waves):
            kind = struct.unpack_from('<I', g, q)[0]
            q += 8
            if kind == 0:
                length = struct.unpack_from('<I', g, q)[0]
                q += 4 + length
                waves.append(q)
                q += 12
            elif kind == 1:
                q += 8
        defs.append((strings[name], waves))

    index = first_sample
    for key in ('call', 'threat'):
        event_name, def_index, def_name = EVENTS[key]
        events = [a for a in range(len(g) - 200)
                  if g[a:a + 4] == b'\x08\0\0\0' and struct.unpack_from('<I', g, a + 4)[0] == strings.index(event_name)
                  and g[a + 168:a + 176] == bytes.fromhex('010000000200ffff')]
        assert len(events) == 1, f'{event_name}: {len(events)} events'
        a = events[0]
        assert struct.unpack_from('<H', g, a + 182)[0] == def_index and defs[def_index][0] == def_name, event_name
        struct.pack_into('<f', out, lg + a + 24, VOLUME)
        # the sound instance's volume is the float at +188; +184 is another field, 0 in these events (the first
        # version wrote the volume there and both events stayed silent in game)
        struct.pack_into('<I', out, lg + a + 184, 0)
        struct.pack_into('<f', out, lg + a + 188, VOLUME)
        if key == 'threat':
            assert struct.unpack_from('<I', g, a + 44)[0] in (8, THREAT_PLAYBACKS), 'max playbacks'
            struct.pack_into('<I', out, lg + a + 44, THREAT_PLAYBACKS)
            assert struct.unpack_from('<I', g, a + 120)[0] in (3, JUST_FAIL), 'max playbacks behaviour'
            struct.pack_into('<I', out, lg + a + 120, JUST_FAIL)
        ms = [round(len(build_call.frames(clip(n))) * 1152 / 44.1) for n in CLIPS[key]]
        for w, at in enumerate(defs[def_index][1]):
            k = w % len(CLIPS[key])
            assert struct.unpack_from('<I', g, at)[0] == 0, 'sample outside the global bank'
            struct.pack_into('<III', out, lg + at, 0, index + k, ms[k])
        index += len(CLIPS[key])
    assert len(out) == len(data)
    return bytes(out)


def set_calls(animal):
    """Animal file tree: male and female call = the bellow, fight = the threat."""
    wanted = {H_MALE_CALL: CALL, H_FEMALE_CALL: CALL, H_FIGHT: THREAT}
    done = []

    def walk(node, key):
        for kind, entries in node:
            if kind == 5:
                if key in wanted and any(e[0] == H_BANK for e in entries):
                    bank, sound = wanted[key]
                    entries[:] = [P.prop_int(H_BANK, bank) if e[0] == H_BANK else
                                  P.prop_int(H_SOUND, sound) if e[0] == H_SOUND else e for e in entries]
                    done.append(key)
            else:
                for k, child in entries:
                    walk(child, k)

    walk(animal, None)
    assert sorted(done) == sorted(wanted), f'call descriptions: {[hex(k) for k in done]}'


def event_node(event_id, seconds, name):
    text = struct.pack('<H', len(name)) + name.encode()
    return (event_id, [(5, [(H_EVENT_PARAM, 3, struct.pack('<H', 0)), (H_TIME, 2, struct.pack('<f', seconds)),
                            (H_EVENT, 3, text)])])


def event_tracks(files):
    """alligator.eez file list [[name, data]]: AnimCall plays the call (as the coyote's does), AnimCharge keeps its
    footsteps and plays the threat."""
    asb_file = next(f for f in files if f[0].endswith('.asb'))
    tree = P.read(asb_file[1])
    clips = dict(P.children(list(P.children(tree))[0][1]))[H_CLIP]
    new = {b'AnimCall': CALL_TRACK, b'AnimCharge': CHARGE_TRACK}
    old = {}
    for _, node in P.children(clips):
        props = next(e for k, e in node if k == 5)
        values = {e[0]: e[2][2:] for e in props if e[1] == 3}
        clip_name = values.get(H_CLIP_NAME)
        if clip_name in new:
            assert H_EVENT_TRACK in values and clip_name not in old, f'{clip_name}: event track'
            old[clip_name] = values[H_EVENT_TRACK].decode().split('\\')[-1]
            path = f'animations\\eventtracks\\alligator\\{new[clip_name]}.event_track'
            props[:] = [P.prop_str(H_EVENT_TRACK, path) if e[0] == H_EVENT_TRACK else e for e in props]
    assert set(old) == set(new), old
    asb_file[1] = P.write(tree)
    call = P.write([(4, [(H_EVENTS, [(4, [event_node(FIRST_EVENT_ID, 0.2, 'play_call_sound')])])])])
    # the charge: the run's footsteps (its track is shared with the ordinary run, which stays silent) + the threat
    source = old[b'AnimCharge'].lower() + 'b'
    charge = P.read(next(f[1] for f in files if f[0].lower() == source))
    nodes = next(e for k, e in dict(P.children(charge))[H_EVENTS] if k == 4)
    free = next(i for i in (SECOND_EVENT_ID, 0xB29AB0A2, 0x680DF6C6, 0xAD74AF5C, 0x579E7FBD, 0xCACC10F9, 0x14B13CFB)
                if i not in [n[0] for n in nodes])
    nodes.append(event_node(free, 0.05, 'play_fight_sound'))
    nodes.sort(key=lambda n: n[0])
    for name, data in ((CALL_TRACK, call), (CHARGE_TRACK, P.write(charge))):
        name += '.event_trackb'
        assert not any(f[0] == name for f in files)
        files.append([name, data])
