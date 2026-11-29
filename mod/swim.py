"""Swimming for the alligator (apply.py --swim), grafted from the polar bear and extended (tests 2026-11-27).

How the game swims a land animal:
- the state machine (.afsm, XML) goes from walk/trot/run to a swim state when C_BELOW_WATER_LEVEL holds
  (CBelowWaterLevel: threshold t >= 0 = "deeper than t metres under the water level"; t < 0 = "no deeper than |t|"),
  the water level being a fixed height of 200 m (CBelowWaterLevel::Evaluate);
- ONLY in S_NAVIGATE_SWIM / S_WALK_TO_SWIM / S_TROT_TO_SWIM / S_RUN_TO_SWIM, CAnimalController::HoldHeightInWater holds
  the animal's origin SWIM_DEPTH metres under that level (animal-file property 32B9095F: polar bear 1.0, water
  buffalo 1.55); in any other state it walks on the bottom;
- the character class (animal-file string DD0A71AE) decides the tilt: CDeerCharacter ('quadruped') stays level in the
  swim states, the wolf's class keeps following the slope of the bottom (the alligator tilted up and down), so
  apply.py --swim makes it 'quadruped';
- the animation set (.asb) names the animation of each state: anim entry (keyed by anim name) + state -> anim row.
The polar bear's states are taken, but: fleeing in deep water left its swim state (and sank) on a trot, a run or a
sprint, so every way out now asks for shallow water, and S_RUN_TO_SWIM (held at the surface like S_NAVIGATE_SWIM) is
the looping FAST swim. Clips: anims/amphibious.py. As for the polar bear there is no swim idle, charge or death in
water.
"""
import copy, re, struct
import propbin_rw as P
import sarc

SWIM_DEPTH_PROPERTY = 0x32B9095F
SWIM_DEPTH = 0.30          # how far under the surface the origin (the feet) is held: the back stays just out
NO_DEPTH_LIMIT = 100.0     # metres of water the AI may send a swimming alligator into
CLASS_PROPERTY, SWIM_CLASS = 0xDD0A71AE, 'quadruped'
ENTER = 0.28               # starts swimming when deeper than this (must be below SWIM_DEPTH)
LEAVE = 0.20               # walks again when shallower than this

STATES = ('S_NAVIGATE_SWIM', 'S_WALK_TO_SWIM', 'S_TROT_TO_SWIM', 'S_RUN_TO_SWIM',
          'S_SWIM_TO_WALK', 'S_SWIM_TO_TROT', 'S_SWIM_TO_RUN')
CALM, FAST = 'S_NAVIGATE_SWIM', 'S_RUN_TO_SWIM'          # the two looping states
DIES = ('T_DIE_RUNNING', 'T_DIE_LEFT', 'T_DIE_RIGHT')
RUN, DEEP, SHALLOW = 'C_RUN_SPEED_INPUT', 'C_BELOW_WATER_LEVEL', 'C_ABOVE_SWIM_NAV_BREAKOUT'
DONE = 'C_WAIT_FOR_ANIM_TO_FINISH'
# new transitions: name -> (destination, event, conditions)
TRANSITIONS = {
    # cruising: speed up, leave when shallow, else keep going (the first one that holds wins)
    'T_SWIM_SPEED_UP': (FAST, 'ACT_NAVIGATE', (RUN, DEEP)),
    'T_SWIM_OUT_RUN': ('S_SWIM_TO_RUN', 'ACT_NAVIGATE', (RUN, SHALLOW, DONE)),
    'T_SWIM_OUT_WALK': ('S_SWIM_TO_WALK', 'ACT_NAVIGATE', (SHALLOW, DONE)),
    'T_SWIM_OUT_TROT': ('S_SWIM_TO_TROT', 'ACT_NAVIGATE_TROT', (SHALLOW, DONE)),
    'T_SWIM_OUT_STOP': ('S_SWIM_TO_WALK', 'ACT_NONE', (SHALLOW, DONE)),
    'T_SWIM_ON': (CALM, 'ACT_NAVIGATE', ()),
    'T_SWIM_ON_TROT': (CALM, 'ACT_NAVIGATE_TROT', ()),
    'T_SWIM_ON_CAUTIOUS': (CALM, 'ACT_CAUTIOUS', ()),
    # fast (fleeing)
    'T_FAST_OUT_RUN': ('S_SWIM_TO_RUN', 'ACT_NAVIGATE', (RUN, SHALLOW)),
    'T_FAST_OUT_WALK': ('S_SWIM_TO_WALK', 'ACT_NAVIGATE', (SHALLOW,)),
    'T_FAST_OUT_STOP': ('S_SWIM_TO_WALK', 'ACT_NONE', (SHALLOW,)),
    'T_FAST_ON': (FAST, 'ACT_NAVIGATE', (RUN,)),
    'T_FAST_SLOW_DOWN': (CALM, 'ACT_NAVIGATE', ()),
    'T_FAST_SLOW_DOWN_TROT': (CALM, 'ACT_NAVIGATE_TROT', ()),
    'T_FAST_SLOW_DOWN_CAUTIOUS': (CALM, 'ACT_CAUTIOUS', ()),
    'T_FAST_SLOW_DOWN_STOP': (CALM, 'ACT_NONE', ()),
    # into the water from the land states
    'T_TROT_ON_TROT_TO_SWIM': ('S_TROT_TO_SWIM', 'ACT_NAVIGATE_TROT', (DEEP, DONE)),
    'T_RUN_INTO_FAST_SWIM': (FAST, 'ACT_NAVIGATE', (DEEP, DONE)),
    'T_CAUTIOUS_TO_SWIM': (CALM, 'ACT_CAUTIOUS', (DEEP,)),
}
LOOPS = {CALM: DIES + tuple(n for n in TRANSITIONS if n.startswith('T_SWIM_')),
         FAST: DIES + tuple(n for n in TRANSITIONS if n.startswith('T_FAST_'))}
ENTRIES = {'S_NAVIGATE_WALK': ('T_WALK_TO_SWIM_WAIT_FOR_ANIM',),
           'S_NAVIGATE_TROT': ('T_TROT_TO_SWIM_WAIT_FOR_ANIM', 'T_TROT_ON_TROT_TO_SWIM'),
           'S_NAVIGATE_RUN': ('T_RUN_INTO_FAST_SWIM',),
           'S_NAVIGATE_SPRINT': ('T_RUN_INTO_FAST_SWIM',),
           'S_NAVIGATE_CAUTIOUS': ('T_CAUTIOUS_TO_SWIM',)}
CONDITIONS = {DEEP: ENTER, SHALLOW: -LEAVE}
# anim name -> (main clip, left clip, right clip)
CLIPS = {'AnimNavigateSwim': ('swim', 'swim_banklft', 'swim_bankrgt'),
         'AnimRunToSwim': ('swim_fast', 'swim_fast_banklft', 'swim_fast_bankrgt'),     # the looping fast swim
         'AnimWalkToSwim': ('enter_water',), 'AnimTrotToSwim': ('enter_water',),
         'AnimSwimToWalk': ('exit_water',), 'AnimSwimToTrot': ('exit_water',), 'AnimSwimToRun': ('exit_water',)}
LOOPING = {'AnimRunToSwim': 'AnimNavigateSwim'}       # take the polar bear's looping entry, not its one-shot one

H_NAME, H_STATE, H_TRACK, H_SPEED = 0x0703FC2D, 0xBD485DDE, 0x4D026D5B, 0xB7A9D0B3
H_MAIN, H_LEFT, H_RIGHT = 0x3538C755, 0x25759A4F, 0x077436BF


# ------------------------------------------------------------------ state machine
def _span(text, name):
    """(start, end) of the <object name="name"> ... </object> block, nesting counted."""
    start = text.index(f'<object name="{name}">')
    depth = 0
    for m in re.finditer(r'<object\b[^>]*?(/?)>|</object>', text[start:]):
        if m.group(0) == '</object>':
            depth -= 1
        elif not m.group(1):
            depth += 1
        if depth == 0:
            return start, start + m.end()
    raise ValueError(f'unclosed block {name}')


def _block(text, name):
    a, b = _span(text, name)
    return text[a:b]


def _transitions(block):
    return [t.strip() for t in re.findall(r'<value name="Transition\d+"[^>]*>([^<]*)</value>', block)]


def _with_transitions(block, names):
    lines = ''.join(f'\n\t\t\t\t<value name="Transition{i}" type="string">{n}</value>' for i, n in enumerate(names))
    new, count = re.subn(r'(<object name="Transitions">).*?(\s*</object>)', lambda m: m.group(1) + lines + m.group(2),
                         block, count=1, flags=re.S)
    assert count == 1
    return new


def _transition(name):
    dest, event, conditions = TRANSITIONS[name]
    lines = ''.join(f'\n\t\t\t\t<value name="Condition{i}" type="string">{c}</value>' for i, c in enumerate(conditions))
    return (f'<object name="{name}">\n\t\t\t<value name="Dest" type="string">{dest}</value>\n'
            f'\t\t\t<value name="Event" type="string">{event}</value>\n'
            f'\t\t\t<object name="Conditions">{lines}\n\t\t\t</object>\n\t\t</object>')


def afsm(data, polar):
    text = data.decode('latin-1')
    nl = '\r\n' if '\r\n' in text else '\n'
    text = text.replace('\r\n', '\n')
    bear = re.sub(r'<!--.*?-->', '', polar.decode('latin-1').replace('\r\n', '\n'), flags=re.S)
    bare = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    assert 'SWIM' not in bare, 'the state machine already swims'

    states = []
    for name in STATES:
        if name in LOOPS:       # both looping states are the polar bear's swim state with our own ways out
            block = _block(bear, CALM).replace(f'<object name="{CALM}">', f'<object name="{name}">', 1)
            block = _with_transitions(block, list(LOOPS[name]))
        else:
            block = _block(bear, name)
        states.append(block)
    used = [t for b in states for t in _transitions(b)] + [t for names in ENTRIES.values() for t in names]
    new_t = [_transition(n) if n in TRANSITIONS else _block(bear, n)
             for n in dict.fromkeys(used) if f'<object name="{n}">' not in bare]
    wanted = {c.strip() for b in new_t for c in re.findall(r'<value name="Condition\d+"[^>]*>([^<]*)</value>', b)}
    new_c = []
    for name in sorted(wanted):
        if f'<object name="{name}">' in bare:
            continue
        block = _block(bear, name)
        assert name in CONDITIONS, f'condition {name} missing from the alligator state machine'
        block, count = re.subn(r'(name="LowerThanThreshold"[^>]*>)[^<]*', lambda m: m.group(1) + str(CONDITIONS[name]), block)
        assert count == 1
        new_c.append(block)

    # land states: try the water FIRST (the first transition that holds wins, and their lists begin with the loops that
    # answer the same event)
    for state, names in ENTRIES.items():
        a, b = _span(text, state)
        text = text[:a] + _with_transitions(text[a:b], list(names) + _transitions(text[a:b])) + text[b:]
    # each new block goes in front of an existing one of its kind (so it lands in the same section)
    for anchor, blocks in (('S_NAVIGATE_WALK', states), ('T_DIE_LEFT', new_t), ('C_WAIT_FOR_ANIM_TO_FINISH', new_c)):
        a, _ = _span(text, anchor)
        text = text[:a] + ''.join(b + '\n\t\t' for b in blocks) + text[a:]
    return text.replace('\n', nl).encode('latin-1')


# ------------------------------------------------------------------ animation set
def _props(node):
    return {h: i for kind, entries in node if kind == 5 for i, (h, _, _) in enumerate(entries)}


def _list(node):
    return next(entries for kind, entries in node if kind == 5)


def _string(node, h):
    if h not in _props(node):
        return None
    return _list(node)[_props(node)[h]][2][2:].decode('latin-1').rstrip('\0')


def _set(node, h, entry):
    _list(node)[_props(node)[h]] = entry


def _sections(tree):
    """The two child lists of an animation set: animations (keyed by name) and state -> animation rows."""
    anims = rows = None
    stack = [tree]
    while stack:
        node = stack.pop()
        for kind, entries in node:
            if kind != 4:
                continue
            named = [n for _, n in entries if _string(n, H_NAME) if any(k == 5 for k, _ in n)] if entries else []
            if len(named) > 10:
                if _string(named[0], H_STATE) is None:
                    anims = entries
                else:
                    rows = entries
            else:
                stack += [n for _, n in entries]
    assert anims is not None and rows is not None
    return anims, rows


def asb(data, polar):
    tree, bear = P.read(data), P.read(polar)
    anims, rows = _sections(tree)
    bear_anims, bear_rows = _sections(bear)
    for name, clips in CLIPS.items():
        key = next(k for k, n in bear_anims if _string(n, H_NAME) == name)
        node = copy.deepcopy(next(n for _, n in bear_anims if _string(n, H_NAME) == LOOPING.get(name, name)))
        _set(node, H_NAME, P.prop_str(H_NAME, name))
        _set(node, H_TRACK, P.prop_str(H_TRACK, ''))            # no sounds or footsteps
        _set(node, H_SPEED, (H_SPEED, 2, struct.pack('<f', 1.0)))
        children = [child for kind, entries in node if kind == 4 for _, child in entries]
        assert len(children) == 1
        paths = {h: f'animations\\character\\alligator\\a_alligator_{c}.hkx' for h, c in zip((H_MAIN, H_LEFT, H_RIGHT), clips)}
        entries = _list(children[0])
        assert {e[0] for e in entries} == set(paths), (name, entries)
        entries[:] = [P.prop_str(e[0], paths[e[0]]) for e in entries]
        assert key not in {k for k, _ in anims}
        anims.append((key, node))
    wanted = set(STATES)
    for key, node in bear_rows:
        if _string(node, H_STATE) in wanted:
            assert _string(node, H_NAME) in CLIPS and key not in {k for k, _ in rows}
            rows.append((key, copy.deepcopy(node)))
            wanted.discard(_string(node, H_STATE))
    assert not wanted, f'no animation row for {wanted}'
    anims.sort(key=lambda e: e[0])
    rows.sort(key=lambda e: e[0])
    return P.write(tree)


def graft(files, entry):
    """Change alligator.afsm / alligator.asb of the container's file list in place; entry(name) reads an archive."""
    bear = {n: d for n, d in sarc.read(entry('polar_bear.eez'))}
    done = 0
    for f in files:
        if f[0] == 'alligator.afsm':
            f[1] = afsm(f[1], bear['polar_bear.afsm'])
            done += 1
        elif f[0] == 'alligator.asb':
            f[1] = asb(f[1], bear['polar_bear.asb'])
            done += 1
    assert done == 2


def animal_property():
    return (SWIM_DEPTH_PROPERTY, 2, struct.pack('<f', SWIM_DEPTH))
