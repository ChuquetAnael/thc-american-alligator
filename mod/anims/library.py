"""Every clip of the alligator's animation set, built for the alligator skeleton (owner's request 2026-11-25: remake the
wolverine clips for the reptile).

Building blocks (streams of (deltas, hips offset) per frame, see make_clips.Skel.pose for the deltas):
- the WildMesh source clips (model/from_wildmesh.anim_poses): its calm belly-down idle (looped), its whole idle, its trot;
- the generated reptile walk (make_clips.walk), with per-leg limp factors;
- layers on top of a stream: head (pitch/yaw spread over the neck), jaw, spine bend, body roll, tail curve, hips offset;
- transitions: a blend (per-bone slerp) from the end of one stream to the start of another.
Every clip keeps the frame count and the root motion of the wolverine clip it replaces (the AI's timings and speeds are
tuned on them). The additive clips (hit reactions, injured poses) are written as deltas with blend hint 1.

Axes (the model's, rest pose): x = the animal's right, y = up, z = backward (the head points to -z).
Head up = +pitch (about +x), turn left = +yaw (about +y), jaw opens = rotation of -angle about x, roll right = -z...

usage: python library.py <skeleton> <scene.gltf> <wolverine clip dir> <out dir> [clip names...]   (a few clips, preview)
python API: build_all(skel, gltf, wolf_dir, out_dir, only=None) -> list of written clip names
"""
import math, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
import make_clips as MC
import from_wildmesh as F
import gltf_read, ban_write, havok_spline as H

FPS = 30
I = np.array([0.0, 0.0, 0.0, 1.0])
NECK = ['Neck', 'Neck01', 'Neck02', 'Neck03']
SPINE = ['Spine', 'Spine1', 'Spine2', 'Spine3']
TAIL = F.OUR_TAIL
LEGS = {'FL': ('LeftArm', 'LeftForeArm', 'LeftHand'), 'FR': ('RightArm', 'RightForeArm', 'RightHand'),
        'BL': ('LeftUpLeg', 'LeftLeg', 'LeftFoot'), 'BR': ('RightUpLeg', 'RightLeg', 'RightFoot')}


# wolverine_game_files renamed the longest clip names to a_w_cNN.ban (directory room); matched back to the original
# clips by frame count, root motion and first pose (head_l/head_r to run are identical: c02/c03 by order)
RENAMED = {
    'hit_reaction_spine_l_to_runfwd_injured': 'c00', 'hit_reaction_spine_r_to_runfwd_injured': 'c01',
    'hit_reaction_head_l_to_runfwd_injured': 'c02', 'hit_reaction_head_r_to_runfwd_injured': 'c03',
    'hit_reaction_hip_l_to_runfwd_injured': 'c04', 'hit_reaction_hip_r_to_runfwd_injured': 'c05',
    'layidle_to_stringjump_lft': 'c06', 'layidle_to_stringjump_rgt': 'c07', 'walkbody_injured_banklft': 'c08',
    'walkbody_injured_bankrgt': 'c09', 'runbody_injured_banklft': 'c10', 'runbody_injured_bankrgt': 'c11',
    'layidle_to_sleepidle': 'c12', 'sleepidle_to_layidle': 'c13', 'idle_to_lay_injured': 'c14',
    'runfwd_to_sprintfwd': 'c15', 'sprintfwd_to_runfwd': 'c16', 'trotfwd_to_walkfwd': 'c17', 'walkfwd_to_trotfwd': 'c18',
    'runfwd_to_trotfwd': 'c19', 'runfwd_to_walkfwd': 'c20', 'sprintfwd_banklft': 'c21', 'sprintfwd_bankrgt': 'c22',
    'trotfwd_to_runfwd': 'c23', 'walkfwd_to_runfwd': 'c24', 'walkbody_injured': 'c25', 'eatidle_to_idle': 'c26',
    'idle_to_eatidle': 'c27', 'idle_to_hunting': 'c28', 'idle_to_trotfwd': 'c29', 'idle_to_walkfwd': 'c30',
    'layidle_to_idle': 'c31', 'runbody_injured': 'c32', 'trotfwd_to_idle': 'c33', 'walkfwd_banklft': 'c34',
    'walkfwd_bankrgt': 'c35', 'walkfwd_to_idle': 'c36', 'hunting_to_eat': 'c37', 'idle_to_runfwd': 'c38',
    'runfwd_banklft': 'c39', 'runfwd_bankrgt': 'c40', 'stringjump_lft': 'c41', 'stringjump_rgt': 'c42',
    'walkbl_injured': 'c43', 'walkbr_injured': 'c44', 'walkfl_injured': 'c45', 'walkfr_injured': 'c46',
    'runbl_injured': 'c47',
}
RENAMED = {f'a_wolverine_{k}.ban': f'a_w_{v}.ban' for k, v in RENAMED.items()}


def q(axis, deg):
    return MC.axis_angle(axis, deg)


def qmul(a, b):
    return MC.qmul(a, b)


def slerp(a, b, t):
    return gltf_read._qslerp(np.asarray(a, float), np.asarray(b, float), float(t))


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def curve(*keys):
    """Piecewise eased curve through (time fraction 0..1, value) keys."""
    keys = sorted(keys)

    def f(u):
        if u <= keys[0][0]:
            return keys[0][1]
        for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
            if u <= t1:
                return v0 + (v1 - v0) * ease((u - t0) / max(t1 - t0, 1e-9))
        return keys[-1][1]
    return f


# ------------------------------------------------------------------------------------------------ layers (in place)
def rot(D, bone, quat):
    D[bone] = qmul(D.get(bone, I), quat)


def head(D, pitch=0.0, yaw=0.0):
    """Head pitch/yaw (degrees) spread over the neck (60 %) and the head (40 %)."""
    for b in NECK:
        rot(D, b, qmul(q((0, 1, 0), yaw * 0.15), q((1, 0, 0), pitch * 0.15)))
    rot(D, 'Head', qmul(q((0, 1, 0), yaw * 0.4), q((1, 0, 0), pitch * 0.4)))


def jaw(D, open_deg):
    rot(D, 'Jaw', q((1, 0, 0), -open_deg))


def bend(D, yaw=0.0, pitch=0.0):
    """Trunk bend (degrees in total) over the four spine bones."""
    for b in SPINE:
        rot(D, b, qmul(q((0, 1, 0), yaw / 4), q((1, 0, 0), pitch / 4)))


def roll(D, deg):
    rot(D, 'Hips', q((0, 0, 1), deg))


def tail(D, yaw=0.0, pitch=0.0, curl=1.0):
    """Tail curve: yaw/pitch in degrees for the whole tail, more toward the tip when curl > 1."""
    n = len(TAIL)
    w = np.array([(k + 1) ** curl for k in range(n)], float)
    w /= w.sum()
    for k, b in enumerate(TAIL):
        rot(D, b, qmul(q((0, 1, 0), yaw * w[k]), q((1, 0, 0), pitch * w[k])))


def leg(D, tag, upper=(0.0, 0.0, 0.0), lower=(0.0, 0.0, 0.0)):
    """(pitch, yaw, roll) degrees on a leg's upper and lower bone."""
    b1, b2, _ = LEGS[tag]
    for b, (p, y, r) in ((b1, upper), (b2, lower)):
        rot(D, b, qmul(q((0, 1, 0), y), qmul(q((1, 0, 0), p), q((0, 0, 1), r))))


def damp_leg(D, tag, k):
    """Scale a leg's motion toward its rest pose (a stiff, hurt leg)."""
    for b in LEGS[tag]:
        if b in D:
            D[b] = slerp(I, D[b], k)


# ------------------------------------------------------------------------------------------------ the builder
class Lib:
    def __init__(self, skel, gltf, wolf_dir):
        self.sk = MC.Skel(skel)
        self.model = gltf_read.load(gltf)
        self.T = F.fit(self.model)
        self.wolf_dir = wolf_dir
        self.anims = {n.split('|')[-1]: i for i, n in enumerate(self.model['animations'])}
        self._calm = None

    # source streams
    def wm(self, anim, frames, window=None):
        return F.anim_poses(self.model, self.anims[anim], self.sk, self.T, frames, window=window, raw=True)

    def calm(self, frames, speed=1.0):
        """Belly down, chin on the ground (the source idle's first frame), breathing: the flanks rise every 3 s / speed,
        a whole number of breaths per clip so every idle loops on the same pose (speed 0 = still, the dead poses).
        The first version looped a 1.5 s window of the source idle in which the head was being lowered from 12 to 5 cm:
        it jumped back up at every loop (owner's test 2026-11-25)."""
        if self._calm is None:
            self._calm = self.wm('AmericanAlligator_Idle', 2)[0]
        cycles = 0 if speed <= 0 else max(1, round((frames - 1) / FPS / (3.0 / speed)))
        out = []
        for f in range(frames):
            D, off = self._copy(self._calm)
            b = 0.5 - 0.5 * math.cos(2 * math.pi * cycles * f / max(frames - 1, 1))
            rot(D, 'Spine2', q((1, 0, 0), 0.8 * b))         # chest swells a little (head kept on the ground)
            rot(D, 'Neck', q((1, 0, 0), -0.8 * b))
            out.append((D, off + np.array([0.0, 0.004 * b, 0.0])))
        return out

    def trot(self, frames, cycles=1):
        """The source trot; cycles > 1 plays its loop that many times in the clip (faster steps, less foot slide)."""
        a = self.anims['AmericanAlligator_Trot_F']
        return self.wm('AmericanAlligator_Trot_F', frames, (0.0, self.model['anims'][a]['duration'] * cycles))

    def walk(self, frames, leg_scale=None):
        return [(D, off) for D, off in MC.walk(self.sk, frames=frames, raw=True, leg_scale=leg_scale)[0]]

    @staticmethod
    def _copy(fr):
        D, off = fr
        return ({k: np.array(v) for k, v in D.items()}, np.array(off, float))

    def layered(self, stream, fn):
        """fn(u, D, off) with u = time fraction 0..1; returns a new stream."""
        out = []
        n = max(len(stream) - 1, 1)
        for f, fr in enumerate(stream):
            D, off = self._copy(fr)
            r = fn(f / n, D, off)
            out.append((D, r if isinstance(r, np.ndarray) else off))     # a layer may return a new hips offset
        return out

    def blend(self, a, b, frames, hold_a=0.0):
        """Transition from the last frame of stream a to the first frame of stream b (eased per-bone slerp)."""
        (Da, oa), (Db, ob) = a[-1], b[0]
        bones = set(Da) | set(Db)
        out = []
        for f in range(frames):
            u = ease(max(0.0, (f / max(frames - 1, 1) - hold_a) / (1 - hold_a)))
            D = {k: slerp(Da.get(k, I), Db.get(k, I), u) for k in bones}
            out.append((D, oa + (ob - oa) * u))
        return out

    # writing
    def file(self, name):
        """The container's file for an original clip name (renamed or not)."""
        return RENAMED.get(name, name)

    def frames_of(self, name):
        return H.locate(open(os.path.join(self.wolf_dir, self.file(name)), 'rb').read()).num_frames

    def motion_of(self, name, frames):
        secs, chunks, cn = ban_write.parse(open(os.path.join(self.wolf_dir, self.file(name)), 'rb').read())
        ref = chunks[cn.index('hkaDefaultAnimatedReferenceFrame')]
        cnt = struct.unpack_from('<i', ref.data, 56)[0]
        mot = [struct.unpack_from('<4f', ref.data, 64 + 16 * k) for k in range(cnt)]
        if cnt != frames:
            mot = [mot[min(int(round(k * (cnt - 1) / max(frames - 1, 1))), cnt - 1)] for k in range(frames)]
        return mot

    def poses(self, stream):
        hi = self.sk.index['Hips']
        return [self.sk.pose(D, {'Hips': self.sk.rest_t[hi] + off}) for D, off in stream]

    def write(self, name, stream, out_dir, additive_base=None):
        """additive_base: None (full pose clip) or a (deltas, offset) frame: the clip is written as deltas against it."""
        src = os.path.join(self.wolf_dir, self.file(name))
        poses = self.poses(stream)
        hint = None
        if additive_base is not None:
            base = self.poses([additive_base])[0]
            poses = [[(list(np.array(t) - np.array(bt)), list(qmul(MC.qconj(np.array(bq)), np.array(qq))), [1.0, 1.0, 1.0])
                      for (t, qq, s), (bt, bq, bs) in zip(p, base)] for p in poses]
            hint = 1
        data = ban_write.write(src, self.sk.names, poses, self.motion_of(name, len(poses)), blend_hint=hint)
        open(os.path.join(out_dir, self.file(name)), 'wb').write(data)


# ------------------------------------------------------------------------------------------------ the recipes
def recipes(L):
    """clip file -> function(frames) returning a stream (or (stream, additive base))."""
    R = {}
    n = L.frames_of

    def calm_with(fn, speed=1.0):
        return lambda fr: L.layered(L.calm(fr, speed), fn)

    # ---- idles (calm belly-down base)
    R['a_wolverine_idle.ban'] = lambda fr: L.calm(fr)
    R['a_wolverine_idle_1.ban'] = calm_with(lambda u, D, o: head(D, yaw=curve((0, 0), (0.3, 25), (0.7, 25), (1, 0))(u)))
    R['a_wolverine_idle_2.ban'] = lambda fr: L.wm('AmericanAlligator_Idle', fr)
    R['a_wolverine_idle_3.ban'] = calm_with(lambda u, D, o: tail(D, yaw=curve((0, 0), (0.4, 35), (0.8, -10), (1, 0))(u), curl=1.6))
    R['a_wolverine_idle_4.ban'] = calm_with(lambda u, D, o: head(D, pitch=curve((0, 0), (0.35, 12), (0.75, 12), (1, 0))(u)))
    R['a_wolverine_idle_5.ban'] = calm_with(lambda u, D, o: jaw(D, curve((0, 0), (0.2, 32), (0.8, 32), (1, 0))(u)))   # basking gape
    R['a_wolverine_idlelooklft.ban'] = calm_with(lambda u, D, o: head(D, yaw=curve((0, 0), (0.25, 40), (0.75, 40), (1, 0))(u)))
    R['a_wolverine_idlelookrgt.ban'] = calm_with(lambda u, D, o: head(D, yaw=curve((0, 0), (0.25, -40), (0.75, -40), (1, 0))(u)))
    R['a_wolverine_idlehear.ban'] = calm_with(lambda u, D, o: head(D, pitch=curve((0, 0), (0.2, 9), (0.8, 9), (1, 0))(u),
                                                                   yaw=curve((0, 0), (0.3, 12), (0.6, -8), (1, 0))(u)))
    R['a_wolverine_idlesmell.ban'] = calm_with(lambda u, D, o: head(D, pitch=curve((0, 0), (0.2, -6), (0.8, -6), (1, 0))(u),
                                                                    yaw=12 * math.sin(2 * math.pi * u * 2) * ease(u * 4) * ease((1 - u) * 4)))

    def eat(u, D, o):                                    # head tosses and snaps (swallowing prey)
        head(D, pitch=curve((0, 0), (0.15, 22), (0.3, 5), (0.45, 25), (0.6, 8), (1, 0))(u))
        jaw(D, curve((0, 0), (0.1, 28), (0.2, 4), (0.4, 30), (0.5, 3), (0.7, 18), (0.8, 0), (1, 0))(u))
    R['a_wolverine_idleeat.ban'] = calm_with(eat)
    R['a_wolverine_idlewounded.ban'] = calm_with(lambda u, D, o: (head(D, pitch=-7), roll(D, 5)), speed=0.6)

    # ---- display / fight (clips shared by several states)
    def bellow(u, D, o):                                 # call / bluff charge: head and tail raised, mouth ajar, trembling
        k = curve((0, 0), (0.2, 1), (0.85, 1), (1, 0))(u)
        head(D, pitch=20 * k)
        jaw(D, (8 + 4 * math.sin(u * 60)) * k)
        tail(D, pitch=14 * k, curl=0.7)
        return o + np.array([0.0, 0.012 * k, 0.0])
    R['a_wolverine_call_long.ban'] = calm_with(bellow)

    def snap(u, D, o):                                   # fight / hiss: quick open-lunge-close
        k = curve((0, 0), (0.25, 1), (0.55, 1), (0.7, 0.2), (1, 0))(u)
        jaw(D, 42 * k)
        head(D, pitch=10 * k)
        bend(D, pitch=-6 * k)
        return o + np.array([0.0, 0.01 * k, -0.03 * k])
    R['a_wolverine_call_short.ban'] = calm_with(snap)

    def stalk(seed):                                     # "hunting" (playful states): low, still, tail tip flicks
        return calm_with(lambda u, D, o: (head(D, pitch=-5, yaw=8 * math.sin(2 * math.pi * (u + seed))),
                                          tail(D, yaw=10 * math.sin(2 * math.pi * (2 * u + seed)), curl=2.5)), speed=0.7)
    for i in range(1, 5):
        R[f'a_wolverine_hunting_{i}.ban'] = stalk(i * 0.23)

    # ---- lying / sleeping (the calm idle is already belly down)
    for i, (p, y) in enumerate([(-4, 0), (-6, 14), (-6, -14), (-3, 6), (-7, -6)], start=1):
        R[f'a_wolverine_layidle_0{i}.ban'] = calm_with(lambda u, D, o, p=p, y=y: head(D, pitch=p, yaw=y), speed=0.8)
    R['a_wolverine_layidle.ban'] = calm_with(lambda u, D, o: head(D, pitch=-4), speed=0.8)
    R['a_wolverine_sleepidle.ban'] = calm_with(lambda u, D, o: (head(D, pitch=-8), tail(D, yaw=18, curl=1.2)), speed=0.45)
    R['a_wolverine_lay_injured.ban'] = calm_with(lambda u, D, o: (head(D, pitch=-9), roll(D, 9)), speed=0.5)

    # ---- dead poses (static): on its side, on the other side, belly up
    def dead(r, y, jaw_open):
        def fn(fr):
            def lay(u, D, o):
                roll(D, r)
                head(D, pitch=-4, yaw=y)
                jaw(D, jaw_open)
                tail(D, yaw=-y * 0.8, curl=1.3)
                for t in LEGS:
                    leg(D, t, upper=(0, 0, 18 if t[1] == 'L' else -18))
                return o + np.array([0.0, -0.07 if abs(r) < 120 else -0.03, 0.0])
            return L.layered(L.calm(fr, 0.0), lay)
        return fn
    R['a_wolverine_deadpose_01.ban'] = dead(82, 12, 14)
    R['a_wolverine_deadpose_02.ban'] = dead(-82, -10, 6)
    R['a_wolverine_deadpose_03.ban'] = dead(170, 5, 20)

    # ---- walking family
    R['a_wolverine_walkfwd.ban'] = lambda fr: L.walk(fr)
    for i, (hp, hy) in zip(range(2, 6), [(3, 6), (-3, -5), (4, -4), (0, 0)]):
        R[f'a_wolverine_walkfwd{i}.ban'] = (lambda hp, hy: lambda fr: L.layered(
            L.walk(fr), lambda u, D, o: head(D, pitch=hp, yaw=hy * math.sin(2 * math.pi * u))))(hp, hy)
    for side, s in (('lft', 1), ('rgt', -1)):
        R[f'a_wolverine_walkfwd_bank{side}.ban'] = (lambda s: lambda fr: L.layered(
            L.walk(fr), lambda u, D, o: (bend(D, yaw=14 * s), head(D, yaw=10 * s), tail(D, yaw=-12 * s))))(s)
    for tag in ('fl', 'fr', 'bl', 'br'):
        R[f'a_wolverine_walk{tag}_injured.ban'] = (lambda tag: lambda fr: L.layered(
            L.walk(fr, leg_scale={tag.upper(): 0.3}), lambda u, D, o: head(D, pitch=-5)))(tag)
    R['a_wolverine_walkbody_injured.ban'] = lambda fr: L.layered(L.walk(fr), lambda u, D, o: (head(D, pitch=-8), roll(D, 4)))
    for side, s in (('lft', 1), ('rgt', -1)):
        R[f'a_wolverine_walkbody_injured_bank{side}.ban'] = (lambda s: lambda fr: L.layered(
            L.walk(fr), lambda u, D, o: (head(D, pitch=-8, yaw=8 * s), bend(D, yaw=12 * s), tail(D, yaw=-10 * s))))(s)

    # ---- trot / run / sprint family (the source trot; the charge state plays runfwd)
    R['a_wolverine_trot.ban'] = lambda fr: L.trot(fr, 2)      # 1.37 m/s: one source cycle slid at 0.8 m/s
    R['a_wolverine_runfwd.ban'] = lambda fr: L.layered(L.trot(fr), lambda u, D, o: (head(D, pitch=4), jaw(D, 10)))
    R['a_wolverine_sprintfwd.ban'] = lambda fr: L.layered(L.trot(fr), lambda u, D, o: (head(D, pitch=6), jaw(D, 14), bend(D, pitch=-3)))
    for clip in ('runfwd', 'sprintfwd'):
        for side, s in (('lft', 1), ('rgt', -1)):
            R[f'a_wolverine_{clip}_bank{side}.ban'] = (lambda clip, s: lambda fr: L.layered(
                R[f'a_wolverine_{clip}.ban'](fr), lambda u, D, o: (bend(D, yaw=16 * s), head(D, yaw=10 * s), tail(D, yaw=-16 * s))))(clip, s)
    for tag in ('fl', 'fr', 'bl', 'br'):
        R[f'a_wolverine_run{tag}_injured.ban'] = (lambda tag: lambda fr: L.layered(
            L.trot(fr), lambda u, D, o: (damp_leg(D, tag.upper(), 0.25), head(D, pitch=-4))))(tag)
    R['a_wolverine_runbody_injured.ban'] = lambda fr: L.layered(L.trot(fr), lambda u, D, o: (head(D, pitch=-6), roll(D, 4)))
    for side, s in (('lft', 1), ('rgt', -1)):
        R[f'a_wolverine_runbody_injured_bank{side}.ban'] = (lambda s: lambda fr: L.layered(
            L.trot(fr), lambda u, D, o: (head(D, pitch=-6, yaw=8 * s), bend(D, yaw=14 * s), tail(D, yaw=-14 * s))))(s)

    # ---- hit reactions (additive, against the calm idle's first frame) and injured layers
    def hit(kind, s):
        def fn(fr):
            k = curve((0, 0), (0.2, 1), (1, 0))
            def flinch(u, D, o):
                a = k(u)
                if kind == 'head':
                    head(D, yaw=-22 * s * a, pitch=-8 * a)
                    jaw(D, 10 * a)
                elif kind == 'spine':
                    bend(D, yaw=-16 * s * a)
                    roll(D, 8 * s * a)
                else:                                            # hip
                    roll(D, 10 * s * a)
                    tail(D, yaw=-18 * s * a)
            base = L.calm(1)[0]
            return L.layered([base] * fr, flinch), base
        return fn
    for kind in ('head', 'spine', 'hip'):
        for side, s in (('l', 1), ('r', -1)):
            R[f'a_wolverine_hit_reaction_{kind}_{side}.ban'] = hit(kind, s)

    def injured(fn_layer):
        def fn(fr):
            base = L.calm(1)[0]
            return L.layered([base] * fr, lambda u, D, o: fn_layer(D)), base
        return fn
    R['a_wolverine_idlebody_injured_pose.ban'] = injured(lambda D: (head(D, pitch=-7), roll(D, 5)))
    for tag in ('fl', 'fr', 'bl', 'br'):
        sgn = 1 if tag[1] == 'l' else -1
        R[f'a_wolverine_idle{tag}_injured_pose.ban'] = (lambda tag, sgn: injured(
            lambda D: leg(D, tag.upper(), upper=(0, 0, 14 * sgn))))(tag, sgn)
    return R


def transitions(L, R):
    """Transition clips (the wolverine's long names were shortened to a_w_cNN in the container): file -> (from, to)."""
    walk, trot, calm = 'a_wolverine_walkfwd.ban', 'a_wolverine_trot.ban', 'a_wolverine_idle.ban'
    run, sprint, lay = 'a_wolverine_runfwd.ban', 'a_wolverine_sprintfwd.ban', 'a_wolverine_layidle.ban'
    T = {
        'a_wolverine_idle_to_layidle.ban': (calm, lay), 'a_wolverine_layidle_to_idle.ban': (lay, walk),
        'a_wolverine_idle_to_walkfwd.ban': (calm, walk), 'a_wolverine_walkfwd_to_idle.ban': (walk, calm),
        'a_wolverine_idle_to_trotfwd.ban': (calm, trot), 'a_wolverine_trotfwd_to_idle.ban': (trot, calm),
        'a_wolverine_idle_to_runfwd.ban': (calm, run), 'a_wolverine_walkfwd_to_trotfwd.ban': (walk, trot),
        'a_wolverine_trotfwd_to_walkfwd.ban': (trot, walk), 'a_wolverine_trotfwd_to_runfwd.ban': (trot, run),
        'a_wolverine_runfwd_to_trotfwd.ban': (run, trot), 'a_wolverine_runfwd_to_walkfwd.ban': (run, walk),
        'a_wolverine_walkfwd_to_runfwd.ban': (walk, run), 'a_wolverine_runfwd_to_sprintfwd.ban': (run, sprint),
        'a_wolverine_sprintfwd_to_runfwd.ban': (sprint, run), 'a_wolverine_idle_to_eatidle.ban': (calm, 'a_wolverine_idleeat.ban'),
        'a_wolverine_eatidle_to_idle.ban': ('a_wolverine_idleeat.ban', calm),
        'a_wolverine_idle_to_hunting.ban': (calm, 'a_wolverine_hunting_1.ban'),
        'a_wolverine_hunting_to_eat.ban': ('a_wolverine_hunting_1.ban', 'a_wolverine_idleeat.ban'),
        'a_wolverine_idle_to_lay_injured.ban': (walk, 'a_wolverine_lay_injured.ban'),   # also LayDown / DieLeft / DieRight
        'a_wolverine_layidle_to_sleepidle.ban': (lay, 'a_wolverine_sleepidle.ban'),
        'a_wolverine_sleepidle_to_layidle.ban': ('a_wolverine_sleepidle.ban', lay),
    }
    # hit reaction -> injured run (c00-c05: spine L/R, head L/R, hip L/R)
    for i, (kind, side) in enumerate([('spine', 'l'), ('spine', 'r'), ('head', 'l'), ('head', 'r'), ('hip', 'l'), ('hip', 'r')]):
        T[f'a_wolverine_hit_reaction_{kind}_{side}_to_runfwd_injured.ban'] = ((kind, side), 'a_wolverine_runbody_injured.ban')
    return T


def special(L, R):
    """Clips that are neither a recipe nor a plain transition: threatened turns, startle jumps."""
    S = {}

    # (the threatened turn states play the walk banks, so they are not separate clips)
    def startle(s, from_lay):                            # sudden lunge sideways, tail whip
        def fn(fr):
            k = curve((0, 0), (0.25, 1), (1, 0.3))
            return L.layered(L.calm(fr), lambda u, D, o: (bend(D, yaw=30 * s * k(u)), tail(D, yaw=-45 * s * k(u), curl=1.4),
                                                          head(D, pitch=10 * k(u), yaw=18 * s * k(u)), jaw(D, 20 * k(u))))
        return fn
    S['a_wolverine_stringjump_lft.ban'] = startle(1, False)
    S['a_wolverine_stringjump_rgt.ban'] = startle(-1, False)
    S['a_wolverine_layidle_to_stringjump_lft.ban'] = startle(1, True)
    S['a_wolverine_layidle_to_stringjump_rgt.ban'] = startle(-1, True)
    return S


def build_all(skel, gltf, wolf_dir, out_dir, only=None):
    os.makedirs(out_dir, exist_ok=True)
    L = Lib(skel, gltf, wolf_dir)
    R = recipes(L)
    S = special(L, R)
    T = transitions(L, R)
    present = set(os.listdir(wolf_dir))
    present |= {k for k, v in RENAMED.items() if v in present}
    streams, written = {}, []

    def stream(name, fr=None):
        if name not in streams:
            out = R[name](fr or L.frames_of(name))
            streams[name] = out[0] if isinstance(out, tuple) else out
        return streams[name]

    for name, fn in list(R.items()) + list(S.items()):
        if name not in present or (only and name not in only):
            continue
        out = fn(L.frames_of(name))
        if isinstance(out, tuple):
            L.write(name, out[0], out_dir, additive_base=out[1])
            streams[name] = out[0]
        else:
            L.write(name, out, out_dir)
            streams[name] = out
        written.append(name)
    for name, (a, b) in T.items():
        if name not in present or (only and name not in only):
            continue
        fr = L.frames_of(name)
        if isinstance(a, tuple):                         # hit reaction -> injured run: flinch then blend
            hit = R[f'a_wolverine_hit_reaction_{a[0]}_{a[1]}.ban'](max(fr // 3, 2))[0]
            out = hit + L.blend(hit, stream(b), fr - len(hit))
        else:
            out = L.blend(stream(a), stream(b), fr, hold_a=0.1)
        L.write(name, out, out_dir)
        written.append(name)
    return written


if __name__ == '__main__':
    skel, gltf, wolf_dir, out_dir = sys.argv[1:5]
    names = build_all(skel, gltf, wolf_dir, out_dir, only=set(sys.argv[5:]) or None)
    print(len(names), 'clips ->', out_dir)
    missing = sorted(set(f for f in os.listdir(wolf_dir) if f.endswith('.ban')) - {RENAMED.get(n, n) for n in names})
    print('not remade (kept retargeted):', missing)
