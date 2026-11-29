"""The alligator's water clips, made ahead of the water handling (owner's request 2026-11-25): the game has no swimming
state for a ground animal yet (the wolverine's animation set and state machine have none), so these clips are built
into anims/amphibious/ and NOT installed. They use the same building blocks as library.py (the calm belly-down base,
layers) and the same skeleton, at 30 fps, root motion along -z (the head's direction).

Clips (file a_alligator_<name>.ban; frames, loop, root speed):
- float           91, loop, 0     floating at the surface: legs spread and relaxed, slow tail sway, head level
- float_submerged 91, loop, 0     low in the water (only eyes and nostrils out): head tilted up a little, legs drifting
- swim            37, loop, 0.9   cruising: legs folded back along the flanks, tail level and sculling (travelling wave)
- swim_fast       25, loop, 3.0   fleeing: wider, faster tail strokes
- swim_banklft    37, loop, 0.9   swim with the body and tail curved left (the AI turns the root)
- swim_bankrgt    37, loop, 0.9   same to the right
- swim_fast_banklft / _bankrgt  25, loop, 3.0
The swim clips ride lower than the land ones (SINK) and hold the tail level (TAIL_LEVEL): the game holds the animal's
origin a fixed depth under the water (swim.SWIM_DEPTH) while the body scales with its size, so the waterline sits at
the back for a middle-sized alligator (owner's test 2026-11-27: legs out of the water, tail drooping under it).
- float_to_swim   15,       0->0.6
- swim_to_float   15,       0.6->0
- dive            45,       0.6   head and shoulders down, tail kicks, legs tucked (motion stays horizontal)
- surface         45,       0.6   head up, body levels out
- enter_water     36,       0.3   walk -> slide in: legs fold back, belly flattens
- exit_water      36,       0.3   swim -> walk: legs reach out and plant, body rises
- lunge           30,       1.0   ambush from the water: tail kick, head up, jaws wide then snapped shut
- death_roll      45,       0     jaws clamped, the whole body spins one turn about its length

usage: python amphibious.py <skeleton> <scene.gltf> <wolverine clip dir> <out dir>
python API: build_all(skel, gltf, wolf_dir, out_dir) -> list of written files
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as LB
from library import q, qmul, rot, head, jaw, bend, roll, curve, ease, LEGS, TAIL, I
import ban_write

SINK = 0.06                # model metres the water clips are lowered
TAIL_LEVEL = (3.0, -1.4, -0.4, 0.7)   # degrees up per bone, tail bones 0-2 / 3-5 / 6-9 / 10-14: levels the drooping tail
CRUISE, FAST = 0.9, 3.0    # swimming root speeds (m/s at size 1); land: walk 0.3, run 2.75, sprint 4.0
TEMPLATE = 'a_wolverine_idle.ban'          # any wolverine clip: ban_write rebuilds the packfile for any length


def wave(D, phase, amp, lag=0.55, body=0.0):
    """Tail sculling: a travelling wave along the 15 tail bones (amplitude growing toward the tip), plus a small
    counter-bend of the trunk (body = degrees over the spine)."""
    n = len(TAIL)
    for k, b in enumerate(TAIL):
        a = amp * (0.25 + 0.75 * k / (n - 1)) * math.sin(phase - lag * k)
        rot(D, b, q((0, 1, 0), a / n * 2.2))
    if body:
        bend(D, yaw=-body * math.sin(phase + 0.6))


TUCK, SPREAD = {}, {}          # leg tag -> {bone: delta quaternion}, solved once by solve_tuck
# directions (x outward, y up, z backward) of the upper and lower leg bone: folded back / spread out floating; the
# targets are these directions times the skeleton's own segment lengths (fixed centimetres missed by 4-5 cm on the
# WildMesh skeleton)
TARGETS = {'tuck': {'F': ((0.22, -0.3, 1.0), (0.04, -0.15, 1.0)), 'B': ((0.2, -0.25, 1.0), (0.0, -0.12, 1.0))},
           'spread': {'F': ((1.0, -0.3, 0.0), (0.8, -0.6, -0.2)), 'B': ((1.0, -0.25, 0.25), (0.8, -0.6, 0.3))}}


def _fk(sk, pose):
    import skeleton_world as SW
    n = len(sk.names)
    pos, rq = np.zeros((n, 3)), np.zeros((n, 4))
    for i in range(n):
        t, qq, _ = pose[i]
        p = sk.parents[i]
        if p < 0:
            pos[i], rq[i] = t, qq
        else:
            pos[i] = pos[p] + SW.qrot(rq[p], t)
            rq[i] = SW.qmul(rq[p], qq)
    return pos


def solve_tuck(L):
    """Leg deltas that lay each leg back along the flank, found numerically (guessed axes twisted the legs): on the calm
    base, the elbow/knee and the hand/foot are placed beside the body, behind the shoulder/hip, at shoulder height."""
    from scipy.optimize import minimize
    sk = L.sk
    base = L.calm(1, 0.0)[0]
    pos0 = _fk(sk, L.poses([base])[0])
    for (kind, out), (tag, (b1, b2, b3)) in [(k, l) for k in (('tuck', TUCK), ('spread', SPREAD)) for l in LEGS.items()]:
        s = -1 if tag[1] == 'L' else 1
        root = pos0[sk.index[b1]]
        i_mid, i_end = sk.index[b2], sk.index[b3]
        l1 = np.linalg.norm(pos0[i_mid] - root)
        l2 = np.linalg.norm(pos0[i_end] - pos0[i_mid])
        d1, d2 = (np.array([s * v[0], v[1], v[2]]) for v in TARGETS[kind][tag[0]])
        t_mid = root + l1 * d1 / np.linalg.norm(d1)
        t_end = t_mid + l2 * d2 / np.linalg.norm(d2)

        def deltas(x):
            return {b1: qmul(q((0, 1, 0), x[0]), qmul(q((0, 0, 1), x[1]), q((1, 0, 0), x[2]))),
                    b2: qmul(q((0, 1, 0), x[3]), qmul(q((0, 0, 1), x[4]), q((1, 0, 0), x[5])))}

        def cost(x):
            D, o = L._copy(base)
            D.update(deltas(x))
            P = _fk(sk, L.poses([(D, o)])[0])
            return (np.sum((P[i_mid] - t_mid) ** 2) + np.sum((P[i_end] - t_end) ** 2)) * 1e4 + 1e-5 * np.sum(np.square(x))
        best = None
        for y0 in (-90, -45, 45, 90):
            x0 = np.array([y0, 0, 0, 0, 0, 0], float)
            simplex = np.vstack([x0] + [x0 + 25 * np.eye(6)[i] for i in range(6)])
            r = minimize(cost, x0, method='Nelder-Mead',
                         options={'maxiter': 3000, 'xatol': 0.2, 'fatol': 1e-5, 'initial_simplex': simplex})
            if best is None or r.fun < best.fun:
                best = r
        out[tag] = deltas(best.x)
        # then the hand / foot: its farthest descendant (toe or finger tip) continues the lower leg's direction (the
        # walking pose left the tucked hind feet pointing up above the back)
        desc = [j for j in range(len(sk.names)) if i_end in _ancestors(sk, j)]
        i_tip = max(desc, key=lambda j: np.linalg.norm(pos0[j] - pos0[i_end]))
        l3 = np.linalg.norm(pos0[i_tip] - pos0[i_end])
        fixed = dict(out[tag])

        def cost3(x):
            D, o = L._copy(base)
            D.update(fixed)
            D[b3] = qmul(q((0, 1, 0), x[0]), qmul(q((0, 0, 1), x[1]), q((1, 0, 0), x[2])))
            P = _fk(sk, L.poses([(D, o)])[0])
            want = P[i_end] + l3 * d2 / np.linalg.norm(d2)
            return np.sum((P[i_tip] - want) ** 2) * 1e4 + 1e-6 * np.sum(np.square(x))
        x0 = np.zeros(3)
        r3 = minimize(cost3, x0, method='Nelder-Mead',
                      options={'maxiter': 2000, 'xatol': 0.2, 'fatol': 1e-6, 'initial_simplex': np.vstack([x0] + [x0 + 30 * np.eye(3)[i] for i in range(3)])})
        out[tag][b3] = qmul(q((0, 1, 0), r3.x[0]), qmul(q((0, 0, 1), r3.x[1]), q((1, 0, 0), r3.x[2])))
        print(f'  {kind} {tag}: residual {np.sqrt(best.fun / 1e4) * 100:.1f} cm (tip {np.sqrt(r3.fun / 1e4) * 100:.1f} cm), '
              f'angles {np.round(best.x).astype(int).tolist()}')


def _ancestors(sk, j):
    out, p = [], sk.parents[j]
    while p >= 0:
        out.append(p)
        p = sk.parents[p]
    return out


def tuck(D, k=1.0):
    """Legs folded back along the flanks (k = 0..1, slerped from the base pose); needs solve_tuck first."""
    for tag, bones in TUCK.items():
        for b, d in bones.items():
            D[b] = LB.slerp(D.get(b, I), d, k)


def spread(D, k=1.0, drift=0.0):
    """Legs spread out sideways and a little down, floating (k = 0..1); drift = a slow paddle, degrees about the vertical
    on the upper bones."""
    for tag, bones in SPREAD.items():
        s = -1 if tag[1] == 'L' else 1
        for b, d in bones.items():
            D[b] = LB.slerp(D.get(b, I), d, k)
        b1 = LEGS[tag][0]
        D[b1] = qmul(q((0, 1, 0), s * drift), D[b1])


def level_tail(D):
    """The lying base drops the tail to the ground; in water it stays level behind the back."""
    for k, b in enumerate(TAIL):
        rot(D, b, q((1, 0, 0), -TAIL_LEVEL[0 if k < 3 else 1 if k < 6 else 2 if k < 10 else 3]))


class Water:
    def __init__(self, lib):
        self.L = lib

    def base(self, frames, speed=0.5):
        """The calm belly-down base: belly flat, chin level (layers add the rest)."""
        return self.L.calm(frames, speed)

    def clips(self):
        L, C = self.L, {}

        def float_(fr):
            def lay(u, D, o):
                spread(D, 1.0, drift=6 * math.sin(2 * math.pi * u))
                level_tail(D)
                wave(D, 2 * math.pi * u, 10, lag=0.3)
                head(D, pitch=6)
                return o + np.array([0.0, -SINK, 0.0])
            return L.layered(self.base(fr, 0.6), lay)
        C['float'] = (float_, 91, 0.0)

        def low(fr):
            def lay(u, D, o):
                spread(D, 0.8, drift=4 * math.sin(2 * math.pi * u + 1))
                wave(D, 2 * math.pi * u, 6, lag=0.3)
                head(D, pitch=9)
                return o + np.array([0.0, -0.02, 0.0])
            return L.layered(self.base(fr, 0.4), lay)
        C['float_submerged'] = (low, 91, 0.0)

        def swim(amp, body, pitch, turn=0):
            def fn(fr):
                def lay(u, D, o):
                    phase = 2 * math.pi * u
                    tuck(D)
                    level_tail(D)
                    wave(D, phase, amp, lag=0.45, body=body)
                    head(D, pitch=pitch, yaw=-body * 0.6 * math.sin(phase + 0.6))
                    if turn:
                        bend(D, yaw=14 * turn)
                        LB.tail(D, yaw=-10 * turn)
                    return o + np.array([0.0, -SINK, 0.0])
                return L.layered(self.base(fr, 0.0), lay)
            return fn
        for suffix, turn in (('', 0), ('_banklft', 1), ('_bankrgt', -1)):
            C['swim' + suffix] = (swim(52, 4, 13, turn), 37, CRUISE)
            C['swim_fast' + suffix] = (swim(75, 7, 11, turn), 25, FAST)

        def dive(down):
            def fn(fr):
                def lay(u, D, o):
                    k = curve((0, 0), (0.5, 1), (1, 1))(u) if down else curve((0, 1), (0.5, 0), (1, 0))(u)
                    tuck(D)
                    wave(D, 2 * math.pi * 1.5 * u, 40 + 10 * k)
                    bend(D, pitch=-12 * k)
                    head(D, pitch=-18 * k if down else 14 * (1 - k) * ease(u * 3))
                    LB.tail(D, pitch=10 * k)
                return L.layered(self.base(fr, 0.0), lay)
            return fn
        C['dive'] = (dive(True), 45, 0.6)
        C['surface'] = (dive(False), 45, 0.6)

        def lunge(fr):
            def lay(u, D, o):
                tuck(D, curve((0, 1), (0.3, 0.6), (1, 1))(u))
                wave(D, 2 * math.pi * 1.2 * u, 50 * curve((0, 1), (0.4, 1), (0.7, 0.3), (1, 0.3))(u))
                head(D, pitch=curve((0, 0), (0.3, 22), (0.6, 10), (1, 0))(u))
                jaw(D, curve((0, 0), (0.25, 48), (0.5, 48), (0.58, 0), (1, 0))(u))
                return o + np.array([0.0, 0.03 * math.sin(math.pi * min(u / 0.7, 1)), 0.0])
            return L.layered(self.base(fr, 0.0), lay)
        C['lunge'] = (lunge, 30, 1.0)

        def death_roll(fr):
            def lay(u, D, o):
                tuck(D, 0.7)
                roll(D, 360 * ease(u))
                LB.tail(D, yaw=25 * math.sin(math.pi * u), curl=1.3)
                jaw(D, 4)
            return L.layered(self.base(fr, 0.0), lay)
        C['death_roll'] = (death_roll, 45, 0.0)
        return C


def build_all(skel, gltf, wolf_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    L = LB.Lib(skel, gltf, wolf_dir)
    solve_tuck(L)
    W = Water(L)
    C = W.clips()
    streams, written = {}, []
    template = os.path.join(wolf_dir, TEMPLATE)

    def write(name, stream, speeds):
        n = len(stream)
        v0, v1 = speeds
        z, motion = 0.0, []
        for f in range(n):                              # root speed eased from v0 to v1
            motion.append((0.0, 0.0, -z, 0.0))
            z += (v0 + (v1 - v0) * ease(f / max(n - 1, 1))) / LB.FPS
        data = ban_write.write(template, L.sk.names, L.poses(stream), motion)
        fname = f'a_alligator_{name}.ban'
        open(os.path.join(out_dir, fname), 'wb').write(data)
        written.append(fname)

    for name, (fn, frames, speed) in C.items():
        streams[name] = fn(frames)
        write(name, streams[name], (speed, speed))
    walk = L.walk(49)
    for name, a, b, frames, speeds in (('float_to_swim', streams['float'], streams['swim'], 15, (0.0, CRUISE)),
                                       ('swim_to_float', streams['swim'], streams['float'], 15, (CRUISE, 0.0)),
                                       ('enter_water', walk, streams['swim'], 36, (0.3, CRUISE)),
                                       ('exit_water', streams['swim'], walk, 36, (CRUISE, 0.3))):
        write(name, L.blend(a, b, frames, hold_a=0.1), speeds)
    return written


if __name__ == '__main__':
    print('\n'.join(build_all(*sys.argv[1:5])))
