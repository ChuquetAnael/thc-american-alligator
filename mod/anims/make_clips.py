"""Alligator animation clips for the alligator skeleton (../skeleton/alligator_reference.skeleton), written with
tools/ban_write.py.

retarget(src_ban)  a wolverine clip on the alligator skeleton: the clip's ROTATIONS are kept (the alligator skeleton
                   keeps the wolverine's rest orientations), every bone gets the alligator's rest TRANSLATION (so the
                   proportions stay the alligator's), root/Hips translation changes are scaled to the lower body; the
                   8 extra tail bones stay in rest pose. Stopgap so every state of the AI has a clip.
walk()             generated reptile walk: diagonal couplets (left fore + right hind, then the other pair), stance 60 %
                   of the cycle, upper arm / thigh sweeping forward-back around the vertical while the forearm / shin
                   stays vertical and the hand / foot keeps its heading, lift in the swing phase, a standing wave of
                   lateral bending in the trunk (girdles turning against each other), a travelling wave down the
                   15 tail bones, the head held steady; root motion straight ahead.
Rotations are given as MODEL-SPACE deltas D (about the rest-pose model axes, at the bone's joint): local' =
rest_local x conj(W) x D x W, W = the bone's rest world rotation; a child's deltas compose after its parent's.

usage: python make_clips.py <alligator skeleton> <wolverine skeleton> <wolverine .ban folder> <template .ban> <out dir>
       writes every .ban of the folder (retargeted, same names as the container's: a_wolverine_*.ban and a_w_cNN.ban) with the walkfwd* clips replaced by walk()
"""
import glob, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import skeleton_world as SW
import havok_spline as H
import ban_write

FPS = 30


def qmul(a, b):
    return SW.qmul(a, b)


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def axis_angle(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2
    return np.array([*(a * math.sin(h)), math.cos(h)])


def Ry(deg):
    return axis_angle((0, 1, 0), deg)


def Rz(deg):
    return axis_angle((0, 0, 1), deg)


def Rx(deg):
    return axis_angle((1, 0, 0), deg)


class Skel:
    def __init__(self, path):
        self.names, self.parents, pose = SW.parse(path)
        self.rest_t = [pose[i, :3].copy() for i in range(len(self.names))]
        self.rest_q = [pose[i, 3:7].copy() for i in range(len(self.names))]
        _, _, self.wpos, self.wrot = SW.world(path)
        self.index = {n: i for i, n in enumerate(self.names)}

    def pose(self, deltas, translations=None):
        """deltas: bone name -> model-space quaternion; returns the list of local (t, q, s) of every bone."""
        out = []
        for i, nm in enumerate(self.names):
            q = self.rest_q[i]
            if nm in deltas:
                W = self.wrot[i]
                q = qmul(qmul(q, qconj(W)), qmul(deltas[nm], W))
            t = self.rest_t[i] if not translations or nm not in translations else translations[nm]
            out.append((list(map(float, t)), list(map(float, q / np.linalg.norm(q))), [1.0, 1.0, 1.0]))
        return out


def retarget(sk, wolf, src):
    a = H.decode(src)
    names = sk.names
    frames = []
    for f in a.frames:
        by_name = {nm: v for nm, v in zip(a.track_names, f)}
        pose = []
        for i, nm in enumerate(names):
            if nm not in by_name:
                pose.append((list(sk.rest_t[i]), list(sk.rest_q[i]), [1.0, 1.0, 1.0]))
                continue
            t, q, s = by_name[nm]
            j = wolf.index[nm]
            if nm in ('Wolverine_Reference',):
                tt = list(t)
            elif nm == 'Hips':
                tt = list(sk.rest_t[i] + (np.array(t) - wolf.rest_t[j]) * 0.45)
            else:
                tt = list(sk.rest_t[i])
            pose.append((tt, list(q), list(s)))
        frames.append(pose)
    secs, chunks, cnames = ban_write.parse(open(src, 'rb').read())
    ref = chunks[cnames.index('hkaDefaultAnimatedReferenceFrame')]
    import struct
    cnt = struct.unpack_from('<i', ref.data, 56)[0]
    motion = [struct.unpack_from('<4f', ref.data, 64 + 16 * k) for k in range(cnt)]
    if len(motion) != len(frames):
        motion = None
    bind = chunks[cnames.index('hkaAnimationBinding')]
    return frames, motion, bind.data[20]


def smooth(x):
    return x * x * (3 - 2 * x)


def leg_cycle(theta, stance=0.6):
    """theta in [0, 1): protraction in [-1, 1] (1 = forward) and lift in [0, 1]. The planted foot moves back at a constant
    speed; the swing is a Hermite curve leaving and landing at that same speed, so the leg never stops dead (the first
    smoothstep swing looked robotic, owner's test 2026-11-25)."""
    if theta < stance:
        return 1 - 2 * theta / stance, 0.0
    u = (theta - stance) / (1 - stance)
    m = -2 / stance * (1 - stance)                     # stance velocity in swing-time units
    p = (2 * u ** 3 - 3 * u ** 2 + 1) * -1 + (u ** 3 - 2 * u ** 2 + u) * m + (-2 * u ** 3 + 3 * u ** 2) + (u ** 3 - u ** 2) * m
    return p, math.sin(math.pi * u) ** 1.5             # overshoots 5 % past the ends (no flat stop)


def walk(sk, frames=49, period=0.8, speed=0.30, sweep=62.0, lift=22.0, bend=3.0, tail=8.0, raw=False, leg_scale=None):
    """raw: return the (deltas, hips offset) stream instead of poses (anims/library.py layers on it); leg_scale: per
    leg tag ('FL', 'FR', 'BL', 'BR') a factor on its sweep and lift (a limp)."""
    # speed = the wolverine walk's root motion (0.48 m in 1.6 s): the AI's steering is tuned on it; 0.11 made the
    # alligator miss its waypoints and circle (owner's test 2026-11-25)
    # The legs are short (hand 9 cm from the shoulder): to keep the planted feet still at that speed the walk takes two
    # steps per 1.6 s clip (period 0.8 s) with a 62 deg sweep, and the sweep moves the foot LINEARLY along the body
    # (yaw = asin(protraction x sin(sweep))): 34 deg / 1.6 s made the feet slide forward at 0.21 m/s (owner's video)
    poses, motion = [], []
    legs = {  # side (-1 left, +1 right), phase, chain
        'FL': (-1, 0.0, 'LeftArm', 'LeftForeArm', 'LeftHand'),
        'BR': (1, 0.0, 'RightUpLeg', 'RightLeg', 'RightFoot'),
        'FR': (1, 0.5, 'RightArm', 'RightForeArm', 'RightHand'),
        'BL': (-1, 0.5, 'LeftUpLeg', 'LeftLeg', 'LeftFoot'),
    }
    tail_bones = ['Tail', 'Tail01', 'Tail02', 'Tail03', 'Tail04', 'Tail05', 'Tail06'] + [f'Tail{i:02d}' for i in range(7, 15)]
    for f in range(frames):
        t = f / FPS
        phi = (t / period) % 1.0
        D = {}
        for tag, (side, ph, b1, b2, b3) in legs.items():
            pro, up = leg_cycle((phi + ph) % 1.0)
            ls = (leg_scale or {}).get(tag, 1.0)
            yaw = side * math.degrees(math.asin(pro * math.sin(math.radians(sweep * ls))))
            raise_ = side * up * lift * ls
            d1 = qmul(Ry(yaw), Rz(raise_))
            reach = up * 12.0 * (-1 if tag[0] == 'F' else 1)       # swing: the hand/foot reaches forward a little
            d2 = qmul(Rz(-raise_), Rx(reach))
            D[b1], D[b2] = d1, d2
            D[b3] = qmul(qconj(Rx(reach)), Ry(-yaw))                # foot keeps its heading and stays flat
        # trunk: the shoulder girdle turns with the left fore leg's protraction, the hips the other way
        g = bend * math.cos(2 * math.pi * phi)
        for nm, k in (('Spine', -0.5), ('Spine1', 0.5), ('Spine2', 0.5), ('Spine3', 0.5)):
            D[nm] = Ry(k * g)
        # Hips (the root of the whole body) stay still: swaying or rolling them moved the entire animal and only the
        # legs should work (owner's test 2026-11-25); a light shoulder/pelvis counter-turn is left in the spine
        D['Neck'] = Ry(-g * 0.9)                                    # head held on course
        D['Head'] = Ry(-g * 0.2)
        for k, nm in enumerate(tail_bones):
            amp = tail * (0.35 + 0.65 * k / (len(tail_bones) - 1))
            D[nm] = Ry(amp * math.sin(2 * math.pi * phi - 0.45 * k) * 0.35)
        off = np.array([0.0, 0.0015 * math.cos(4 * math.pi * phi), 0.0])
        poses.append((D, off) if raw else sk.pose(D, {'Hips': sk.rest_t[sk.index['Hips']] + off}))
        motion.append((0.0, 0.0, -speed * t, 0.0))
    return poses, motion


def main(skel_path, wolf_path, ban_dir, template, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    sk, wolf = Skel(skel_path), Skel(wolf_path)
    wpose, wmot = walk(sk)
    walk_bytes = ban_write.write(template, sk.names, wpose, wmot)
    n = 0
    for src in sorted(glob.glob(os.path.join(ban_dir, '*.ban'))):
        name = os.path.basename(src)
        if name.startswith('a_wolverine_walkfwd') and name[len('a_wolverine_walkfwd'):-4] in ('', '2', '3', '4', '5'):
            data = walk_bytes
        else:
            frames, motion, hint = retarget(sk, wolf, src)
            data = ban_write.write(src, sk.names, frames, motion, blend_hint=hint)
        open(os.path.join(out_dir, name), 'wb').write(data)
        n += 1
    open(os.path.join(out_dir, 'alligator_walk.ban'), 'wb').write(walk_bytes)
    print(f'{n} clips -> {out_dir} (walkfwd, walkfwd2-5 = generated walk, {len(wpose)} frames)')


if __name__ == '__main__':
    main(*sys.argv[1:6])
