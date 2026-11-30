"""Build the mandarin duck's flying call from its own recordings (global FMOD bank, pc10 #EA95FF61), as MP3.

usage: python build_call.py "<game folder>"
Writes, next to this script:
  mandarin_fly_call_1.mp3 .. _3.mp3   three call variants (the flying-call event would pick one at random)
  mandarin_fly_call_demo.mp3          the three variants, 1.5 s apart, to listen to
  mallard_fly_call_reference.mp3      the mallard's flying calls, for comparison
The game's samples are MPEG-1 layer III, 44.1 kHz stereo, frames padded to 4 bytes in the bank. Calls are joined
frame by frame (no decoding): a gap is made of silent frames (header + zero side information = global gain 0, no
main data). Each recording starts with main_data_begin = 0, so it decodes on its own after silence.
Mandarin recordings in the bank (FEV names mandarin_duck/<name>.wav): male_call_1..7 (drake whistles),
female_call_1..9 (hen), male_idle_1..6 / female_idle_1..8.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import fsb5_extract as F

BITRATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
RATES = [44100, 48000, 32000]
# drake whistle + hen answer, as heard from a passing pair / small flock
VARIANTS = [
    [('male_call_2', 0.0)],
    [('male_call_4', 0.0), ('female_call_6', 0.25)],
    [('male_call_1', 0.0), ('male_call_5', 0.15), ('female_call_3', 0.3)],
]


def frames(data):
    """Split a bank sample into MP3 frames (dropping the zero padding between them)."""
    out, p = [], 0
    while p + 4 <= len(data):
        h = int.from_bytes(data[p:p + 4], 'big')
        if (h >> 21) & 0x7FF != 0x7FF:
            p += 1                      # padding byte
            continue
        bri, sri = (h >> 12) & 15, (h >> 10) & 3
        if bri in (0, 15) or sri == 3:      # not a real frame header (free format / invalid)
            p += 1
            continue
        length = 144000 * BITRATES[bri] // RATES[sri] + ((h >> 9) & 1)
        out.append(data[p:p + length])
        p += length
    return out


def silence(seconds, like):
    """Silent frames shaped like frame `like` (same sample rate / channel mode), 128 kbit/s."""
    h = bytearray(like[:4])
    h[2] = (9 << 4) | (h[2] & 0x0C)     # bitrate index 9 = 128 kbit/s, keep the sample rate, no padding
    rate = RATES[(h[2] >> 2) & 3]
    length = 144000 * 128 // rate
    n = round(seconds * rate / 1152)
    return [bytes(h) + bytes(length - 4)] * n


def main(game):
    _, samples = F.parse(F.read_bank(os.path.join(game, 'archives')))
    by_name = {}
    for i, s in enumerate(samples):
        if 2000 <= i <= 2040:           # the mandarin block (names like male_call_1 are shared with other species)
            by_name[s['name']] = s
    assert all(n in by_name for v in VARIANTS for n, _ in v), 'mandarin samples not found'
    ref = frames(by_name['male_call_1']['data'])[0]
    calls = []
    for k, variant in enumerate(VARIANTS, 1):
        out = []
        for name, gap in variant:
            out += silence(gap, ref) + frames(by_name[name]['data'])
        calls.append(out)
        open(os.path.join(HERE, f'mandarin_fly_call_{k}.mp3'), 'wb').write(b''.join(out))
    demo = []
    for c in calls:
        demo += c + silence(1.5, ref)
    open(os.path.join(HERE, 'mandarin_fly_call_demo.mp3'), 'wb').write(b''.join(demo))
    mallard = [s for s in samples if s['name'].startswith('mallard_flying_vocal_acu_')]
    ref_m = frames(mallard[0]['data'])[0]
    out = []
    for s in mallard:
        out += frames(s['data']) + silence(1.0, ref_m)
    open(os.path.join(HERE, 'mallard_fly_call_reference.mp3'), 'wb').write(b''.join(out))
    for k, c in enumerate(calls, 1):
        print(f'mandarin_fly_call_{k}.mp3: {len(c) * 1152 / 44100:.2f} s')
    print('demo + mallard reference written')


if __name__ == '__main__':
    main(sys.argv[1])
