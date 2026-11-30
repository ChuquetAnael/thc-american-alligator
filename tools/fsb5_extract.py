"""List or extract the samples of an FMOD FSB5 sound bank (MPEG codec: each sample is written as a playable .mp3).

usage: python fsb5_extract.py <bank.fsb | archives folder> [name filter] [--out folder]
       with an archives folder, the bank is the global one (pc10 #EA95FF61, 2693 samples) read from the archives.
Without --out, prints index, name, frequency, channels, size. Other codecs are written raw (.bin).
FSB5 layout: 60-byte header (version 1), then one 64-bit sample header per sample (bit 0 = extra chunks follow,
bits 1-4 frequency index, bit 5 stereo, bits 6-33 data offset / 16, bits 34-63 sample count) with its extra chunks,
then the name table (u32 offsets, then zero-terminated names), then the sample data.
"""
import os, struct, sys

FREQ = {1: 8000, 2: 11000, 3: 11025, 4: 16000, 5: 22050, 6: 24000, 7: 32000, 8: 44100, 9: 48000, 10: 96000}


def read_bank(path):
    if os.path.isdir(path):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from avahash import name_hash  # noqa: F401  (archives are read by hash)
        target = 0xEA95FF61
        for t in os.listdir(path):
            if not t.endswith('.tab'):
                continue
            raw = open(os.path.join(path, t), 'rb').read()
            for i in range((len(raw) - 4) // 16):
                h, off, size, _ = struct.unpack_from('<IIII', raw, 4 + i * 16)
                if h == target:
                    with open(os.path.join(path, t[:-4] + '.arc'), 'rb') as f:
                        f.seek(off)
                        return f.read(size)
        raise SystemExit('global FSB not found')
    return open(path, 'rb').read()


def parse(d):
    assert d[:4] == b'FSB5'
    ver, num, shdr_size, name_size, data_size, mode = struct.unpack_from('<IIIIII', d, 4)
    hdr = 60 if ver == 1 else 64
    p = hdr
    samples = []
    for _ in range(num):
        v = struct.unpack_from('<Q', d, p)[0]
        p += 8
        extra = v & 1
        while extra:
            c = struct.unpack_from('<I', d, p)[0]
            extra, size = c & 1, (c >> 1) & 0xFFFFFF
            p += 4 + size
        samples.append({'freq': FREQ.get((v >> 1) & 15, 0), 'channels': 2 if (v >> 5) & 1 else 1,
                        'offset': ((v >> 6) & 0xFFFFFFF) * 16, 'count': v >> 34})
    names_at = hdr + shdr_size
    for i, s in enumerate(samples):
        o = struct.unpack_from('<I', d, names_at + 4 * i)[0]
        e = d.index(b'\0', names_at + o)
        s['name'] = d[names_at + o:e].decode('latin-1')
    data_at = names_at + name_size
    ends = sorted({s['offset'] for s in samples} | {data_size})
    for s in samples:
        nxt = ends[ends.index(s['offset']) + 1]
        s['data'] = d[data_at + s['offset']:data_at + nxt]
    return mode, samples


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    out = None
    if '--out' in args:
        out = args[args.index('--out') + 1]
        del args[args.index('--out'):args.index('--out') + 2]
    mode, samples = parse(read_bank(args[0]))
    flt = args[1] if len(args) > 1 else ''
    for i, s in enumerate(samples):
        if flt in s['name']:
            if out:
                os.makedirs(out, exist_ok=True)
                fn = os.path.join(out, s['name'].replace('/', '_') + ('.mp3' if mode == 11 else '.bin'))
                open(fn, 'wb').write(s['data'])
            print(i, s['name'], s['freq'], s['channels'], len(s['data']))
