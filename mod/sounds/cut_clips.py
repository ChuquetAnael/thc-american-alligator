"""Cut the alligator's calls out of the downloaded recordings, into ./clips (MP3, as the game's sound bank wants).

Sources (this folder):
- call_*: "Alligator Growls 02" by D.jones, https://freesound.org/people/D.jones/sounds/527844/, Creative Commons 0;
- threat_*: "Many Growls (30 Crocodile Effects)", https://pixabay.com/fr/sound-effects/horreur-many-growls-30-crocodile-effects-453668/,
  Pixabay content licence (page: AI generated), usable inside a project, not to be redistributed on its own.
Not used: freesound 811310 by Artninja (CC BY 4.0, but taken by the uploader from other people's YouTube videos).

Uses Windows' own converter (tools/audio_convert.ps1), no extra software.
usage: python cut_clips.py
"""
import os, subprocess, tempfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
CONVERT = os.path.join(HERE, '..', '..', '..', 'tools', 'audio_convert.ps1')
OUT = os.path.join(HERE, 'clips')
SOURCES = {'djones': '527844__djones__alligator-growls-02.wav',
           'pixabay': '53439420-many-growls-30-crocodile-effects-453668.mp3'}
CLIPS = {'call_1': ('djones', 0.30, 3.12), 'call_2': ('djones', 4.20, 6.82), 'call_3': ('djones', 7.15, 9.80),
         'threat_1': ('pixabay', 17.55, 19.95), 'threat_2': ('pixabay', 53.40, 56.72),
         'threat_3': ('pixabay', 88.38, 90.96)}
PEAK = 10 ** (-1.0 / 20)                 # every clip peaks at -1 dB; the game's event volume sets the loudness
# The calls are heard from far away (owner 2026-11-27: too faint, sounded right next to the player): soft compression
# raises their loudness at the same peak, and an echo tail like the game's own '_rvb' call recordings is baked in.
DRIVE, ECHO_SECONDS, ECHO_LEVEL = 3.0, 1.4, 0.35


def far_call(x, rate):
    x = np.tanh(DRIVE * x / np.abs(x).max())
    n = int(ECHO_SECONDS * rate)
    t = np.arange(n) / rate
    tail = np.random.default_rng(1).standard_normal(n) * np.exp(-5 * t / ECHO_SECONDS)
    tail[:int(0.04 * rate)] = 0                              # pre-delay
    tail = np.convolve(tail, np.ones(12) / 12, mode='same')  # dull echo, as outdoors
    tail *= ECHO_LEVEL / np.sqrt((tail ** 2).sum())
    wet = fftconvolve(x, tail)
    wet[:len(x)] += x
    wet = np.tanh(DRIVE * wet / np.abs(wet).max())            # the echo's peaks limited too
    return wet


def convert(pairs):
    subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', CONVERT, '-Pairs',
                    ';'.join(f'{a}|{b}' for a, b in pairs)], check=True, capture_output=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        full = {k: os.path.join(tmp, k + '.wav') for k in SOURCES}
        convert([(os.path.join(HERE, SOURCES[k]), full[k]) for k in SOURCES])
        audio = {}
        for k, path in full.items():
            rate, data = wavfile.read(path)
            data = data.astype(float) / 32768
            audio[k] = (rate, data.mean(axis=1) if data.ndim > 1 else data)
        pairs, demo = [], []
        for name, (source, start, end) in CLIPS.items():
            rate, data = audio[source]
            x = data[int(start * rate):int(end * rate)].copy()
            x -= x.mean()
            fade_in, fade_out = int(0.03 * rate), int(0.15 * rate)
            x[:fade_in] *= np.linspace(0, 1, fade_in)
            x[-fade_out:] *= np.linspace(1, 0, fade_out)
            if name.startswith('call'):
                x = far_call(x, rate)
            x *= PEAK / np.abs(x).max()
            print(f'  {name}: loudness {20 * np.log10(np.sqrt((x ** 2).mean())):.1f} dB')
            pcm = (x * 32767).astype(np.int16)
            wav = os.path.join(tmp, name + '.wav')
            wavfile.write(wav, rate, np.column_stack([pcm, pcm]))
            pairs.append((wav, os.path.join(OUT, name + '.mp3')))
            demo += [(rate, pcm), (rate, np.zeros(int(rate * 1.2), np.int16))]
            print(f'  {name}: {end - start:.1f} s from {source}')
        rate = demo[0][0]
        assert all(r == rate for r, _ in demo)
        joined = np.concatenate([d for _, d in demo])
        wavfile.write(os.path.join(tmp, 'demo.wav'), rate, np.column_stack([joined, joined]))
        pairs.append((os.path.join(tmp, 'demo.wav'), os.path.join(OUT, 'demo_all.mp3')))
        convert(pairs)


if __name__ == '__main__':
    main()
